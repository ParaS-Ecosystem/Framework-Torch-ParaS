"""Host-only tests; no CUDA/HIP runtime initialization."""

from pathlib import Path

import ast
import importlib.util
import os
import sys
import unittest

import torch


ROOT = Path(
    os.environ.get(
        "PTSYCL_COMPILER_TEST_ROOT",
        str(
            Path(__file__).resolve().parents[2]
            / "python"
            / "torch_paras"
            / "compiler"
        )
    )
)

spec = importlib.util.spec_from_file_location(
    "decoder_compiler_test",
    ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)]
)

package = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = package

spec.loader.exec_module(package)

from decoder_compiler_test.reference import (
    flat_full_decoder,
)

from decoder_compiler_test.patterns import (
    ALL_NAMES,
    UnsupportedDecoderGraph,
    match_decoder,
)

from decoder_compiler_test.execution_plan import (
    make_workspace,
    profile_spec,
    validate_profile,
)


def make_graph():

    return torch.fx.symbolic_trace(
        flat_full_decoder
    )


class CompilerTests(unittest.TestCase):

    def test_reference_graph(self):

        gm = make_graph()

        order, wrapped = match_decoder(gm)

        self.assertEqual(
            set(order),
            set(ALL_NAMES)
        )

        self.assertFalse(wrapped)

    def test_tuple_output(self):

        gm = make_graph()

        node = next(
            n for n in gm.graph.nodes
            if n.op == "output"
        )

        node.args = (
            (node.args[0],),
        )

        gm.recompile()

        order, wrapped = match_decoder(gm)

        self.assertTrue(wrapped)

    def test_wrong_final_residual(self):

        gm = make_graph()

        output = next(
            n for n in gm.graph.nodes
            if n.op == "output"
        )

        final = output.args[0]

        x = next(
            n for n in gm.graph.nodes
            if n.op == "placeholder"
            and n.target == "x"
        )

        final.args = (
            x,
            final.args[1]
        )

        with self.assertRaises(
            UnsupportedDecoderGraph
        ):

            match_decoder(gm)

    def test_wrong_attention_mask(self):

        gm = make_graph()

        node = next(
            n for n in gm.graph.nodes
            if n.op == "call_function"
            and n.target is torch.le
        )

        node.target = torch.lt

        with self.assertRaises(
            UnsupportedDecoderGraph
        ):

            match_decoder(gm)

    def test_wrong_epsilon(self):

        gm = make_graph()

        node = next(
            n for n in gm.graph.nodes
            if n.op == "call_function"
            and n.target is torch.add
            and isinstance(n.args[1], float)
            and n.args[1] == 1e-6
        )

        node.args = (
            node.args[0],
            1e-5
        )

        with self.assertRaises(
            UnsupportedDecoderGraph
        ):

            match_decoder(gm)

    def test_cache_mutation_removed(self):

        gm = make_graph()

        node = next(
            n for n in gm.graph.nodes
            if n.op == "call_method"
            and n.target == "index_copy_"
        )

        node.target = "index_copy"

        with self.assertRaises(
            UnsupportedDecoderGraph
        ):

            match_decoder(gm)

    def test_extra_cache_write(self):

        gm = make_graph()

        write = next(
            n for n in gm.graph.nodes
            if n.op == "call_method"
            and n.target == "index_copy_"
        )

        with gm.graph.inserting_after(write):

            gm.graph.call_method(
                "index_copy_",
                args=write.args
            )

        with self.assertRaises(
            UnsupportedDecoderGraph
        ):

            match_decoder(gm)

    def test_meta_workspace(self):

        s, packed = make_workspace(
            torch.device("meta")
        )

        self.assertEqual(
            tuple(packed["qkv"].shape),
            (1, 6144)
        )

        self.assertEqual(
            tuple(packed["gu"].shape),
            (1, 22016)
        )

        self.assertEqual(
            tuple(s["attn2"].shape),
            (1, 4096)
        )

        self.assertTrue(
            all(
                t.is_contiguous()
                for t in s.values()
            )
        )

    def test_profile_validation(self):

        bound = {

            name: torch.empty(
                shape,
                dtype=dtype,
                device="meta"
            )

            for name, (shape, dtype)
            in profile_spec().items()
        }

        validate_profile(
            bound,
            torch.device("meta")
        )

        bound["x"] = torch.empty(
            (2, 4096),
            dtype=torch.float16,
            device="meta"
        )

        with self.assertRaises(RuntimeError):

            validate_profile(
                bound,
                torch.device("meta")
            )

    def test_extracted_decoder_dispatch(self):

        # Execute only the extracted Python dispatcher,
        # with meta tensors and mocked kernel/GEMM calls.
        # This checks actual workspace bindings without
        # importing Triton or launching GPU operations.

        tree = ast.parse(
            (
                ROOT
                / "kernels"
                / "decoder_ops.py"
            ).read_text()
        )

        raw = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "dynamic_decoder"
        )

        bound = {

            name: torch.empty(
                shape,
                dtype=dtype,
                device="meta"
            )

            for name, (shape, dtype)
            in profile_spec().items()
        }

        weights = {
            name: t
            for name, t in bound.items()
            if name.startswith("w")
        }

        s, packed_s = make_workspace(
            torch.device("meta")
        )

        packed_w = {
            "qkv": torch.empty(
                (4096, 6144),
                dtype=torch.float16,
                device="meta"
            ),

            "gu": torch.empty(
                (4096, 22016),
                dtype=torch.float16,
                device="meta"
            ),
        }

        retained = (
            *bound.values(),
            *packed_w.values(),
            *s.values(),
            *packed_s.values(),
        )

        calls = []

        def gemm(a, b, c):

            for t in (a, b, c):

                self.assertTrue(
                    any(
                        t is ref
                        for ref in retained
                    )
                )

            self.assertEqual(
                a.shape[1],
                b.shape[0]
            )

            self.assertEqual(
                tuple(c.shape),
                (
                    a.shape[0],
                    b.shape[1]
                )
            )

            calls.append(
                (
                    a.shape[0],
                    b.shape[1],
                    a.shape[1]
                )
            )

            return c

        def mock_kernel(*args, **kwargs):

            return None

        namespace = {
            "torch": torch,
            "decoder_rms": mock_kernel,
            "decoder_swiglu": mock_kernel,
            "dynamic_attention": mock_kernel,
            "add_rms_keep": mock_kernel,
            "triton_add": mock_kernel,
        }

        module = ast.Module(
            body=[raw],
            type_ignores=[]
        )

        exec(
            compile(
                ast.fix_missing_locations(module),
                "<decoder_dispatch>",
                "exec"
            ),
            namespace
        )

        result = namespace["dynamic_decoder"](
            bound["x"],
            bound["cos"],
            bound["sin"],
            bound["kc"],
            bound["vc"],
            bound["pos"],
            weights,
            s,
            packed_w,
            packed_s,
            gemm
        )

        self.assertIs(
            result,
            s["y"]
        )

        self.assertEqual(
            calls,
            [
                (1, 6144, 4096),
                (1, 4096, 4096),
                (1, 22016, 4096),
                (1, 4096, 11008),
            ]
        )

        print("PACKED_DECODER_GEMM_COUNT=4")


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )

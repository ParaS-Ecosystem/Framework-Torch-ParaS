"""Host-only validation of the heterogeneous GEMM layer."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "torch_paras"
    / "compiler"
)

spec = importlib.util.spec_from_file_location(
    "portable_compiler_test",
    ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)]
)

package = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = package

spec.loader.exec_module(package)

from portable_compiler_test.runtime.gemm import (
    GemmError,
    PROVIDERS,
    validate_gemm_layout,
)

from portable_compiler_test.runtime.target import (
    select_vendor,
    validate_target_backend,
    UnsupportedRuntime,
)

from portable_compiler_test.runtime.native import (
    validate_mapping,
)


class MockTensor:

    def __init__(
        self,
        shape,
        pointer,
        dtype="float16",
        contiguous=True
    ):

        self.shape = shape
        self.pointer = pointer
        self.dtype = dtype
        self.contiguous = contiguous

    def data_ptr(self):

        return self.pointer

    def is_contiguous(self):

        return self.contiguous

    def numel(self):

        n = 1

        for dim in self.shape:

            n *= dim

        return n

    def element_size(self):

        return 2


class PortableGemmTests(unittest.TestCase):

    def setUp(self):

        self.a = MockTensor((2, 4), 4096)

        self.b = MockTensor((4, 3), 8192)

        self.c = MockTensor((2, 3), 16384)

    def validate(self):

        return validate_gemm_layout(
            self.a,
            self.b,
            self.c,
            "float16"
        )

    def test_cuda_provider(self):

        self.assertEqual(
            select_vendor("12.1", None),
            ("nvidia", "cuda")
        )

        self.assertEqual(
            PROVIDERS["cuda"],
            "clap_cuda"
        )

    def test_hip_provider(self):

        self.assertEqual(
            select_vendor(None, "6.2"),
            ("amd", "hip")
        )

        self.assertEqual(
            PROVIDERS["hip"],
            "direct_rocblas"
        )

    def test_backend_mismatch(self):

        with self.assertRaises(UnsupportedRuntime):

            validate_target_backend(
                "cuda", "hip"
            )

    def test_cuda_mapping(self):

        validate_mapping(
            "cuda", 1,
            "cuda", 1,
            4096
        )

    def test_hip_mapping(self):

        validate_mapping(
            "hip", 0,
            "hip", 0,
            4096
        )

    def test_mapping_mismatch(self):

        with self.assertRaises(UnsupportedRuntime):

            validate_mapping(
                "hip", 0,
                "hip", 1,
                4096
            )

    def test_valid_gemm(self):

        self.assertEqual(
            self.validate(),
            (2, 3, 4)
        )

    def test_invalid_dtype(self):

        self.a.dtype = "float32"

        with self.assertRaises(GemmError):
            self.validate()

    def test_invalid_rank(self):

        self.a.shape = (8,)

        with self.assertRaises(GemmError):
            self.validate()

    def test_invalid_inner_dimension(self):

        self.b.shape = (5, 3)

        with self.assertRaises(GemmError):
            self.validate()

    def test_invalid_output_shape(self):

        self.c.shape = (2, 4)

        with self.assertRaises(GemmError):
            self.validate()

    def test_noncontiguous(self):

        self.a.contiguous = False

        with self.assertRaises(GemmError):
            self.validate()

    def test_exact_output_alias(self):

        self.c.pointer = self.a.pointer

        with self.assertRaises(GemmError):
            self.validate()

    def test_partial_output_overlap(self):

        self.c.pointer = self.a.pointer + 2

        with self.assertRaises(GemmError):
            self.validate()

    def test_output_overlaps_b(self):

        self.c.pointer = self.b.pointer + 2

        with self.assertRaises(GemmError):
            self.validate()

    def test_zero_dimension(self):

        self.a.shape = (0, 4)

        self.c.shape = (0, 3)

        with self.assertRaises(GemmError):
            self.validate()

    def test_lazy_dependencies(self):

        # Check in a fresh process, since a full
        # regression suite may already import torch.

        code = """
import importlib.util
import sys
from pathlib import Path

root = Path(sys.argv[1])

spec = importlib.util.spec_from_file_location(
    "isolated_compiler",
    root / "__init__.py",
    submodule_search_locations=[str(root)]
)

module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = module

spec.loader.exec_module(module)

assert "torch" not in sys.modules
assert "triton" not in sys.modules
"""

        subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(ROOT)
            ],
            check=True
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)

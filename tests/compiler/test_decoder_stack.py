"""Test stack ownership and state transitions without GPU."""

import importlib.util
import os
import sys
import unittest

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch


ROOT = Path(os.environ.get(
    "PTSYCL_COMPILER_TEST_ROOT",
    str(
        Path(__file__).resolve().parents[2]
        / "python"
        / "torch_paras"
        / "compiler"
    )
))

spec = importlib.util.spec_from_file_location(
    "stack_compiler_test",
    ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)]
)

package = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = package

spec.loader.exec_module(package)

from stack_compiler_test import stack as s


class FakeRuntime:

    def __init__(self):

        self.device = torch.device("cpu")

        self.native_index = 0
        self.paras_index = 0

        self._C = self

        self.executions = 0

        self.poisoned = False

    def check_owner(self):
        pass

    def check_active(self):

        if self.poisoned:
            raise RuntimeError("Runtime poisoned")

    def validate_tensor(self, tensor):

        assert tensor.device == self.device

    def synchronize(self, index=None):
        pass

    def execute(self, launch, buffers):

        self.check_active()

        assert buffers

        self.executions += 1

        self.retained = tuple(buffers)

        try:

            return launch()

        except BaseException:

            self.poisoned = True

            raise


class FakeGemm:

    def __init__(self, runtime):

        self.runtime = runtime

    def submit(self, *args):

        raise AssertionError(
            "Mock decoder must not call GPU GEMM"
        )


class FakePlan:

    def __init__(self, runtime, gemm, bound):

        self.runtime = runtime

        self.weights = {
            name: bound[name]
            for name in s.WEIGHT_NAMES
        }

        self.caches = (
            bound["kc"],
            bound["vc"]
        )

        self.cache_versions = tuple(
            t._version for t in self.caches
        )

        self.workspace = {
            "y": torch.empty_like(bound["x"])
        }

        self.packed_weights = {}
        self.packed_workspace = {}

        self.poisoned = False
        self.closed = False
        self.steps = 0

        self.next_position = None

    def guard(self, bound):

        if self.poisoned:
            raise RuntimeError("Plan poisoned")

        if self.cache_versions != tuple(
            t._version for t in self.caches
        ):

            raise RuntimeError(
                "External cache mutation"
            )

    def dynamic_decoder(
        self,
        x, cos, sin,
        kc, vc, pos,
        weights,
        workspace,
        packed_weights,
        packed_workspace,
        gemm
    ):

        # Check actual retained references.

        for tensor in (
            x, cos, sin, kc, vc, pos,
            *weights.values(),
            workspace["y"]
        ):

            assert any(
                tensor is retained
                for retained in self.runtime.retained
            )

        self.last_input = x

        self.workspace["y"].copy_(
            x + 1
        )

        return self.workspace["y"]

    def copy_static(self, src, dst):

        dst.copy_(src)

    def close(self):

        self.closed = True


class StackTests(unittest.TestCase):

    def setUp(self):

        self.runtime = FakeRuntime()

        self.gemm = FakeGemm(
            self.runtime
        )

        self.inputs = {
            "x": torch.zeros(
                (1, s.DH),
                dtype=torch.float16
            ),

            "cos": torch.ones(
                (1, 64)
            ),

            "sin": torch.zeros(
                (1, 64)
            ),

            "pos": torch.zeros(
                (1,),
                dtype=torch.int32
            )
        }

        self.layers = tuple(
            {
                name: torch.zeros(1)
                for name in s.LAYER_NAMES
            }
            for _ in range(2)
        )

        self.ctx = torch.no_grad()

        self.ctx.__enter__()

        self.addCleanup(
            self.ctx.__exit__,
            None, None, None
        )

        plan_patch = patch.object(
            s,
            "DecoderExecutionPlan",
            FakePlan
        )

        device_patch = patch.object(
            torch.cuda,
            "device",
            lambda *a, **kw: nullcontext()
        )

        plan_patch.start()
        device_patch.start()

        self.addCleanup(plan_patch.stop)
        self.addCleanup(device_patch.stop)

        self.stack = s.DecoderStack(
            self.runtime,
            self.gemm,
            self.inputs,
            self.layers
        )

    def test_linked_execution(self):

        result = self.stack.step(
            self.inputs
        )

        torch.testing.assert_close(
            result,
            torch.full_like(result, 2)
        )

        self.assertIs(
            self.stack._plans[1].last_input,
            self.stack._plans[0].workspace["y"]
        )

        self.assertEqual(
            self.runtime.executions,
            1
        )

        self.assertEqual(
            self.stack.steps,
            1
        )

        self.assertEqual(
            self.stack.next_position,
            1
        )

        print("DIRECT_LAYER_HANDOFF_PASS")

    def test_independent_outputs(self):

        first = self.stack.step(
            self.inputs
        )

        self.inputs["pos"].fill_(1)

        self.inputs["x"].fill_(3)

        second = self.stack.step(
            self.inputs
        )

        self.assertNotEqual(
            first.data_ptr(),
            second.data_ptr()
        )

        torch.testing.assert_close(
            first,
            torch.full_like(first, 2)
        )

        torch.testing.assert_close(
            second,
            torch.full_like(second, 5)
        )

    def test_skipped_position(self):

        self.inputs["pos"].fill_(1)

        with self.assertRaisesRegex(
            RuntimeError,
            "sequential"
        ):

            self.stack.step(self.inputs)

        self.assertEqual(
            self.runtime.executions,
            0
        )

    def test_duplicate_position(self):

        self.stack.step(self.inputs)

        with self.assertRaisesRegex(
            RuntimeError,
            "sequential"
        ):

            self.stack.step(self.inputs)

        self.assertEqual(
            self.runtime.executions,
            1
        )

    def test_capacity_rejection(self):

        self.inputs["pos"].fill_(
            s.CAPACITY
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "capacity"
        ):

            self.stack.step(self.inputs)

        self.assertEqual(
            self.runtime.executions,
            0
        )

    def test_external_cache_mutation(self):

        self.layers[1]["kc"].add_(1)

        with self.assertRaisesRegex(
            RuntimeError,
            "External cache mutation"
        ):

            self.stack.step(self.inputs)

        self.assertEqual(
            self.runtime.executions,
            0
        )

    def test_cross_layer_alias_rejection(self):

        self.layers[1]["kc"] = (
            self.layers[0]["kc"]
        )

        with self.assertRaises(RuntimeError):

            s.DecoderStack(
                self.runtime,
                self.gemm,
                self.inputs,
                self.layers
            )

    def test_partial_failure(self):

        def failure(*args, **kwargs):

            raise RuntimeError(
                "Injected second-layer failure"
            )

        self.stack._plans[1].dynamic_decoder = (
            failure
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Injected"
        ):

            self.stack.step(self.inputs)

        self.assertTrue(
            self.stack.poisoned
        )

        self.assertEqual(
            self.stack.steps,
            0
        )

        self.assertEqual(
            self.stack.next_position,
            0
        )

        self.assertTrue(
            all(
                plan.poisoned
                for plan in self.stack._plans
            )
        )

        with self.assertRaises(RuntimeError):

            self.stack.step(self.inputs)

        self.assertEqual(
            self.runtime.executions,
            1
        )

        print("STACK_FAILURE_ISOLATION_PASS")

    def test_close(self):

        self.stack.close()

        self.stack.close()

        with self.assertRaisesRegex(
            RuntimeError,
            "closed"
        ):

            self.stack.step(self.inputs)

        self.assertTrue(
            all(
                plan.closed
                for plan in self.stack._plans
            )
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)

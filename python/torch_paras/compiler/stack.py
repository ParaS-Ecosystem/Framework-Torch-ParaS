"""Experimental synchronous GPU-resident decoder stack.

The same implementation is used for CUDA and HIP.

All weights, caches and workspaces must be exclusively
owned by the caller/session during execution.
"""

import torch

from .execution_plan import (
    DecoderExecutionPlan,
    CAPACITY,
    DH,
    inference_only,
    validate_disjoint,
)

from .patterns import WEIGHT_NAMES


TOKEN_NAMES = (
    "x", "cos", "sin", "pos"
)

LAYER_NAMES = (
    *WEIGHT_NAMES,
    "kc", "vc"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


class DecoderStack:

    def __init__(
        self,
        runtime,
        gemm,
        inputs,
        layers,
        prefix=0
    ):

        runtime.check_active()

        inference_only()

        require(
            gemm.runtime is runtime,
            "GEMM/runtime mismatch"
        )

        require(
            type(prefix) is int
            and 0 <= prefix < CAPACITY,
            "Invalid initial cache prefix"
        )

        require(
            set(inputs) == set(TOKEN_NAMES),
            "Incorrect token inputs"
        )

        layers = tuple(
            dict(layer)
            for layer in layers
        )

        require(
            bool(layers),
            "Decoder stack requires at least one layer"
        )

        for layer in layers:

            require(
                set(layer) == set(LAYER_NAMES),
                "Incomplete decoder layer bindings"
            )

        # Reject overlapping cache or weight storage
        # across independent layers.

        validate_disjoint((
            *inputs.values(),
            *(
                tensor
                for layer in layers
                for tensor in layer.values()
            )
        ))

        self.runtime = runtime
        self.gemm = gemm

        self._layers = layers
        self._plans = []

        self.next_position = prefix

        self.steps = 0

        self.closed = False
        self.poisoned = False

        x = inputs["x"]

        try:

            for layer in layers:

                bound = {
                    **inputs,
                    **layer,
                    "x": x
                }

                plan = DecoderExecutionPlan(
                    runtime,
                    gemm,
                    bound
                )

                self._plans.append(plan)

                # The next decoder directly consumes
                # the previous decoder's GPU output.

                x = plan.workspace["y"]

        except BaseException:

            self.poisoned = True

            # Finish already-created plans before
            # propagating initialization failure.

            for plan in reversed(self._plans):

                plan.close()

            raise

    def check_active(self):

        self.runtime.check_active()

        require(
            not self.closed,
            "Decoder stack is closed"
        )

        require(
            not self.poisoned,
            "Decoder stack is poisoned"
        )

    def bindings(self, inputs):

        require(
            set(inputs) == set(TOKEN_NAMES),
            "Incorrect token input bindings"
        )

        x = inputs["x"]

        result = []

        for layer, plan in zip(
            self._layers,
            self._plans
        ):

            bound = {
                **inputs,
                **layer,
                "x": x
            }

            result.append(bound)

            x = plan.workspace["y"]

        return tuple(result)

    def step(self, inputs):

        self.check_active()

        inference_only()

        inputs = dict(inputs)

        require(
            set(inputs) == set(TOKEN_NAMES),
            "Incorrect token inputs"
        )

        validate_disjoint((
            *inputs.values(),
            *(
                tensor
                for layer in self._layers
                for tensor in layer.values()
            )
        ))

        bindings = self.bindings(inputs)

        # Check every layer before any cache mutation.

        for plan, bound in zip(
            self._plans,
            bindings
        ):

            plan.guard(bound)

        runtime = self.runtime

        with torch.cuda.device(
            runtime.native_index
        ):

            runtime.validate_tensor(
                inputs["pos"]
            )

        runtime._C.synchronize(
            runtime.paras_index
        )

        position = int(
            inputs["pos"].cpu().item()
        )

        require(
            0 <= position < CAPACITY,
            "KV cache capacity exceeded"
        )

        require(
            position == self.next_position,
            "Unexpected sequential position"
        )

        output = torch.empty(
            (1, DH),
            dtype=torch.float16,
            device=runtime.device
        )

        buffers = list(inputs.values())

        # Retain all tensor objects referenced by
        # the complete stack, including workspace views.

        for plan, bound in zip(
            self._plans,
            bindings
        ):

            buffers.extend(bound.values())

            buffers.extend(
                plan.packed_weights.values()
            )

            buffers.extend(
                plan.workspace.values()
            )

            buffers.extend(
                plan.packed_workspace.values()
            )

        buffers.append(output)

        # Deduplicate tensor identities, not addresses.

        retained = tuple({
            id(t): t
            for t in buffers
        }.values())

        versions_before = tuple(
            tuple(
                t._version
                for t in plan.caches
            )
            for plan in self._plans
        )

        def submit_stack():

            previous = inputs["x"]

            for plan, bound in zip(
                self._plans,
                bindings
            ):

                require(
                    bound["x"] is previous,
                    "Incorrect layer activation handoff"
                )

                # Raw Triton cache writes bypass
                # PyTorch mutation accounting.

                for cache in plan.caches:

                    torch.autograd.graph.increment_version(
                        cache
                    )

                previous = plan.dynamic_decoder(
                    bound["x"],
                    bound["cos"],
                    bound["sin"],
                    *plan.caches,
                    bound["pos"],
                    plan.weights,
                    plan.workspace,
                    plan.packed_weights,
                    plan.packed_workspace,
                    self.gemm.submit
                )

                require(
                    previous is plan.workspace["y"],
                    "Unexpected decoder output storage"
                )

            # Copy only the final result.
            # No intermediate activation copies.

            self._plans[-1].copy_static(
                previous,
                output
            )

            torch.autograd.graph.increment_version(
                output
            )

            return output

        try:

            # A single native submission region
            # contains every layer.

            result = runtime.execute(
                submit_stack,
                retained
            )

            versions_after = tuple(
                tuple(
                    t._version
                    for t in plan.caches
                )
                for plan in self._plans
            )

            expected = tuple(
                tuple(v + 1 for v in pair)
                for pair in versions_before
            )

            require(
                versions_after == expected,
                "Unexpected cache mutation count"
            )

        except BaseException:

            # Some earlier layers may already
            # have mutated their cache.

            self.poisoned = True

            for plan in self._plans:

                plan.poisoned = True

            # Never retry this token in this stack.

            raise

        for plan, versions in zip(
            self._plans,
            versions_after
        ):

            plan.cache_versions = versions

            plan.next_position = position + 1

            plan.steps += 1

        self.next_position = position + 1

        self.steps += 1

        return result

    def describe(self):

        return {
            "layers": len(self._plans),
            "steps": self.steps,
            "next_position": self.next_position,
            "gemms_per_token": 4 * len(self._plans),
            "graph_replay": False,
            "poisoned": self.poisoned,
            "closed": self.closed
        }

    def close(self):

        self.runtime.check_owner()

        if self.closed:
            return

        self.runtime.synchronize()

        for plan in reversed(self._plans):

            plan.close()

        self.closed = True

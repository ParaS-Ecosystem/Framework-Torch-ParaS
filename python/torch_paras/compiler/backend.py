"""Opt-in strict FX backend for the supported decoder."""

from .patterns import match_decoder

from .execution_plan import DecoderExecutionPlan


class CompilerBackend:

    def __init__(self, runtime, gemm):

        runtime.check_active()

        if gemm.runtime is not runtime:

            raise RuntimeError(
                "GEMM/runtime mismatch"
            )

        self.runtime = runtime
        self.gemm = gemm

        self.plans = []

        self.compilations = 0
        self.closed = False

    def __call__(
        self,
        gm,
        example_inputs
    ):

        if self.closed:

            raise RuntimeError(
                "Compiler backend closed"
            )

        # Validate the complete graph before
        # allocating a plan or submitting kernels.

        order, wrapped = match_decoder(gm)

        if len(example_inputs) != len(order):

            raise RuntimeError(
                "FX placeholder count mismatch"
            )

        self.compilations += 1

        plan = None

        def execute(*args):

            nonlocal plan

            if self.closed:

                raise RuntimeError(
                    "Compiler backend closed"
                )

            if len(args) != len(order):

                raise RuntimeError(
                    "Incorrect runtime argument count"
                )

            bound = dict(
                zip(order, args)
            )

            # Dynamo example tensors can be fake.
            # Allocate only with real execution tensors.

            if plan is None:

                plan = DecoderExecutionPlan(
                    self.runtime,
                    self.gemm,
                    bound
                )

                self.plans.append(plan)

            result = plan.run(bound)

            return (
                (result,)
                if wrapped
                else result
            )

        return execute

    def close(self):

        self.runtime.check_owner()

        if self.closed:
            return

        for plan in self.plans:

            plan.close()

        self.plans.clear()

        self.closed = True

"""Common NVIDIA/AMD acceptance test.

Execute only after building Torch-ParaS and the native
GEMM bridge on the corresponding approved GPU server.

This file is not run by the host-only regression.
"""

import argparse
import statistics
import time

import torch
import torch_paras

from torch_paras.compiler import (
    NativeRuntime,
    DeviceGemm,
    make_decoder_backend,
    make_decoder_stack,
)

from torch_paras.compiler.execution_plan import (
    profile_spec,
    make_workspace,
    CAPACITY,
    DH,
)

from torch_paras.compiler.patterns import (
    ALL_NAMES,
    WEIGHT_NAMES,
)

from torch_paras.compiler.reference import (
    flat_full_decoder,
)

from torch_paras.compiler.kernels.decoder_ops import (
    dynamic_decoder,
)


def make_layer(seed, prefix):

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    result = {}

    specs = profile_spec()

    for name in WEIGHT_NAMES:

        shape, dtype = specs[name]

        tensor = torch.empty(
            shape,
            dtype=dtype
        )

        if name in ("wn1", "wn2"):

            tensor.fill_(1)

        else:

            tensor.normal_(
                mean=0,
                std=shape[0] ** -0.5,
                generator=generator
            )

        result[name] = tensor

    for name in ("kc", "vc"):

        shape, dtype = specs[name]

        cache = torch.zeros(
            shape,
            dtype=dtype
        )

        if prefix:

            cache[:prefix].normal_(
                mean=0,
                std=0.1,
                generator=generator
            )

        result[name] = cache

    return result


def make_input(position):

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(52000 + position)

    phase = position / (
        10000 ** (
            torch.arange(64).float() / 64
        )
    )

    return {
        "x": torch.randn(
            (1, DH),
            generator=generator
        ).half(),

        "cos": phase.cos().reshape(1, 64),

        "sin": phase.sin().reshape(1, 64),

        "pos": torch.tensor(
            [position],
            dtype=torch.int32
        )
    }


def move(values, device):

    return {
        name: t.to(device)
        for name, t in values.items()
    }


def compare(actual, expected, label):

    a = actual.cpu()
    b = expected.cpu()

    assert torch.isfinite(a).all()

    torch.testing.assert_close(
        a,
        b,
        atol=2e-2,
        rtol=2e-2,
        msg=label
    )


def eager_layer(inputs, layer):

    bound = {
        **inputs,
        **layer
    }

    return flat_full_decoder(
        *(
            bound[name]
            for name in ALL_NAMES
        )
    )


class NativeTritonStack:

    """Same Triton decoder kernels with native torch.mm."""

    def __init__(self, layers, device):

        self.layers = layers

        self.plans = []

        for layer in layers:

            weights = {
                name: layer[name]
                for name in WEIGHT_NAMES
            }

            packed_weights = {
                "qkv": torch.cat(
                    (
                        weights["wq"],
                        weights["wk"],
                        weights["wv"]
                    ),
                    dim=1
                ),

                "gu": torch.cat(
                    (
                        weights["wg"],
                        weights["wu"]
                    ),
                    dim=1
                )
            }

            workspace, packed_workspace = (
                make_workspace(device)
            )

            self.plans.append((
                layer,
                weights,
                packed_weights,
                workspace,
                packed_workspace
            ))

    def step(self, inputs):

        x = inputs["x"]

        def gemm(a, b, c):

            return torch.mm(
                a, b, out=c
            )

        for (
            layer,
            weights,
            packed_weights,
            workspace,
            packed_workspace
        ) in self.plans:

            x = dynamic_decoder(
                x,
                inputs["cos"],
                inputs["sin"],
                layer["kc"],
                layer["vc"],
                inputs["pos"],
                weights,
                workspace,
                packed_weights,
                packed_workspace,
                gemm
            )

        return x.clone()


def check_caches(
    paras_layers,
    native_layers,
    initial,
    prefix,
    stop
):

    for pa, na, original in zip(
        paras_layers,
        native_layers,
        initial
    ):

        for name in ("kc", "vc"):

            actual = pa[name].cpu()

            expected = na[name].cpu()

            torch.testing.assert_close(
                actual[prefix:stop],
                expected[prefix:stop],
                atol=5e-3,
                rtol=1e-2
            )

            assert torch.equal(
                actual[:prefix],
                original[name][:prefix]
            )

            assert torch.equal(
                actual[stop:],
                original[name][stop:]
            )


def check_compiler(
    runtime,
    gemm,
    native_device
):

    cpu_layer = make_layer(2026, 0)

    cpu_input = make_input(0)

    paras_layer = move(
        cpu_layer,
        runtime.device
    )

    native_layer = move(
        cpu_layer,
        native_device
    )

    paras_input = move(
        cpu_input,
        runtime.device
    )

    native_input = move(
        cpu_input,
        native_device
    )

    backend = make_decoder_backend(
        runtime,
        gemm
    )

    try:

        compiled = torch.compile(
            flat_full_decoder,
            backend=backend,
            fullgraph=True,
            dynamic=False
        )

        bound = {
            **paras_input,
            **paras_layer
        }

        actual = compiled(
            *(
                bound[name]
                for name in ALL_NAMES
            )
        )

        reference = eager_layer(
            native_input,
            native_layer
        )

        torch.cuda.synchronize(
            native_device
        )

        compare(
            actual,
            reference,
            "Compiled decoder output"
        )

        check_caches(
            [paras_layer],
            [native_layer],
            [cpu_layer],
            0,
            1
        )

        assert backend.compilations >= 1

        print(
            "REAL_TORCH_COMPILE_PASS",
            runtime.target.vendor,
            flush=True
        )

    finally:

        backend.close()

        torch._dynamo.reset()


def check_stack(
    runtime,
    gemm,
    native_device,
    prefix,
    depth
):

    steps = 8

    assert prefix + steps <= CAPACITY

    initial = [
        make_layer(
            2026 + i,
            prefix
        )
        for i in range(depth)
    ]

    paras_layers = [
        move(layer, runtime.device)
        for layer in initial
    ]

    native_layers = [
        move(layer, native_device)
        for layer in initial
    ]

    eager_layers = [
        move(layer, native_device)
        for layer in initial
    ]

    cpu_inputs = [
        make_input(prefix + i)
        for i in range(steps)
    ]

    paras_inputs = [
        move(row, runtime.device)
        for row in cpu_inputs
    ]

    native_inputs = [
        move(row, native_device)
        for row in cpu_inputs
    ]

    runtime._C.synchronize(
        runtime.paras_index
    )

    native_stack = NativeTritonStack(
        native_layers,
        native_device
    )

    stack = make_decoder_stack(
        runtime,
        gemm,
        paras_inputs[0],
        paras_layers,
        prefix=prefix
    )

    native_times = []
    paras_times = []

    retained_outputs = []

    try:

        for i in range(steps):

            # Rotate backend ordering to reduce
            # systematic timing-order bias.

            order = (
                ("native", "paras")
                if i % 2 == 0
                else ("paras", "native")
            )

            outputs = {}

            for name in order:

                torch.cuda.synchronize(
                    native_device
                )

                start = time.perf_counter_ns()

                if name == "native":

                    result = native_stack.step(
                        native_inputs[i]
                    )

                else:

                    result = stack.step(
                        paras_inputs[i]
                    )

                torch.cuda.synchronize(
                    native_device
                )

                elapsed = (
                    time.perf_counter_ns()
                    - start
                ) / 1000

                outputs[name] = result

                # First four tokens are warmup.

                if i >= 4:

                    if name == "native":

                        native_times.append(
                            elapsed
                        )

                    else:

                        paras_times.append(
                            elapsed
                        )

            compare(
                outputs["paras"],
                outputs["native"],
                "Native Triton comparison"
            )

            # Independent eager mathematical reference.

            reference = native_inputs[i]["x"]

            for layer in eager_layers:

                reference = eager_layer(
                    {
                        **native_inputs[i],
                        "x": reference
                    },
                    layer
                )

            compare(
                outputs["paras"],
                reference,
                "Independent eager comparison"
            )

            retained_outputs.append((
                outputs["paras"],
                outputs["paras"].cpu().clone()
            ))

            print(
                "GPU_STACK_TOKEN_PASS",
                runtime.target.vendor,
                prefix + i,
                flush=True
            )

        check_caches(
            paras_layers,
            native_layers,
            initial,
            prefix,
            prefix + steps
        )

        check_caches(
            paras_layers,
            eager_layers,
            initial,
            prefix,
            prefix + steps
        )

        for tensor, expected in retained_outputs:

            assert torch.equal(
                tensor.cpu(),
                expected
            )

        assert stack.next_position == (
            prefix + steps
        )

        assert stack.steps == steps

        native_us = statistics.median(
            native_times
        )

        paras_us = statistics.median(
            paras_times
        )

        print(
            "GPU_STACK_ACCEPTANCE_PASS",
            f"vendor={runtime.target.vendor}",
            f"prefix={prefix}",
            f"layers={depth}",
            f"native_us={native_us:.3f}",
            f"paras_us={paras_us:.3f}",
            f"ratio={native_us/paras_us:.3f}",
            flush=True
        )

    finally:

        stack.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--paras-index",
        type=int,
        required=True
    )

    parser.add_argument(
        "--native-index",
        type=int,
        required=True
    )

    parser.add_argument(
        "--layers",
        type=int,
        default=2
    )

    parser.add_argument(
        "--gemm-library",
        required=True
    )

    args = parser.parse_args()

    assert 1 <= args.layers <= 4

    native_device = torch.device(
        "cuda",
        args.native_index
    )

    runtime = NativeRuntime(
        args.paras_index,
        args.native_index
    )

    gemm = None

    try:

        gemm = DeviceGemm(
            runtime,
            library_path=args.gemm_library
        )

        print(
            "RUNTIME_TARGET",
            runtime.describe(),
            flush=True
        )

        print(
            "GEMM_PROVIDER",
            gemm.provider,
            flush=True
        )

        with torch.cuda.device(
            args.native_index
        ), torch.no_grad():

            if runtime.target.backend == "cuda":

                torch.backends.cuda.matmul.\
                    allow_fp16_reduced_precision_reduction = False

            check_compiler(
                runtime,
                gemm,
                native_device
            )

            for prefix in (
                0,
                127,
                CAPACITY - 8
            ):

                check_stack(
                    runtime,
                    gemm,
                    native_device,
                    prefix,
                    args.layers
                )

        print(
            "GPU_ACCEPTANCE_ALL_PASS",
            runtime.target.vendor
        )

    finally:

        if gemm is not None:

            gemm.close()

        runtime.close()


if __name__ == "__main__":

    main()

"""Matched BF16 operator benchmarks.

Same Triton kernel source, same GPU, same inputs.
No full model loading.
"""

import csv
import math
import os
import random
import statistics
import sys
import time

from pathlib import Path

import torch
import torch.nn.functional as F

import triton

import torch_paras

from torch_paras import _C

from torch_paras.compiler import NativeRuntime

from torch_paras.compiler.param2_ops import (
    Param2Operators,
    param2_rms_kernel,
    param2_swiglu_kernel,
)


WARMUP = 5
REPEATS = 30
BATCH = 32

CASES = (

    ("rms", 1, 64),
    ("rms", 8, 64),
    ("rms", 32, 64),
    ("rms", 256, 64),

    ("rms", 1, 2048),
    ("rms", 8, 2048),
    ("rms", 32, 2048),
    ("rms", 128, 2048),

    ("swiglu", 1, 2048),
    ("swiglu", 4, 2048),
    ("swiglu", 8, 2048),
    ("swiglu", 32, 2048),

    ("swiglu", 1, 4096),
    ("swiglu", 8, 4096),

    ("swiglu", 1, 9216),
    ("swiglu", 8, 9216),
)


POLICIES = (

    "native_eager",

    "native_triton",

    "paras_preallocated",

    "paras_adapter",

    "native_batch",

    "paras_batch",
)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def clock_us():

    return time.perf_counter_ns() / 1000.0


def percentile(values, q):

    ordered = sorted(values)

    return ordered[
        max(
            0,
            math.ceil(len(ordered) * q) - 1
        )
    ]


def make_inputs(kind, rows, width):

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(
        2026 + rows + width
    )

    x = torch.randn(
        (rows, width),
        generator=generator
    ).bfloat16()

    if kind == "rms":

        y = (
            0.9 + 0.2 * torch.rand(
                (width,),
                generator=generator
            )
        ).bfloat16()

    else:

        y = torch.randn(
            (rows, width),
            generator=generator
        ).bfloat16()

    return x, y


def eager_reference(kind, a, b):

    if kind == "rms":

        af = a.float()

        variance = af.pow(2).mean(
            dim=-1,
            keepdim=True
        )

        normalized = (
            af * torch.rsqrt(
                variance + 1e-6
            )
        ).bfloat16()

        return b * normalized

    return F.silu(a) * b


def launch_kernel(kind, a, b, out):

    if kind == "rms":

        width = a.shape[-1]

        rows = a.numel() // width

        param2_rms_kernel[(rows,)](
            a,
            b,
            out,
            WIDTH=width,
            EPS=1e-6,
            BLOCK=triton.next_power_of_2(width),
            num_warps=4,
            enable_fp_fusion=False
        )

    else:

        n = a.numel()

        param2_swiglu_kernel[
            (triton.cdiv(n, 256),)
        ](
            a,
            b,
            out,
            N=n,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False
        )


def compare(actual, expected, label):

    require(
        actual.dtype == torch.bfloat16,
        f"{label}: incorrect dtype"
    )

    actual = actual.cpu()

    require(
        bool(torch.isfinite(actual).all()),
        f"{label}: nonfinite result"
    )

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=8e-3,
        rtol=1e-2,
        msg=label
    )

    error = (
        actual.float()
        - expected.float()
    ).abs().max().item()

    return error


class OperatorCase:

    def __init__(
        self,
        runtime,
        ops,
        native_stream,
        kind,
        rows,
        width
    ):

        self.runtime = runtime
        self.ops = ops

        self.native_stream = native_stream

        self.kind = kind
        self.rows = rows
        self.width = width

        self.native_device = torch.device(
            "cuda",
            runtime.native_index
        )

        self.cpu_inputs = make_inputs(
            kind,
            rows,
            width
        )

        self.expected = eager_reference(
            kind,
            *self.cpu_inputs
        )

        with torch.cuda.stream(native_stream):

            self.native = tuple(
                t.to(self.native_device)
                for t in self.cpu_inputs
            )

            self.native_out = torch.empty_like(
                self.native[0]
            )

        native_stream.synchronize()

        self.paras = tuple(
            t.to(runtime.device)
            for t in self.cpu_inputs
        )

        self.paras_out = torch.empty_like(
            self.paras[0]
        )

        runtime._C.synchronize(
            runtime.paras_index
        )

        self.retained = (
            *self.paras,
            self.paras_out
        )

    def native_eager(self):

        with torch.cuda.stream(
            self.native_stream
        ):

            result = eager_reference(
                self.kind,
                *self.native
            )

        self.native_stream.synchronize()

        return result

    def native_triton(self):

        with torch.cuda.stream(
            self.native_stream
        ):

            launch_kernel(
                self.kind,
                *self.native,
                self.native_out
            )

            torch.autograd.graph.increment_version(
                self.native_out
            )

        self.native_stream.synchronize()

        return self.native_out

    def paras_preallocated(self):

        def submit():

            launch_kernel(
                self.kind,
                *self.paras,
                self.paras_out
            )

            torch.autograd.graph.increment_version(
                self.paras_out
            )

            return self.paras_out

        return self.runtime.execute(
            submit,
            self.retained
        )

    def paras_adapter(self):

        if self.kind == "rms":

            return self.ops.rms(
                *self.paras,
                1e-6
            )

        return self.ops.swiglu(
            *self.paras
        )

    def native_batch(self):

        with torch.cuda.stream(
            self.native_stream
        ):

            for _ in range(BATCH):

                launch_kernel(
                    self.kind,
                    *self.native,
                    self.native_out
                )

            torch.autograd.graph.increment_version(
                self.native_out
            )

        self.native_stream.synchronize()

        return self.native_out

    def paras_batch(self):

        def submit():

            for _ in range(BATCH):

                launch_kernel(
                    self.kind,
                    *self.paras,
                    self.paras_out
                )

            torch.autograd.graph.increment_version(
                self.paras_out
            )

            return self.paras_out

        return self.runtime.execute(
            submit,
            self.retained
        )

    def gpu_event_latency(self, backend):

        # Measure a sequence of kernel launches using
        # events on the actual execution stream.
        #
        # Event measurements exclude the outer
        # NativeRuntime preflight and completion wait.

        values = []

        for _ in range(5):

            begin = torch.cuda.Event(
                enable_timing=True
            )

            end = torch.cuda.Event(
                enable_timing=True
            )

            if backend == "native":

                with torch.cuda.stream(
                    self.native_stream
                ):

                    begin.record(
                        self.native_stream
                    )

                    for _ in range(BATCH):

                        launch_kernel(
                            self.kind,
                            *self.native,
                            self.native_out
                        )

                    end.record(
                        self.native_stream
                    )

                    torch.autograd.graph.increment_version(
                        self.native_out
                    )

                self.native_stream.synchronize()

            else:

                def submit():

                    begin.record(
                        self.runtime.stream
                    )

                    for _ in range(BATCH):

                        launch_kernel(
                            self.kind,
                            *self.paras,
                            self.paras_out
                        )

                    end.record(
                        self.runtime.stream
                    )

                    torch.autograd.graph.increment_version(
                        self.paras_out
                    )

                    return self.paras_out

                self.runtime.execute(
                    submit,
                    self.retained
                )

            elapsed = (
                begin.elapsed_time(end)
                * 1000.0
                / BATCH
            )

            require(
                math.isfinite(elapsed)
                and elapsed > 0,
                "Invalid GPU event timing"
            )

            values.append(elapsed)

        return statistics.median(values)

    def verify_inputs(self):

        for original, native, paras in zip(
            self.cpu_inputs,
            self.native,
            self.paras
        ):

            require(
                torch.equal(
                    native.cpu(),
                    original
                ),
                "Native input modified"
            )

            require(
                torch.equal(
                    paras.cpu(),
                    original
                ),
                "ParaS input modified"
            )


def run_case(case):

    label = (
        f"{case.kind}_"
        f"{case.rows}_"
        f"{case.width}"
    )

    print(
        "\n========== CASE ==========",
        label,
        flush=True
    )

    methods = {

        name: getattr(case, name)

        for name in POLICIES
    }

    samples = {

        name: []

        for name in POLICIES
    }

    outputs = {}

    # Compile kernels and initialize every
    # execution policy before measurements.

    for name in POLICIES:

        for _ in range(WARMUP):

            result = methods[name]()

        error = compare(
            result,
            case.expected,
            f"{label}_{name}"
        )

        outputs[name] = result

        print(
            "OPERATOR_POLICY_CORRECTNESS_PASS",
            f"case={label}",
            f"policy={name}",
            f"max_abs_error={error:.8f}",
            flush=True
        )

    # Interleave policies in deterministic random order
    # to reduce systematic timing-order bias.

    rng = random.Random(2026)

    for repeat in range(REPEATS):

        order = list(POLICIES)

        rng.shuffle(order)

        for name in order:

            start = clock_us()

            result = methods[name]()

            elapsed = (
                clock_us() - start
            )

            # Batched timings are amortized per
            # operator invocation, not token latency.

            count = (
                BATCH
                if name.endswith("_batch")
                else 1
            )

            elapsed /= count

            samples[name].append(elapsed)

            outputs[name] = result

    native_event = case.gpu_event_latency(
        "native"
    )

    paras_event = case.gpu_event_latency(
        "paras"
    )

    # Validate outputs again after benchmarking.

    for name in POLICIES:

        compare(
            outputs[name],
            case.expected,
            f"{label}_{name}_post"
        )

    case.verify_inputs()

    # Explicit native Triton versus ParaS
    # adapter numerical comparison.

    torch.testing.assert_close(
        outputs["paras_adapter"].cpu().float(),
        outputs["native_triton"].cpu().float(),
        atol=8e-3,
        rtol=1e-2
    )

    medians = {}

    summaries = []

    raw_rows = []

    for name, values in samples.items():

        require(
            len(values) == REPEATS,
            "Incomplete benchmark samples"
        )

        require(
            all(
                math.isfinite(v) and v > 0
                for v in values
            ),
            "Invalid timing sample"
        )

        median = statistics.median(values)

        medians[name] = median

        row = {

            "operator": case.kind,

            "rows": case.rows,

            "width": case.width,

            "policy": name,

            "median_us": median,

            "p95_us": percentile(values, .95),

            "max_us": max(values),

            "samples": len(values),

            "outliers_gt_5x": sum(
                v > 5 * median
                for v in values
            ),
        }

        summaries.append(row)

        print(
            "OPERATOR_BENCH_RESULT",
            " ".join(
                f"{k}={v:.3f}"
                if isinstance(v, float)
                else f"{k}={v}"
                for k, v in row.items()
            ),
            flush=True
        )

        for index, value in enumerate(values):

            raw_rows.append({

                "operator": case.kind,

                "rows": case.rows,

                "width": case.width,

                "policy": name,

                "repeat": index,

                "latency_us": value,
            })

    comparison = {

        "operator": case.kind,

        "rows": case.rows,

        "width": case.width,

        "native_eager_us":
            medians["native_eager"],

        "native_triton_us":
            medians["native_triton"],

        "paras_preallocated_us":
            medians["paras_preallocated"],

        "paras_adapter_us":
            medians["paras_adapter"],

        "native_batch_us":
            medians["native_batch"],

        "paras_batch_us":
            medians["paras_batch"],

        "native_gpu_event_us":
            native_event,

        "paras_gpu_event_us":
            paras_event,

        "runtime_overhead_estimate_us":
            medians["paras_preallocated"]
            - medians["native_triton"],

        "adapter_overhead_estimate_us":
            medians["paras_adapter"]
            - medians["paras_preallocated"],

        "paras_batch_amortization":
            medians["paras_preallocated"]
            / medians["paras_batch"],

        "paras_native_adapter_ratio":
            medians["paras_adapter"]
            / medians["native_triton"],

        "gpu_event_difference_pct":
            100 * (
                paras_event / native_event - 1
            ),
    }

    print(
        "OPERATOR_NATIVE_COMPARISON",
        " ".join(
            f"{k}={v:.3f}"
            if isinstance(v, float)
            else f"{k}={v}"
            for k, v in comparison.items()
        ),
        flush=True
    )

    print(
        "OPERATOR_CASE_PASS",
        label,
        flush=True
    )

    return (
        summaries,
        raw_rows,
        comparison
    )


def write_csv(path, rows):

    require(
        bool(rows),
        "No CSV records"
    )

    with path.open(
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)


def main():

    source = Path(sys.argv[1]).resolve()

    output_dir = Path(sys.argv[2])

    expected_extension = (
        source
        / "python"
        / "torch_paras"
        / "_C.so"
    ).resolve()

    require(
        Path(_C.__file__).resolve()
        == expected_extension,
        "Incorrect framework extension"
    )

    d = int(os.environ["CUDA_IDX"])

    p = int(os.environ["PARAS_IDX"])

    summary_rows = []

    raw_rows = []

    comparisons = []

    runtime = None

    with torch.cuda.device(d), torch.no_grad():

        try:

            runtime = NativeRuntime(
                paras_index=p,
                native_index=d
            )

            ops = Param2Operators(runtime)

            native_stream = torch.cuda.Stream(
                device=d
            )

            print(
                "RUNTIME_TARGET",
                runtime.describe(),
                flush=True
            )

            print(
                "TORCH_VERSION",
                torch.__version__
            )

            print(
                "TRITON_VERSION",
                triton.__version__
            )

            print(
                "NATIVE_DEVICE",
                torch.cuda.get_device_name(d)
            )

            for kind, rows, width in CASES:

                case = OperatorCase(
                    runtime,
                    ops,
                    native_stream,
                    kind,
                    rows,
                    width
                )

                summaries, samples, comparison = (
                    run_case(case)
                )

                summary_rows.extend(summaries)

                raw_rows.extend(samples)

                comparisons.append(comparison)

                native_stream.synchronize()

                runtime.synchronize()

                del case

            require(
                len(comparisons) == 16,
                "Missing benchmark cases"
            )

            require(
                len(summary_rows) == 96,
                "Missing benchmark groups"
            )

            require(
                len(raw_rows) == 2880,
                "Missing timing samples"
            )

            write_csv(
                output_dir / "operator_summary.csv",
                summary_rows
            )

            write_csv(
                output_dir / "operator_samples.csv",
                raw_rows
            )

            write_csv(
                output_dir / "native_comparison.csv",
                comparisons
            )

            print(
                "PARAM2_ADAPTER_STATS",
                ops.describe(),
                flush=True
            )

        finally:

            if runtime is not None:

                runtime.close()

    print(
        "PARAM2_OPERATOR_BENCHMARK_ALL_PASS",
        flush=True
    )


if __name__ == "__main__":

    main()

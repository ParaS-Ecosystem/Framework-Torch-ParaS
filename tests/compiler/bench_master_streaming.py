"""Compare operator and weight-streaming policies.

Real Param2 weights are loaded only once.

All policies use identical token inputs, independent KV
caches and the existing validated model adapter.
"""

import csv
import gc
import os
import statistics
import sys
import time

from pathlib import Path

import torch
import torch_paras

from torch_paras import _C

from torch_paras.compiler import NativeRuntime

from param2_acceptance import (
    load_model,
    install_streaming,
    install_router_observers,
    run_model,
    compare_runs,
    Param2Adapter,
)

from master_streaming import (
    CpuMasterLayer,
    tensor_slots,
    validate_cpu_storage,
    require,
)


MODEL = sys.argv[1]
SOURCE = Path(sys.argv[2]).resolve()
RESULT = Path(sys.argv[3])

REPEATS = int(os.environ["STREAM_REPEATS"])

STEPS = 2
LAYERS = 21

POLICIES = (
    "baseline_roundtrip",
    "triton_roundtrip",
    "baseline_master",
    "triton_master",
)

assert REPEATS >= 2


def now_ms():

    return time.perf_counter_ns() / 1e6


def validate_layer_independence(model):

    layers = tuple(model.model.layers)

    layer_module_ids = set()

    owners = {}

    ranges = []

    for index, layer in enumerate(layers):

        modules = {
            id(m) for m in layer.modules()
        }

        require(
            not modules.intersection(
                layer_module_ids
            ),
            "Module shared across decoder layers"
        )

        layer_module_ids.update(modules)

        slots = tensor_slots(layer)

        unique = validate_cpu_storage(slots)

        for key, tensor in unique.items():

            require(
                key not in owners,
                "Tensor shared across decoder layers"
            )

            owners[key] = index

            if tensor.numel():

                start = tensor.data_ptr()

                end = start + (
                    tensor.numel()
                    * tensor.element_size()
                )

                ranges.append((start, end))

    ranges.sort()

    for a, b in zip(ranges, ranges[1:]):

        require(
            a[1] <= b[0],
            "Overlapping decoder storage"
        )

    # Reject ties between streamed layers and
    # parameters outside the streamed layer set.

    for module in model.modules():

        if id(module) in layer_module_ids:
            continue

        tensors = (
            *module._parameters.values(),
            *module._buffers.values(),
        )

        for tensor in tensors:

            if tensor is not None:

                require(
                    id(tensor) not in owners,
                    "Streamed tensor tied to external module"
                )

    print(
        "LAYER_STORAGE_INDEPENDENCE_PASS",
        len(owners),
        flush=True
    )


class StreamingProfiler:

    def __init__(
        self,
        model,
        runtime,
        policy
    ):

        self.model = model
        self.runtime = runtime

        self.policy = policy

        self.master = policy.endswith(
            "_master"
        )

        self.layers = tuple(
            model.model.layers
        )

        self.handles = []
        self.pending = {}
        self.records = []

        self.masters = {}

        require(
            len(self.layers) == LAYERS,
            "Unexpected model layer count"
        )

        if self.master:

            validate_layer_independence(model)

            for index, layer in enumerate(
                self.layers
            ):

                self.masters[index] = (
                    CpuMasterLayer(
                        layer,
                        runtime
                    )
                )

    def sync(self):

        self.runtime.synchronize()

        torch_paras.synchronize(
            self.runtime.device
        )

    def before(self, index, module):

        require(
            not self.pending,
            "Unexpected nested streaming operation"
        )

        self.sync()

        start = now_ms()

        if self.master:

            master = self.masters[index]

            weight_bytes = master.weight_bytes

            master.upload()

        else:

            unique = {

                id(t): t

                for _, _, _, t
                in tensor_slots(module)
            }

            weight_bytes = sum(
                t.numel() * t.element_size()
                for t in unique.values()
            )

            del unique

            module.to(self.runtime.device)

        self.sync()

        self.pending[index] = {
            "start": start,
            "uploaded": now_ms(),
            "weight_bytes": weight_bytes,
        }

    def after(self, index, module):

        self.sync()

        computed = now_ms()

        state = self.pending[index]

        if self.master:

            self.masters[index].release()

            # No explicit weight copy back.
            d2h_weight_bytes = 0

        else:

            module.to("cpu")

            d2h_weight_bytes = (
                state["weight_bytes"]
            )

        self.sync()

        end = now_ms()

        state = self.pending.pop(index)

        record = {
            "layer": index,

            "weight_mib":
                state["weight_bytes"] / 1024**2,

            "upload_ms":
                state["uploaded"]
                - state["start"],

            "compute_ms":
                computed
                - state["uploaded"],

            "offload_ms":
                end - computed,

            "layer_total_ms":
                end - state["start"],

            "logical_h2d_weight_bytes":
                state["weight_bytes"],

            "logical_d2h_weight_bytes":
                d2h_weight_bytes,
        }

        require(
            all(
                record[field] >= 0
                for field in (
                    "upload_ms",
                    "compute_ms",
                    "offload_ms"
                )
            ),
            "Invalid timing record"
        )

        self.records.append(record)

        print(
            "STREAM_LAYER_COMPLETE",
            f"policy={self.policy}",
            f"layer={index}",
            f"upload_ms={record['upload_ms']:.3f}",
            f"compute_ms={record['compute_ms']:.3f}",
            f"offload_ms={record['offload_ms']:.3f}",
            flush=True
        )

    def install(self):

        require(
            not self.handles,
            "Streaming profiler already installed"
        )

        for index, layer in enumerate(
            self.layers
        ):

            def before_hook(
                module, args, idx=index
            ):

                self.before(idx, module)

            def after_hook(
                module, args, output, idx=index
            ):

                self.after(idx, module)

            self.handles.append(
                layer.register_forward_pre_hook(
                    before_hook
                )
            )

            self.handles.append(
                layer.register_forward_hook(
                    after_hook
                )
            )

    def verify_restored(self):

        require(
            not self.pending,
            "Unfinished layer execution"
        )

        for layer in self.layers:

            for _, _, name, tensor in tensor_slots(
                layer
            ):

                require(
                    tensor.device.type == "cpu",
                    f"Layer tensor not restored: {name}"
                )

        for master in self.masters.values():

            require(
                not master.active,
                "Master layer still active"
            )

            master.validate_cpu()

            master.validate_slots(master.cpu)

        print(
            "CPU_WEIGHT_RESTORATION_PASS",
            self.policy,
            flush=True
        )

    def remove(self):

        for handle in reversed(self.handles):

            handle.remove()

        self.handles.clear()

        # On a failed forward, restore only after
        # safe GPU completion can be established.

        for master in self.masters.values():

            if master.active:

                master.abort()


def write_csv(path, rows):

    require(
        bool(rows),
        "Missing benchmark rows"
    )

    with path.open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)


def summarize(
    policy,
    repeat,
    records,
    results
):

    require(
        len(records) == LAYERS * STEPS,
        "Incorrect layer record count"
    )

    summary = []
    details = []

    for step, result in enumerate(results):

        block = records[
            step * LAYERS:
            (step + 1) * LAYERS
        ]

        require(
            [row["layer"] for row in block]
            == list(range(LAYERS)),
            "Unexpected decoder layer order"
        )

        row = {
            "policy": policy,
            "repeat": repeat,
            "step": step,
            "context": result["length"],
            "wall_ms": result["ms"],
        }

        for field in (
            "upload_ms",
            "compute_ms",
            "offload_ms",
            "layer_total_ms",
            "logical_h2d_weight_bytes",
            "logical_d2h_weight_bytes",
        ):

            row[field] = sum(
                r[field] for r in block
            )

        row["transfer_ms"] = (
            row["upload_ms"]
            + row["offload_ms"]
        )

        row["transfer_pct"] = (
            100 * row["transfer_ms"]
            / row["wall_ms"]
        )

        row["outside_layers_ms"] = (
            row["wall_ms"]
            - row["layer_total_ms"]
        )

        if policy.endswith("_master"):

            require(
                row["logical_d2h_weight_bytes"] == 0,
                "Unexpected weight copy-back accounting"
            )

        summary.append(row)

        for layer in block:

            details.append({
                "policy": policy,
                "repeat": repeat,
                "step": step,
                **layer
            })

        print(
            "STREAM_PHASE_RESULT",
            " ".join(
                f"{k}={v:.3f}"
                if isinstance(v, float)
                else f"{k}={v}"
                for k, v in row.items()
            ),
            flush=True
        )

    return summary, details


def compare_policy(
    reference,
    candidate,
    policy
):

    # Reuse the established acceptance thresholds,
    # exact expert identity checks and token checks.

    compare_runs(
        reference,
        candidate
    )

    exact_logits = 0

    exact_cache_tensors = 0

    for base, opt in zip(
        reference,
        candidate
    ):

        require(
            base["token"] == opt["token"],
            "Generated token mismatch"
        )

        exact_logits += int(
            torch.equal(
                base["logits"],
                opt["logits"]
            )
        )

        for base_pair, opt_pair in zip(
            base["cache"],
            opt["cache"]
        ):

            for a, b in zip(
                base_pair, opt_pair
            ):

                exact_cache_tensors += int(
                    torch.equal(a, b)
                )

    print(
        "STREAM_POLICY_CORRECTNESS_PASS",
        f"policy={policy}",
        f"exact_logits={exact_logits}/{STEPS}",
        f"exact_cache_tensors="
        f"{exact_cache_tensors}/{STEPS * LAYERS * 2}",
        flush=True
    )


def report(rows):

    summary = {}

    for step in range(STEPS):

        for policy in POLICIES:

            selected = [
                row for row in rows
                if row["policy"] == policy
                and row["step"] == step
            ]

            require(
                len(selected) == REPEATS,
                "Incomplete timing samples"
            )

            fields = (
                "wall_ms",
                "upload_ms",
                "compute_ms",
                "offload_ms",
                "transfer_ms",
                "transfer_pct",
                "logical_h2d_weight_bytes",
                "logical_d2h_weight_bytes",
            )

            values = {

                field: statistics.median(
                    row[field]
                    for row in selected
                )

                for field in fields
            }

            summary[step, policy] = values

            print(
                "FINAL_STREAM_RESULT",
                f"step={step}",
                f"policy={policy}",
                " ".join(
                    f"{k}={v:.3f}"
                    for k, v in values.items()
                ),
                flush=True
            )

        baseline = summary[
            step, "baseline_roundtrip"
        ]

        triton = summary[
            step, "triton_roundtrip"
        ]

        master_base = summary[
            step, "baseline_master"
        ]

        master_triton = summary[
            step, "triton_master"
        ]

        print(
            "STREAM_OPTIMIZATION_COMPARISON",
            f"step={step}",

            f"baseline_streaming_speedup="
            f"{baseline['wall_ms']/master_base['wall_ms']:.4f}",

            f"triton_streaming_speedup="
            f"{triton['wall_ms']/master_triton['wall_ms']:.4f}",

            f"matched_master_triton_speedup="
            f"{master_base['wall_ms']/master_triton['wall_ms']:.4f}",

            f"combined_speedup="
            f"{baseline['wall_ms']/master_triton['wall_ms']:.4f}",

            f"triton_offload_reduction_pct="
            f"{100*(1-master_triton['offload_ms']/triton['offload_ms']):.3f}",

            f"logical_copyback_avoided_gib="
            f"{triton['logical_d2h_weight_bytes']/1024**3:.3f}",

            flush=True
        )


def main():

    expected_extension = (
        SOURCE
        / "python"
        / "torch_paras"
        / "_C.so"
    ).resolve()

    require(
        Path(_C.__file__).resolve()
        == expected_extension,
        "Incorrect framework extension"
    )

    p = int(os.environ["PARAS_IDX"])
    d = int(os.environ["CUDA_IDX"])

    runtime = None

    router_handles = []

    summaries = []
    details = []

    with torch.cuda.device(d), torch.no_grad():

        try:

            runtime = NativeRuntime(p, d)

            print(
                "RUNTIME_TARGET",
                runtime.describe(),
                flush=True
            )

            tokenizer, model = load_model(MODEL)

            # Reuse validated initialization:
            # keep non-layer modules on GPU and
            # decoder layers initially on CPU.

            old_handles = install_streaming(
                model,
                runtime
            )

            # Replace only the streaming hooks.
            # The actual model math remains unchanged.

            for handle in old_handles:

                handle.remove()

            validate_layer_independence(model)

            router_records, router_handles = (
                install_router_observers(
                    model,
                    runtime
                )
            )

            prompt = tokenizer(
                "Why are GPUs useful for AI?",
                return_tensors="pt"
            )["input_ids"]

            def execute(policy, forced=None):

                adapter = None

                profiler = StreamingProfiler(
                    model,
                    runtime,
                    policy
                )

                try:

                    profiler.install()

                    if policy.startswith("triton"):

                        adapter = Param2Adapter(
                            model,
                            runtime
                        )

                        adapter.install()

                    selected, results = run_model(
                        model,
                        runtime,
                        prompt,
                        STEPS,
                        router_records,
                        policy,
                        forced_tokens=forced,
                        adapter=adapter
                    )

                    profiler.verify_restored()

                    return (
                        selected,
                        results,
                        tuple(profiler.records)
                    )

                finally:

                    try:

                        if adapter is not None:

                            adapter.remove()

                    finally:

                        profiler.remove()

                    runtime.synchronize()

                    gc.collect()

            print(
                "========== WARMING ALL POLICIES ==========",
                flush=True
            )

            forced = None

            warm_reference = None

            for policy in POLICIES:

                print(
                    "STREAM_WARMUP_START",
                    policy,
                    flush=True
                )

                selected, results, records = (
                    execute(policy, forced)
                )

                require(
                    len(records) == STEPS * LAYERS,
                    "Incomplete warmup profile"
                )

                if forced is None:

                    forced = selected

                    warm_reference = results

                else:

                    require(
                        selected == forced,
                        "Warmup generated token mismatch"
                    )

                    compare_policy(
                        warm_reference,
                        results,
                        policy
                    )

                print(
                    "STREAM_WARMUP_PASS",
                    policy,
                    flush=True
                )

                del results, records

            del warm_reference

            print(
                "ALL_STREAMING_WARMUPS_PASS",
                flush=True
            )

            for repeat in range(REPEATS):

                order = (

                    POLICIES

                    if repeat % 2 == 0

                    else POLICIES[::-1]
                )

                runs = {}

                for policy in order:

                    print(
                        "STREAM_MEASURED_RUN_START",
                        f"repeat={repeat}",
                        f"policy={policy}",
                        flush=True
                    )

                    selected, results, records = (
                        execute(policy, forced)
                    )

                    require(
                        selected == forced,
                        "Measured generated token mismatch"
                    )

                    runs[policy] = results

                    phase_rows, layer_rows = (
                        summarize(
                            policy,
                            repeat,
                            records,
                            results
                        )
                    )

                    summaries.extend(phase_rows)

                    details.extend(layer_rows)

                reference = runs[
                    "baseline_roundtrip"
                ]

                for policy in POLICIES[1:]:

                    compare_policy(
                        reference,
                        runs[policy],
                        policy
                    )

                del reference, runs

                print(
                    "MATCHED_STREAMING_REPEAT_PASS",
                    repeat,
                    flush=True
                )

            require(
                len(summaries)
                == REPEATS * len(POLICIES) * STEPS,
                "Incorrect phase summary count"
            )

            require(
                len(details)
                == REPEATS
                * len(POLICIES)
                * STEPS
                * LAYERS,
                "Incorrect layer timing count"
            )

            write_csv(
                RESULT / "streaming_summary.csv",
                summaries
            )

            write_csv(
                RESULT / "streaming_layers.csv",
                details
            )

            report(summaries)

            print(
                "CPU_MASTER_STREAMING_ALL_PASS",
                flush=True
            )

        finally:

            for handle in router_handles:

                handle.remove()

            if runtime is not None:

                runtime.close()


if __name__ == "__main__":

    main()

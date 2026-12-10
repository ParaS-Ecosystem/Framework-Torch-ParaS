"""Real Param2 BF16 baseline versus Triton adaptation.

Uses the existing one-layer-at-a-time streaming
strategy for memory-constrained GPUs.
"""

import argparse
import gc
import json
import time

from pathlib import Path

import torch
import torch.nn.functional as F

import torch_paras

from torch_paras import _C

from torch_paras.compiler import NativeRuntime

# Supports both staged and permanently installed
# execution of this acceptance script.

try:

    from torch_paras.compiler.param2_ops import (
        Param2Operators,
        Param2Adapter
    )

except ModuleNotFoundError as exc:

    if exc.name != "torch_paras.compiler.param2_ops":

        raise

    from param2_ops import (
        Param2Operators,
        Param2Adapter
    )


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def compare(
    actual,
    expected,
    label,
    atol,
    rtol
):

    actual = actual.float().cpu()

    expected = expected.float().cpu()

    require(
        actual.shape == expected.shape,
        f"{label}: shape mismatch"
    )

    require(
        bool(torch.isfinite(actual).all()),
        f"{label}: nonfinite actual output"
    )

    require(
        bool(torch.isfinite(expected).all()),
        f"{label}: nonfinite reference output"
    )

    error = (
        actual - expected
    ).abs()

    print(
        "NUMERICAL_COMPARISON",
        label,
        f"max_abs={error.max().item():.8f}",
        f"mean_abs={error.mean().item():.8f}",
        flush=True
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        msg=label
    )


# ==================================================
# 1. INDEPENDENT OPERATOR ACCEPTANCE
# ==================================================

def test_operators(runtime):

    ops = Param2Operators(runtime)

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(2026)

    for shape, transpose in (
        ((1, 1, 2048), False),
        ((1, 8, 2048), False),
        ((1, 5, 32, 64), True),
        ((1, 5, 8, 64), True)
    ):

        x = torch.randn(
            shape,
            generator=generator
        ).bfloat16()

        width = shape[-1]

        w = (
            0.9 + 0.2 * torch.rand(
                (width,),
                generator=generator
            )
        ).bfloat16()

        if transpose:

            x = x.transpose(1, 2)

        # Match the original Param2 RMSNorm
        # rounding order exactly.

        xf = x.float()

        variance = xf.pow(2).mean(
            -1,
            keepdim=True
        )

        reference = w * (
            xf * torch.rsqrt(
                variance + 1e-6
            )
        ).bfloat16()

        if transpose:

            # Preserve the noncontiguous input
            # scenario on the target device.

            target_x = x.transpose(
                1, 2
            ).contiguous().to(
                runtime.device
            ).transpose(1, 2)

        else:

            target_x = x.to(
                runtime.device
            )

        actual = ops.rms(
            target_x,
            w.to(runtime.device),
            1e-6
        )

        compare(
            actual,
            reference,
            f"rms_{shape}_{transpose}",
            atol=8e-3,
            rtol=1e-2
        )

        require(
            actual.dtype == torch.bfloat16,
            "RMSNorm changed dtype"
        )

        print(
            "PARAM2_RMS_GPU_PASS",
            shape,
            flush=True
        )

    for rows, width in (
        (1, 2048),
        (4, 2048),
        (1, 4096),
        (4, 9216)
    ):

        g = torch.randn(
            (rows, width),
            generator=generator
        ).bfloat16()

        u = torch.randn(
            (rows, width),
            generator=generator
        ).bfloat16()

        reference = F.silu(g) * u

        actual = ops.swiglu(
            g.to(runtime.device),
            u.to(runtime.device)
        )

        compare(
            actual,
            reference,
            f"swiglu_{rows}_{width}",
            atol=8e-3,
            rtol=1e-2
        )

        require(
            actual.dtype == torch.bfloat16,
            "SwiGLU changed dtype"
        )

        print(
            "PARAM2_SWIGLU_GPU_PASS",
            rows,
            width,
            flush=True
        )

    require(
        ops.stats["rms_calls"] == 4,
        "Incorrect RMSNorm launch count"
    )

    require(
        ops.stats["swiglu_calls"] == 4,
        "Incorrect SwiGLU launch count"
    )

    print(
        "PARAM2_OPERATOR_ACCEPTANCE_ALL_PASS",
        flush=True
    )


# ==================================================
# 2. REAL MODEL LOADING
# ==================================================

def load_model(model_path):

    import transformers

    import transformers.utils.import_utils as hf_utils

    if not hasattr(
        hf_utils,
        "is_torch_fx_available"
    ):

        hf_utils.is_torch_fx_available = (
            lambda: True
        )

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer
    )

    print(
        "TRANSFORMERS_VERSION",
        transformers.__version__
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True
    )

    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager"
    )

    model.eval()

    model.requires_grad_(False)

    require(
        len(model.model.layers) == 21,
        "Unexpected model layer count"
    )

    print(
        "REAL_PARAM2_WEIGHTS_LOADED",
        f"seconds={time.perf_counter()-start:.3f}",
        flush=True
    )

    return tokenizer, model


# ==================================================
# 3. REUSE LAYER STREAMING
# ==================================================

def install_streaming(model, runtime):

    device = runtime.device

    core = model.model

    layers = core.layers

    core.layers = torch.nn.ModuleList()

    try:

        model.to(device)

        torch_paras.synchronize(device)

    finally:

        core.layers = layers

    handles = []

    for index, layer in enumerate(layers):

        layer.to("cpu")

        def before(module, inputs, idx=index):

            print(
                "PARAM2_STREAM_LAYER",
                idx,
                flush=True
            )

            module.to(device)

        def after(
            module,
            inputs,
            output,
            idx=index
        ):

            # Do not release or migrate weights
            # until both execution paths complete.

            runtime.synchronize()

            torch_paras.synchronize(device)

            module.to("cpu")

            return output

        handles.append(
            layer.register_forward_pre_hook(
                before
            )
        )

        handles.append(
            layer.register_forward_hook(
                after
            )
        )

    gc.collect()

    print(
        "PARAM2_LAYER_STREAMING_READY",
        len(layers),
        flush=True
    )

    return handles


# ==================================================
# 4. CAPTURE ROUTER DECISIONS
# ==================================================

def install_router_observers(model, runtime):

    records = []

    handles = []

    def make_hook(name):

        def hook(module, inputs, output):

            indices, weights, logits = output

            runtime.synchronize()

            torch_paras.synchronize(
                runtime.device
            )

            indices = indices.cpu().clone()

            weights = weights.float().cpu().clone()

            logits = logits.float().cpu().clone()

            # Compare expert identity independently
            # of any ordering among selected experts.

            sorted_ids, order = indices.sort(
                dim=-1
            )

            sorted_weights = weights.gather(
                -1,
                order
            )

            records.append((
                name,
                sorted_ids,
                sorted_weights,
                logits
            ))

        return hook

    for name, module in model.named_modules():

        if type(module).__name__ == "Param2MoEGate":

            handles.append(
                module.register_forward_hook(
                    make_hook(name)
                )
            )

    require(
        len(handles) == 20,
        "Unexpected router count"
    )

    print("PARAM2_ROUTER_OBSERVERS_READY", len(handles))

    return records, handles


# ==================================================
# 5. KV-CACHE SNAPSHOTS
# ==================================================

def snapshot_cache(cache, expected_length):

    require(
        cache is not None,
        "Missing Param2 KV cache"
    )

    require(
        int(cache.get_seq_length())
        == expected_length,
        "Incorrect KV cache sequence length"
    )

    if hasattr(cache, "layers"):

        pairs = [
            (layer.keys, layer.values)
            for layer in cache.layers
        ]

    elif hasattr(cache, "key_cache"):

        pairs = list(zip(
            cache.key_cache,
            cache.value_cache
        ))

    else:

        raise RuntimeError(
            "Unsupported DynamicCache representation"
        )

    require(
        len(pairs) == 21,
        "Incorrect KV cache layer count"
    )

    result = []

    for k, v in pairs:

        require(
            isinstance(k, torch.Tensor)
            and isinstance(v, torch.Tensor),
            "Missing cache tensor"
        )

        require(
            k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16,
            "Unexpected cache dtype"
        )

        expected_shape = (
            1,
            8,
            expected_length,
            64
        )

        require(
            tuple(k.shape) == expected_shape
            and tuple(v.shape) == expected_shape,
            "Unexpected KV cache layout"
        )

        result.append((
            k.cpu().clone(),
            v.cpu().clone()
        ))

    return tuple(result)


# ==================================================
# 6. MATCHED PREFILL AND DECODE
# ==================================================

def run_model(
    model,
    runtime,
    prompt_ids,
    steps,
    router_records,
    policy,
    forced_tokens=None,
    adapter=None
):

    device = runtime.device

    past = None

    selected = []

    results = []

    prompt_length = prompt_ids.shape[-1]

    for step in range(steps):

        if step == 0:

            ids = prompt_ids

            length = prompt_length

        else:

            # Both paths process the same token.
            # The optimized path uses baseline tokens.

            token = (
                selected[-1]
                if forced_tokens is None
                else forced_tokens[step - 1]
            )

            ids = torch.tensor(
                [[token]],
                dtype=torch.long
            )

            length = prompt_length + step

        ids = ids.to(device)

        mask = torch.ones(
            (1, length),
            dtype=torch.long
        ).to(device)

        router_records.clear()

        stats_before = (
            adapter.ops.stats.copy()
            if adapter is not None
            else None
        )

        runtime.synchronize()

        torch_paras.synchronize(device)

        start = time.perf_counter()

        out = model(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=past,
            use_cache=True,
            return_dict=True
        )

        runtime.synchronize()

        torch_paras.synchronize(device)

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        past = out.past_key_values

        logits = out.logits.float().cpu().clone()

        require(
            bool(torch.isfinite(logits).all()),
            "Nonfinite model logits"
        )

        token_id = int(
            logits[:, -1, :].argmax(
                dim=-1
            ).item()
        )

        selected.append(token_id)

        cache = snapshot_cache(
            past,
            length
        )

        require(
            len(router_records) == 20,
            "Missing router observations"
        )

        results.append({
            "logits": logits,
            "cache": cache,
            "routing": tuple(router_records),
            "token": token_id,
            "ms": elapsed,
            "length": length,
        })

        if adapter is not None:

            delta = (
                adapter.ops.stats - stats_before
            )

            require(
                delta["rms_calls"] == 85,
                "Not all expected RMSNorm calls used Triton"
            )

            require(
                delta["swiglu_calls"] > 0,
                "No fused SwiGLU invocation detected"
            )

            print(
                "PARAM2_TRITON_STEP_STATS",
                step,
                json.dumps(dict(delta)),
                flush=True
            )

        print(
            "PARAM2_MODEL_STEP_PASS",
            f"policy={policy}",
            f"step={step}",
            f"context={length}",
            f"token={token_id}",
            f"wall_ms={elapsed:.3f}",
            flush=True
        )

        del out

    del past

    gc.collect()

    return selected, results


# ==================================================
# 7. FULL BASELINE COMPARISON
# ==================================================

def compare_runs(baseline, optimized):

    require(
        len(baseline) == len(optimized),
        "Incorrect sequence count"
    )

    for step, (base, opt) in enumerate(
        zip(baseline, optimized)
    ):

        # Initial BF16 acceptance thresholds.
        # Report actual errors rather than
        # silently accepting arbitrary drift.

        compare(
            opt["logits"],
            base["logits"],
            f"logits_step_{step}",
            atol=0.25,
            rtol=0.03
        )

        require(
            base["token"] == opt["token"],
            f"Greedy token mismatch at step {step}"
        )

        cosine = F.cosine_similarity(
            opt["logits"].reshape(1, -1),
            base["logits"].reshape(1, -1)
        ).item()

        require(
            cosine >= 0.999,
            f"Logit cosine similarity too low: {cosine}"
        )

        print(
            "PARAM2_LOGITS_PASS",
            step,
            f"cosine={cosine:.8f}",
            flush=True
        )

        # Validate K/V tensors for every layer.

        for index, (bc, oc) in enumerate(
            zip(base["cache"], opt["cache"])
        ):

            for kind, expected, actual in (
                ("key", bc[0], oc[0]),
                ("value", bc[1], oc[1])
            ):

                compare(
                    actual,
                    expected,
                    f"cache_{step}_{index}_{kind}",
                    atol=0.03125,
                    rtol=0.03
                )

        print(
            "PARAM2_KV_CACHE_ALL_LAYERS_PASS",
            step,
            flush=True
        )

        # Preserve exact selected expert sets.

        for br, oroute in zip(
            base["routing"],
            opt["routing"]
        ):

            bn, bi, bw, bl = br

            on, oi, ow, ol = oroute

            require(
                bn == on,
                "Router execution order mismatch"
            )

            require(
                torch.equal(bi, oi),
                f"Expert selection mismatch: {bn}"
            )

            compare(
                ow,
                bw,
                f"router_weights_{step}_{bn}",
                atol=0.02,
                rtol=0.03
            )

            compare(
                ol,
                bl,
                f"router_logits_{step}_{bn}",
                atol=0.25,
                rtol=0.03
            )

        print(
            "PARAM2_EXPERT_ROUTING_PASS",
            step,
            flush=True
        )


# ==================================================
# 8. MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    parser.add_argument(
        "--source",
        required=True
    )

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
        "--steps",
        type=int,
        default=2
    )

    parser.add_argument(
        "--operators-only",
        action="store_true"
    )

    args = parser.parse_args()

    require(
        args.steps >= 2,
        "Require prefill and at least one decode"
    )

    expected_extension = (
        Path(args.source)
        / "python"
        / "torch_paras"
        / "_C.so"
    ).resolve()

    require(
        Path(_C.__file__).resolve()
        == expected_extension,
        "Incorrect Torch-ParaS extension loaded"
    )

    print("ISOLATED_EXTENSION_PASS", _C.__file__)

    runtime = None

    streaming_handles = []

    router_handles = []

    adapter = None

    model = None

    with torch.cuda.device(
        args.native_index
    ), torch.no_grad():

        try:

            runtime = NativeRuntime(
                args.paras_index,
                args.native_index
            )

            print(
                "RUNTIME_TARGET",
                runtime.describe(),
                flush=True
            )

            test_operators(runtime)

            if args.operators_only:

                return

            tokenizer, model = load_model(
                args.model
            )

            streaming_handles = install_streaming(
                model,
                runtime
            )

            records, router_handles = (
                install_router_observers(
                    model,
                    runtime
                )
            )

            prompt = "Why are GPUs useful for AI?"

            prompt_ids = tokenizer(
                prompt,
                return_tensors="pt"
            )["input_ids"]

            print(
                "PARAM2_PROMPT",
                prompt,
                flush=True
            )

            print(
                "PARAM2_PROMPT_TOKENS",
                prompt_ids.tolist(),
                flush=True
            )

            # Both runs reuse the same immutable
            # BF16 weights with separate caches.

            print(
                "========== BASELINE PARAM2 ==========",
                flush=True
            )

            base_tokens, baseline = run_model(
                model,
                runtime,
                prompt_ids,
                args.steps,
                records,
                "baseline"
            )

            adapter = Param2Adapter(
                model,
                runtime
            )

            inventory = adapter.install()

            print(
                "PARAM2_ADAPTER_INVENTORY",
                inventory,
                flush=True
            )

            print(
                "========== TRITON PARAM2 ==========",
                flush=True
            )

            opt_tokens, optimized = run_model(
                model,
                runtime,
                prompt_ids,
                args.steps,
                records,
                "triton",
                forced_tokens=base_tokens,
                adapter=adapter
            )

            compare_runs(
                baseline,
                optimized
            )

            require(
                base_tokens == opt_tokens,
                "Generated token sequence mismatch"
            )

            print(
                "PARAM2_GENERATED_TOKENS",
                base_tokens,
                flush=True
            )

            print(
                "PARAM2_GENERATED_TEXT",
                repr(tokenizer.decode(
                    opt_tokens,
                    skip_special_tokens=True
                )),
                flush=True
            )

            print(
                "PARAM2_TOTAL_TRITON_STATS",
                json.dumps(adapter.ops.describe()),
                flush=True
            )

            for step, (b, o) in enumerate(
                zip(baseline, optimized)
            ):

                print(
                    "PARAM2_STREAMING_TIMING",
                    f"step={step}",
                    f"baseline_ms={b['ms']:.3f}",
                    f"triton_ms={o['ms']:.3f}",
                    flush=True
                )

            print(
                "PARAM2_REAL_MODEL_ACCEPTANCE_ALL_PASS",
                flush=True
            )

        finally:

            if adapter is not None:

                adapter.remove()

            for handle in router_handles:

                handle.remove()

            for handle in streaming_handles:

                handle.remove()

            if runtime is not None:

                runtime.close()


if __name__ == "__main__":

    main()

"""Param2-specific BF16 inference operators.

Uses explicit BF16 storage conversion and FP32
arithmetic. No FP16 conversion or native BF16
Tensor Core support is assumed.
"""

from collections import Counter
from types import MethodType

import torch
import triton
import triton.language as tl


# ==================================================
# 1. PORTABLE BF16 STORAGE CONVERSION
# ==================================================

@triton.jit
def bf16_bits_to_fp32(bits):

    expanded = bits.to(tl.uint32) << 16

    return expanded.to(
        tl.float32,
        bitcast=True
    )


@triton.jit
def fp32_to_bf16_bits(value):

    bits = value.to(
        tl.uint32,
        bitcast=True
    )

    # Round to nearest, ties to even.

    lsb = (bits >> 16) & 1

    rounded = (
        bits + 0x7fff + lsb
    ) >> 16

    # Preserve NaN rather than rounding
    # a small NaN payload into infinity.

    is_nan = (
        (bits & 0x7fffffff)
        > 0x7f800000
    )

    rounded = tl.where(
        is_nan,
        (bits >> 16) | 0x40,
        rounded
    )

    return rounded.to(tl.uint16)


@triton.jit
def bf16_round(value):

    return bf16_bits_to_fp32(
        fp32_to_bf16_bits(value)
    )


# ==================================================
# 2. PARAM2 RMSNORM
# ==================================================

@triton.jit
def param2_rms_kernel(
    X,
    W,
    Y,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr
):

    row = tl.program_id(0)

    col = tl.arange(0, BLOCK)

    valid = col < WIDTH

    # Access BF16 storage as unsigned 16-bit
    # integers to avoid hardware BF16 arithmetic.

    xp = X.to(
        tl.pointer_type(tl.uint16)
    )

    wp = W.to(
        tl.pointer_type(tl.uint16)
    )

    yp = Y.to(
        tl.pointer_type(tl.uint16)
    )

    xb = tl.load(
        xp + row * WIDTH + col,
        mask=valid,
        other=0
    )

    wb = tl.load(
        wp + col,
        mask=valid,
        other=0
    )

    x = bf16_bits_to_fp32(xb)

    w = bf16_bits_to_fp32(wb)

    variance = tl.sum(
        x * x,
        axis=0
    ) / WIDTH

    normalized = x * tl.rsqrt(
        variance + EPS
    )

    # Param2's original implementation rounds
    # normalized activations BEFORE multiplying
    # by its BF16 normalization weight.

    normalized = bf16_round(
        normalized
    )

    result = w * normalized

    tl.store(
        yp + row * WIDTH + col,
        fp32_to_bf16_bits(result),
        mask=valid
    )


# ==================================================
# 3. PARAM2 SWIGLU
# ==================================================

@triton.jit
def param2_swiglu_kernel(
    G,
    U,
    Y,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):

    i = (
        tl.program_id(0) * BLOCK
        + tl.arange(0, BLOCK)
    )

    valid = i < N

    gp = G.to(
        tl.pointer_type(tl.uint16)
    )

    up = U.to(
        tl.pointer_type(tl.uint16)
    )

    yp = Y.to(
        tl.pointer_type(tl.uint16)
    )

    gb = tl.load(
        gp + i,
        mask=valid,
        other=0
    )

    ub = tl.load(
        up + i,
        mask=valid,
        other=0
    )

    g = bf16_bits_to_fp32(gb)

    u = bf16_bits_to_fp32(ub)

    silu = g / (
        1.0 + tl.exp(-g)
    )

    # Original expression:
    #
    # self.act_fn(gate_proj(x)) * up_proj(x)
    #
    # Preserve the intermediate BF16 rounding
    # between SiLU and multiplication.

    silu = bf16_round(silu)

    result = silu * u

    tl.store(
        yp + i,
        fp32_to_bf16_bits(result),
        mask=valid
    )


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


# ==================================================
# 4. SHARED NATIVE RUNTIME WRAPPERS
# ==================================================

class Param2Operators:

    def __init__(self, runtime):

        runtime.check_active()

        self.runtime = runtime

        self.stats = Counter()

    def check_tensor(self, tensor):

        require(
            tensor.device == self.runtime.device,
            "Param2 tensor device mismatch"
        )

        require(
            tensor.dtype == torch.bfloat16,
            "Param2 Triton path requires BF16"
        )

        require(
            not torch.is_grad_enabled(),
            "Param2 Triton path requires no_grad"
        )

        require(
            not torch.is_inference_mode_enabled(),
            "Use no_grad rather than inference_mode"
        )

    def rms(self, x, weight, eps):

        self.check_tensor(x)

        require(
            float(eps) == 1e-6,
            "Unsupported Param2 RMSNorm epsilon"
        )

        width = x.shape[-1]

        require(
            width in (64, 2048),
            "Unsupported Param2 RMSNorm width"
        )

        require(
            tuple(weight.shape) == (width,),
            "Incorrect RMSNorm weight shape"
        )

        # Query/key normalization inputs may be
        # noncontiguous following a transpose.

        if not x.is_contiguous():

            self.stats["rms_contiguous_copies"] += 1

            x = x.contiguous()

        weight = weight.detach().contiguous()

        self.check_tensor(weight)

        require(
            x.numel() > 0,
            "Empty RMSNorm input"
        )

        output = torch.empty_like(x)

        rows = x.numel() // width

        def launch():

            param2_rms_kernel[(rows,)](
                x,
                weight,
                output,
                WIDTH=width,
                EPS=float(eps),
                BLOCK=triton.next_power_of_2(width),
                num_warps=4,
                enable_fp_fusion=False
            )

            torch.autograd.graph.increment_version(
                output
            )

            return output

        result = self.runtime.execute(
            launch,
            (x, weight, output)
        )

        self.stats["rms_calls"] += 1

        self.stats[f"rms_width_{width}"] += 1

        self.stats["rms_rows"] += rows

        return result

    def swiglu(self, gate, up):

        self.check_tensor(gate)
        self.check_tensor(up)

        require(
            gate.shape == up.shape,
            "SwiGLU input shape mismatch"
        )

        gate = gate.contiguous()

        up = up.contiguous()

        output = torch.empty_like(gate)

        n = gate.numel()

        if n == 0:

            self.stats["empty_expert_inputs"] += 1

            return output

        def launch():

            param2_swiglu_kernel[
                (triton.cdiv(n, 256),)
            ](
                gate,
                up,
                output,
                N=n,
                BLOCK=256,
                num_warps=4,
                enable_fp_fusion=False
            )

            torch.autograd.graph.increment_version(
                output
            )

            return output

        result = self.runtime.execute(
            launch,
            (gate, up, output)
        )

        self.stats["swiglu_calls"] += 1

        self.stats["swiglu_elements"] += n

        return result

    def describe(self):

        return dict(self.stats)


# ==================================================
# 5. MODEL-SPECIFIC FORWARD ADAPTER
# ==================================================

class Param2Adapter:

    def __init__(self, model, runtime):

        self.model = model

        self.ops = Param2Operators(runtime)

        self.originals = []

        self.inventory = Counter()

    def install(self):

        require(
            not self.originals,
            "Param2 adapter already installed"
        )

        require(
            not self.model.training,
            "Param2 model must be in evaluation mode"
        )

        require(
            self.model.config.model_type == "param2moe",
            "Unexpected model architecture"
        )

        expected = {
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "num_hidden_layers": 21,
            "num_experts": 64,
            "num_experts_per_tok": 6,
        }

        for key, value in expected.items():

            require(
                getattr(self.model.config, key)
                == value,
                f"Unsupported Param2 configuration: {key}"
            )

        ops = self.ops

        def rms_forward(module, hidden_states):

            return ops.rms(
                hidden_states,
                module.weight,
                module.variance_epsilon
            )

        def mlp_forward(module, x):

            gate = module.gate_proj(x)

            up = module.up_proj(x)

            activated = ops.swiglu(
                gate, up
            )

            return module.down_proj(
                activated
            )

        candidates = []

        for name, module in self.model.named_modules():

            kind = type(module).__name__

            if kind == "Param2MoERMSNorm":

                require(
                    float(module.variance_epsilon)
                    == 1e-6,
                    f"Unexpected epsilon in {name}"
                )

                require(
                    module.weight.dtype
                    == torch.bfloat16,
                    f"Unexpected norm dtype in {name}"
                )

                candidates.append((
                    module,
                    rms_forward
                ))

                self.inventory["rms_modules"] += 1

            elif kind == "Param2MoEMLP":

                require(
                    module.config.hidden_act == "silu",
                    f"Unexpected activation in {name}"
                )

                for projection in (
                    module.gate_proj,
                    module.up_proj,
                    module.down_proj
                ):

                    require(
                        projection.bias is None,
                        f"Unexpected MLP bias in {name}"
                    )

                    require(
                        projection.weight.dtype
                        == torch.bfloat16,
                        f"Unexpected MLP dtype in {name}"
                    )

                candidates.append((
                    module,
                    mlp_forward
                ))

                self.inventory["mlp_modules"] += 1

        require(
            self.inventory["rms_modules"] == 85,
            "Unexpected RMSNorm module count"
        )

        # One dense MLP plus 20 MoE layers,
        # each with 64 routed MLPs and one
        # combined shared-expert MLP.

        require(
            self.inventory["mlp_modules"] == 1301,
            "Unexpected Param2 MLP module count"
        )

        try:

            for module, function in candidates:

                had_instance_forward = (
                    "forward" in module.__dict__
                )

                old_forward = module.__dict__.get(
                    "forward"
                )

                self.originals.append((
                    module,
                    had_instance_forward,
                    old_forward
                ))

                module.forward = MethodType(
                    function,
                    module
                )

        except BaseException:

            self.remove()

            raise

        return dict(self.inventory)

    def remove(self):

        for (
            module,
            had_instance_forward,
            old_forward
        ) in reversed(self.originals):

            if had_instance_forward:

                module.forward = old_forward

            else:

                del module.forward

        self.originals.clear()

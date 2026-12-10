"""Extracted trusted decoder implementation."""

import math
import operator
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .normalization import add_rms_keep_kernel
from .memory import copy_static_kernel
from .attention import dynamic_gqa_kernel
from .normalization import rms_kernel
from .attention import rope_cache_fused_kernel
from .activation import swiglu_kernel

DH = 4096
DI = 11008
EPS = 1e-06

def decoder_rms(x, w, out, rstd):

    rms_kernel[(1,)](
        x, w, out, rstd,
        DH,
        EPS,
        BLOCK=4096,
        num_warps=8
    )

def decoder_swiglu(gate, up, out):

    swiglu_kernel[
        (triton.cdiv(DI, 1024),)
    ](
        gate,
        up,
        out,
        DI,
        BLOCK=1024,
        num_warps=4
    )

@triton.jit
def decoder_add_kernel(
    A, B, OUT,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):

    i = (
        tl.program_id(0) * BLOCK
        + tl.arange(0, BLOCK)
    )

    mask = i < N

    a = tl.load(
        A + i, mask=mask, other=0
    ).to(tl.float32)

    b = tl.load(
        B + i, mask=mask, other=0
    ).to(tl.float32)

    tl.store(
        OUT + i,
        a + b,
        mask=mask
    )

def triton_add(a, b, out):

    n = a.numel()

    decoder_add_kernel[
        (triton.cdiv(n, 256),)
    ](
        a, b, out,
        N=n,
        BLOCK=256,
        num_warps=4
    )

def add_rms_keep(x, residual, w, h, y, rstd):

    rows, hidden = map(int, x.shape)

    block = triton.next_power_of_2(hidden)

    add_rms_keep_kernel[(rows,)](
        x, residual, w,
        h, y, rstd,
        hidden,
        EPS,
        BLOCK=block,
        num_warps=4 if block < 4096 else 8,
        enable_fp_fusion=False
    )

def copy_static(src, dst):

    assert src.device == dst.device

    assert src.dtype == dst.dtype

    assert src.shape == dst.shape

    assert src.is_contiguous()
    assert dst.is_contiguous()

    n = src.numel()

    copy_static_kernel[
        (triton.cdiv(n, 1024),)
    ](
        src, dst,
        N=n,
        BLOCK=1024,
        num_warps=4
    )

def dynamic_attention(
    q, k, v,
    cos, sin,
    kc, vc,
    pos_buffer,
    qr, kr, out
):

    rope_cache_fused_kernel[(40,)](
        q, k, v,
        cos, sin,
        qr, kr,
        kc, vc,
        pos_buffer,
        num_warps=4,
        enable_fp_fusion=False
    )

    dynamic_gqa_kernel[(32,)](
        qr,
        kc,
        vc,
        out,
        pos_buffer,
        TILE=32,
        num_warps=4,
        enable_fp_fusion=False
    )

def dynamic_decoder(
    x, cos, sin,
    kc, vc,
    pos_buffer,
    w, s,
    packed_w, packed_s,
    gemm
):

    decoder_rms(
        x, w["wn1"],
        s["n1"], s["r1"]
    )

    gemm(
        s["n1"],
        packed_w["qkv"],
        packed_s["qkv"]
    )

    dynamic_attention(
        s["q3"],
        s["k3"],
        s["v3"],
        cos, sin,
        kc, vc,
        pos_buffer,
        s["qr"],
        s["kr"],
        s["attn"]
    )

    gemm(
        s["attn2"],
        w["wo"],
        s["o"]
    )

    add_rms_keep(
        x,
        s["o"],
        w["wn2"],
        s["h"],
        s["n2"],
        s["r2"]
    )

    gemm(
        s["n2"],
        packed_w["gu"],
        packed_s["gu"]
    )

    decoder_swiglu(
        s["g"],
        s["u"],
        s["a"]
    )

    gemm(
        s["a"],
        w["wd"],
        s["d"]
    )

    triton_add(
        s["h"],
        s["d"],
        s["y"]
    )

    return s["y"]

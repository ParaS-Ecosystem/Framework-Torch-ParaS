"""Extracted validated Triton kernels."""

import math
import triton
import triton.language as tl


@triton.jit
def rms_kernel(
    X, W, Y, R,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr
):

    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK)
    mask = cols < H

    x = tl.load(
        X + row * H + cols,
        mask=mask,
        other=0
    ).to(tl.float32)

    w = tl.load(
        W + cols,
        mask=mask,
        other=0
    ).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / H

    rstd = tl.rsqrt(variance + EPS)

    y = x * rstd * w

    tl.store(
        Y + row * H + cols,
        y,
        mask=mask
    )

    tl.store(R + row, rstd)

@triton.jit
def add_rms_keep_kernel(
    X, RES, W,
    H_OUT, Y, RSTD,
    HIDDEN: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK: tl.constexpr
):

    row = tl.program_id(0)

    col = tl.arange(0, BLOCK)

    mask = col < HIDDEN

    offsets = row * HIDDEN + col

    x = tl.load(
        X + offsets,
        mask=mask,
        other=0
    ).to(tl.float32)

    r = tl.load(
        RES + offsets,
        mask=mask,
        other=0
    ).to(tl.float32)

    # Preserve original FP16 rounding.

    h16 = (x + r).to(tl.float16)

    h = h16.to(tl.float32)

    # Preserve the residual for the final addition.

    tl.store(
        H_OUT + offsets,
        h16,
        mask=mask
    )

    w = tl.load(
        W + col,
        mask=mask,
        other=0
    ).to(tl.float32)

    variance = tl.sum(
        h * h, axis=0
    ) / HIDDEN

    rs = tl.rsqrt(
        variance + EPSILON
    )

    y = h * rs * w

    tl.store(
        Y + offsets,
        y,
        mask=mask
    )

    tl.store(
        RSTD + row,
        rs
    )

"""Extracted validated Triton kernels."""

import math
import triton
import triton.language as tl


@triton.jit
def stage_copy_kernel(
    SRC,
    DST,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):

    i = (
        tl.program_id(0) * BLOCK
        + tl.arange(0, BLOCK)
    )

    value = tl.load(
        SRC + i,
        mask=i < N,
        other=0
    )

    tl.store(
        DST + i,
        value,
        mask=i < N
    )

@triton.jit
def fused_stage_kernel(
    X,
    COS,
    SIN,
    POS,
    DST_X,
    DST_COS,
    DST_SIN,
    DST_POS,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr
):

    pid = tl.program_id(0)

    i = (
        pid * BLOCK
        + tl.arange(0, BLOCK)
    )

    x = tl.load(
        X + i,
        mask=i < HIDDEN,
        other=0
    )

    tl.store(
        DST_X + i,
        x,
        mask=i < HIDDEN
    )

    # Only the first program copies RoPE values
    # and the device-resident token position.

    if pid == 0:

        j = tl.arange(0, 64)

        c = tl.load(COS + j)
        s = tl.load(SIN + j)

        tl.store(DST_COS + j, c)
        tl.store(DST_SIN + j, s)

        position = tl.load(POS)

        tl.store(
            DST_POS,
            position
        )

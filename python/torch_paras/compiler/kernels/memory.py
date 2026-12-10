"""Extracted validated Triton kernels."""

import math
import triton
import triton.language as tl


@triton.jit
def copy_static_kernel(
    SRC, DST,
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
def set_position_kernel(POS, VALUE):

    tl.store(POS, VALUE)

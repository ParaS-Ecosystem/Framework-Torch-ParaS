"""Extracted validated Triton kernels."""

import math
import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(
    GATE, UP, OUT,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):

    offsets = (
        tl.program_id(0) * BLOCK
        + tl.arange(0, BLOCK)
    )

    mask = offsets < N

    g = tl.load(
        GATE + offsets,
        mask=mask,
        other=0.0
    ).to(tl.float32)

    u = tl.load(
        UP + offsets,
        mask=mask,
        other=0.0
    ).to(tl.float32)

    activated = g / (1.0 + tl.exp(-g))

    result = activated * u

    tl.store(
        OUT + offsets,
        result,
        mask=mask
    )

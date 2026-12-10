"""Extracted validated Triton kernels."""

import math
import triton
import triton.language as tl


@triton.jit
def rope_cache_fused_kernel(
    Q, K, V,
    COS, SIN,
    QR, KR,
    KC, VC,
    POS
):

    head = tl.program_id(0)

    col = tl.arange(0, 64)

    position = tl.load(POS)

    c = tl.load(COS + col)
    s = tl.load(SIN + col)

    # First 32 programs rotate query heads.

    if head < 32:

        base = head * 128 + col

        a = tl.load(
            Q + base
        ).to(tl.float32)

        b = tl.load(
            Q + base + 64
        ).to(tl.float32)

        qlo = (a * c - b * s).to(tl.float16)
        qhi = (b * c + a * s).to(tl.float16)

        tl.store(QR + base, qlo)

        tl.store(QR + base + 64, qhi)

    else:

        # Remaining eight programs rotate key heads
        # and append the corresponding K/V entries.

        kv_head = head - 32

        base = kv_head * 128 + col

        a = tl.load(
            K + base
        ).to(tl.float32)

        b = tl.load(
            K + base + 64
        ).to(tl.float32)

        # Preserve FP16 RoPE output semantics
        # before writing the cache.

        lo = (
            a * c - b * s
        ).to(tl.float16)

        hi = (
            b * c + a * s
        ).to(tl.float16)

        tl.store(KR + base, lo)

        tl.store(KR + base + 64, hi)

        dst = position * 1024 + base

        tl.store(KC + dst, lo)

        tl.store(KC + dst + 64, hi)

        vlo = tl.load(V + base)

        vhi = tl.load(V + base + 64)

        tl.store(VC + dst, vlo)

        tl.store(VC + dst + 64, vhi)

@triton.jit
def dynamic_gqa_kernel(
    Q, K, V, OUT,
    POS,
    TILE: tl.constexpr
):

    q_head = tl.program_id(0)

    kv_head = q_head // 4

    context = tl.load(POS) + 1

    d = tl.arange(0, 128)

    q = tl.load(
        Q + q_head * 128 + d
    ).to(tl.float32)

    running_max = -float("inf")

    running_sum = 0.0

    accumulator = tl.full(
        (128,), 0, tl.float32
    )

    # Context length is loaded from GPU memory.
    # It is no longer a compile-time constant.

    for tile_id in range(
        tl.cdiv(context, TILE)
    ):

        pos = (
            tile_id * TILE
            + tl.arange(0, TILE)
        )

        valid = pos < context

        offsets = (
            (pos[:, None] * 8 + kv_head)
            * 128 + d[None, :]
        )

        keys = tl.load(
            K + offsets,
            mask=valid[:, None],
            other=0
        ).to(tl.float32)

        scores = tl.sum(
            keys * q[None, :],
            axis=1
        ) * 0.08838834764831845

        scores = tl.where(
            valid,
            scores,
            -float("inf")
        )

        new_max = tl.maximum(
            running_max,
            tl.max(scores, axis=0)
        )

        correction = tl.exp(
            running_max - new_max
        )

        weights = tl.exp(
            scores - new_max
        )

        values = tl.load(
            V + offsets,
            mask=valid[:, None],
            other=0
        ).to(tl.float32)

        accumulator = (
            accumulator * correction
            + tl.sum(
                weights[:, None] * values,
                axis=0
            )
        )

        running_sum = (
            running_sum * correction
            + tl.sum(weights, axis=0)
        )

        running_max = new_max

    result = accumulator / running_sum

    tl.store(
        OUT + q_head * 128 + d,
        result
    )

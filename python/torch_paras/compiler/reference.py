"""Extracted trusted decoder implementation."""

import math
import operator
import torch
import torch.nn.functional as F

ATTENTION_SCALE = 0.08838834764831845
CAPACITY = 2048
DH = 4096
EPS = 1e-06

def decomposed_rms(x, w):

    xf = x.to(torch.float32)

    wf = w.to(torch.float32)

    square = torch.mul(xf, xf)

    variance = torch.mean(
        square,
        dim=-1,
        keepdim=True
    )

    shifted = torch.add(
        variance,
        EPS
    )

    rstd = torch.rsqrt(shifted)

    normalized = torch.mul(
        xf, rstd
    )

    weighted = torch.mul(
        normalized, wf
    )

    return weighted.to(torch.float16)

def decomposed_swiglu(g, u):

    gf = g.to(torch.float32)

    uf = u.to(torch.float32)

    activated = F.silu(gf)

    result = torch.mul(
        activated, uf
    )

    return result.to(torch.float16)

def ordinary_rope(x, cos, sin, heads):

    x = x.reshape(1, heads, 128)

    lo = x[..., :64].to(torch.float32)

    hi = x[..., 64:].to(torch.float32)

    c = cos.unsqueeze(1)

    s = sin.unsqueeze(1)

    rlo = torch.sub(
        torch.mul(lo, c),
        torch.mul(hi, s)
    )

    rhi = torch.add(
        torch.mul(hi, c),
        torch.mul(lo, s)
    )

    return torch.cat(
        (rlo, rhi),
        dim=-1
    ).to(torch.float16)

def ordinary_attention(
    q, k, v,
    cos, sin,
    kc, vc, pos
):

    qr = ordinary_rope(
        q, cos, sin, 32
    )

    kr = ordinary_rope(
        k, cos, sin, 8
    )

    values = v.reshape(
        1, 8, 128
    )

    index = pos.to(torch.int64)

    # Ordinary in-place PyTorch cache writes.
    # No custom attention operator.

    updated_k = kc.index_copy_(
        0, index, kr
    )

    updated_v = vc.index_copy_(
        0, index, values
    )

    # Construct the valid-position mask without
    # extracting a GPU scalar through .item().
    #
    # This gives a fixed-shape mathematical graph,
    # while its valid context changes at runtime.

    ones = torch.ones_like(
        updated_k[:, 0, 0],
        dtype=torch.int32
    )

    positions = torch.cumsum(
        ones, dim=0
    )

    limit = torch.add(pos, 1)

    valid = torch.le(
        positions,
        limit
    ).reshape(CAPACITY, 1, 1)

    qf = qr.reshape(
        8, 4, 128
    ).to(torch.float32)

    kf = updated_k.to(
        torch.float32
    ).unsqueeze(2)

    vf = updated_v.to(
        torch.float32
    ).unsqueeze(2)

    # Avoid contribution from unused cache values.

    vf = torch.where(
        valid.unsqueeze(-1),
        vf,
        0.0
    )

    products = torch.mul(
        kf,
        qf.unsqueeze(0)
    )

    scores = torch.mul(
        torch.sum(products, dim=-1),
        ATTENTION_SCALE
    )

    scores = scores.masked_fill(
        torch.logical_not(valid),
        float("-inf")
    )

    probabilities = torch.softmax(
        scores, dim=0
    )

    weighted = torch.mul(
        probabilities.unsqueeze(-1),
        vf
    )

    output = torch.sum(
        weighted, dim=0
    )

    return output.reshape(
        1, DH
    ).to(torch.float16)

def flat_full_decoder(
    x, cos, sin, kc, vc, pos,
    wn1, wq, wk, wv, wo,
    wn2, wg, wu, wd
):

    n1 = decomposed_rms(x, wn1)

    q = torch.mm(n1, wq)
    k = torch.mm(n1, wk)
    v = torch.mm(n1, wv)

    attention = ordinary_attention(
        q, k, v,
        cos, sin,
        kc, vc, pos
    )

    o = torch.mm(attention, wo)

    h = torch.add(x, o)

    n2 = decomposed_rms(h, wn2)

    g = torch.mm(n2, wg)
    u = torch.mm(n2, wu)

    a = decomposed_swiglu(g, u)

    d = torch.mm(a, wd)

    return torch.add(h, d)

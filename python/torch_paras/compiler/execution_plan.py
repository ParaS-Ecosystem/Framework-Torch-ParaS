"""Fixed-profile synchronous decoder execution plan.

Shared by NVIDIA and AMD. Graph replay is not enabled.
"""

import torch

from .patterns import ALL_NAMES, WEIGHT_NAMES


DH = 4096
DI = 11008
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
KV_WIDTH = KV_HEADS * HEAD_DIM
CAPACITY = 2048

CACHE_SHAPE = (
    CAPACITY, KV_HEADS, HEAD_DIM
)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def inference_only():

    require(
        not torch.is_grad_enabled(),
        "Decoder requires torch.no_grad()"
    )

    require(
        not torch.is_inference_mode_enabled(),
        "Version-tracked tensors are required"
    )

    require(
        not torch.is_autocast_enabled(),
        "GPU autocast unsupported"
    )

    require(
        not torch.is_autocast_cpu_enabled(),
        "CPU autocast unsupported"
    )


def signature(t):

    return (
        id(t),
        t.data_ptr(),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
    )


def validate_disjoint(tensors):

    ranges = []

    for tensor in tensors:

        begin = tensor.data_ptr()

        end = begin + (
            tensor.numel()
            * tensor.element_size()
        )

        require(
            begin > 0 and end > begin,
            "Invalid tensor address"
        )

        for old_begin, old_end in ranges:

            require(
                not (
                    begin < old_end
                    and old_begin < end
                ),
                "Unexpected tensor storage overlap"
            )

        ranges.append((begin, end))


def profile_spec():

    half = torch.float16

    single = torch.float32

    return {
        "x": ((1, DH), half),
        "cos": ((1, 64), single),
        "sin": ((1, 64), single),

        "kc": (CACHE_SHAPE, half),
        "vc": (CACHE_SHAPE, half),

        "pos": ((1,), torch.int32),

        "wn1": ((DH,), half),
        "wq": ((DH, DH), half),
        "wk": ((DH, KV_WIDTH), half),
        "wv": ((DH, KV_WIDTH), half),
        "wo": ((DH, DH), half),

        "wn2": ((DH,), half),
        "wg": ((DH, DI), half),
        "wu": ((DH, DI), half),
        "wd": ((DI, DH), half),
    }


def validate_profile(bound, device):

    require(
        set(bound) == set(ALL_NAMES),
        "Incomplete decoder bindings"
    )

    for name, (shape, dtype) in profile_spec().items():

        tensor = bound[name]

        require(
            isinstance(tensor, torch.Tensor),
            f"{name}: expected tensor"
        )

        require(
            tuple(tensor.shape) == shape,
            f"{name}: unsupported shape"
        )

        require(
            tensor.dtype == dtype,
            f"{name}: unsupported dtype"
        )

        require(
            tensor.device == device,
            f"{name}: incorrect device"
        )

        require(
            tensor.is_contiguous(),
            f"{name}: noncontiguous tensor"
        )

        require(
            not tensor.requires_grad,
            f"{name}: autograd unsupported"
        )

        require(
            not tensor.is_inference(),
            f"{name}: inference tensor unsupported"
        )


def make_workspace(device):

    def half(shape):

        return torch.empty(
            shape,
            dtype=torch.float16,
            device=device
        )

    def fp32(shape):

        return torch.empty(
            shape,
            dtype=torch.float32,
            device=device
        )

    packed = {
        "qkv": half(
            (1, DH + 2 * KV_WIDTH)
        ),

        "gu": half(
            (1, 2 * DI)
        ),
    }

    qkv = packed["qkv"]
    gu = packed["gu"]

    s = {
        "n1": half((1, DH)),
        "r1": fp32((1,)),

        "q": qkv[:, :DH],

        "k": qkv[
            :, DH:DH + KV_WIDTH
        ],

        "v": qkv[
            :, DH + KV_WIDTH:
        ],

        "qr": half(
            (1, HEADS, HEAD_DIM)
        ),

        "kr": half(
            (1, KV_HEADS, HEAD_DIM)
        ),

        "attn": half(
            (HEADS, HEAD_DIM)
        ),

        "o": half((1, DH)),
        "h": half((1, DH)),

        "n2": half((1, DH)),
        "r2": fp32((1,)),

        "g": gu[:, :DI],
        "u": gu[:, DI:],

        "a": half((1, DI)),
        "d": half((1, DH)),
        "y": half((1, DH)),
    }

    s["q3"] = s["q"].view(
        1, HEADS, HEAD_DIM
    )

    s["k3"] = s["k"].view(
        1, KV_HEADS, HEAD_DIM
    )

    s["v3"] = s["v"].view(
        1, KV_HEADS, HEAD_DIM
    )

    s["attn2"] = s["attn"].view(
        1, DH
    )

    require(
        all(
            tensor.is_contiguous()
            for tensor in s.values()
        ),
        "Noncontiguous workspace view"
    )

    return s, packed


class DecoderExecutionPlan:

    def __init__(
        self,
        runtime,
        gemm,
        bound
    ):

        from .kernels.decoder_ops import (
            dynamic_decoder,
            copy_static,
        )

        runtime.check_active()
        inference_only()

        require(
            gemm.runtime is runtime,
            "GEMM/runtime mismatch"
        )

        validate_profile(
            bound,
            runtime.device
        )

        validate_disjoint(
            bound.values()
        )

        self.runtime = runtime
        self.gemm = gemm

        self.dynamic_decoder = dynamic_decoder
        self.copy_static = copy_static

        self.closed = False
        self.poisoned = False
        self.next_position = None
        self.steps = 0

        self.weights = {
            name: bound[name]
            for name in WEIGHT_NAMES
        }

        self.caches = (
            bound["kc"],
            bound["vc"],
        )

        self.fixed = {
            **self.weights,
            "kc": self.caches[0],
            "vc": self.caches[1],
        }

        self.fixed_signatures = {
            name: signature(t)
            for name, t in self.fixed.items()
        }

        self.weight_versions = tuple(
            t._version
            for t in self.weights.values()
        )

        self.cache_versions = tuple(
            t._version
            for t in self.caches
        )

        # Check physical device placement before
        # preparing persistent storage.

        with torch.cuda.device(runtime.native_index):

            for t in bound.values():

                runtime.validate_tensor(t)

        runtime._C.synchronize(
            runtime.paras_index
        )

        # One-time weight packing. This first portable
        # implementation uses host-side packing, as
        # in the validated POC. No per-token packing.

        w = self.weights

        self.packed_weights = {

            "qkv": torch.cat(
                (
                    w["wq"].cpu(),
                    w["wk"].cpu(),
                    w["wv"].cpu()
                ),
                dim=1
            ).to(runtime.device),

            "gu": torch.cat(
                (
                    w["wg"].cpu(),
                    w["wu"].cpu()
                ),
                dim=1
            ).to(runtime.device),
        }

        self.workspace, self.packed_workspace = (
            make_workspace(runtime.device)
        )

        runtime._C.synchronize(
            runtime.paras_index
        )

        require(
            self.weight_versions == tuple(
                t._version
                for t in self.weights.values()
            ),
            "Weights changed during packing"
        )

        self.weight_pack_count = 1
        self.workspace_allocations = 1

    def guard(self, bound):

        self.runtime.check_active()

        inference_only()

        require(
            not self.closed,
            "Execution plan closed"
        )

        require(
            not self.poisoned,
            "Execution plan poisoned"
        )

        validate_profile(
            bound,
            self.runtime.device
        )

        for name, original in self.fixed.items():

            require(
                bound[name] is original
                and signature(original)
                    == self.fixed_signatures[name],
                f"Persistent binding changed: {name}"
            )

        require(
            self.weight_versions == tuple(
                t._version
                for t in self.weights.values()
            ),
            "Packed weights invalidated"
        )

        require(
            self.cache_versions == tuple(
                t._version
                for t in self.caches
            ),
            "External cache mutation detected"
        )

        validate_disjoint(
            bound.values()
        )

    def run(self, bound):

        self.guard(bound)

        runtime = self.runtime

        with torch.cuda.device(
            runtime.native_index
        ):

            runtime.validate_tensor(
                bound["pos"]
            )

        runtime._C.synchronize(
            runtime.paras_index
        )

        position = int(
            bound["pos"].cpu().item()
        )

        require(
            0 <= position < CAPACITY,
            "KV cache position out of range"
        )

        if self.next_position is not None:

            require(
                position == self.next_position,
                "Unexpected sequential position"
            )

        # Output storage is independent of the
        # reusable decoder workspace.

        output = torch.empty(
            (1, DH),
            dtype=torch.float16,
            device=runtime.device
        )

        buffers = (
            *bound.values(),
            *self.packed_weights.values(),
            *self.workspace.values(),
            *self.packed_workspace.values(),
            output,
        )

        def submit():

            # Conservatively mark both cache tensors
            # modified before raw kernel submission.

            for cache in self.caches:

                torch.autograd.graph.increment_version(
                    cache
                )

            result = self.dynamic_decoder(
                bound["x"],
                bound["cos"],
                bound["sin"],
                *self.caches,
                bound["pos"],
                self.weights,
                self.workspace,
                self.packed_weights,
                self.packed_workspace,
                self.gemm.submit
            )

            require(
                result is self.workspace["y"],
                "Unexpected decoder output"
            )

            self.copy_static(
                result,
                output
            )

            torch.autograd.graph.increment_version(
                output
            )

            return output

        try:

            result = runtime.execute(
                submit,
                buffers
            )

            versions = tuple(
                t._version
                for t in self.caches
            )

            require(
                versions == tuple(
                    v + 1
                    for v in self.cache_versions
                ),
                "Unexpected cache mutation count"
            )

        except BaseException:

            self.poisoned = True

            raise

        self.cache_versions = versions

        self.next_position = position + 1

        self.steps += 1

        return result

    def close(self):

        self.runtime.check_owner()

        if self.closed:
            return

        self.runtime.synchronize()

        self.closed = True

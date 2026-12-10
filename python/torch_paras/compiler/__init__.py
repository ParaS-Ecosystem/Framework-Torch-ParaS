"""Opt-in heterogeneous Torch-ParaS compiler."""

from .runtime import (
    RuntimeTarget,
    UnsupportedRuntime,
    detect_target,
    NativeRuntime,
    DeviceGemm,
    GemmError,
)

__all__ = [
    "RuntimeTarget",
    "UnsupportedRuntime",
    "detect_target",
    "NativeRuntime",
    "DeviceGemm",
    "GemmError",
]


def make_decoder_backend(runtime, gemm):
    """Create the opt-in strict decoder compiler."""

    from .backend import CompilerBackend

    return CompilerBackend(
        runtime,
        gemm
    )


__all__.append("make_decoder_backend")


def make_decoder_stack(
    runtime,
    gemm,
    inputs,
    layers,
    prefix=0
):
    """Construct an explicitly linked decoder stack."""

    from .stack import DecoderStack

    return DecoderStack(
        runtime,
        gemm,
        inputs,
        layers,
        prefix=prefix
    )


__all__.append("make_decoder_stack")

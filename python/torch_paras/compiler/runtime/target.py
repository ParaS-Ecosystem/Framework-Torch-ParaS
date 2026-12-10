"""Vendor-neutral runtime target discovery.

This module is intentionally importable without initializing
PyTorch, Triton, CUDA or HIP.
"""

from dataclasses import dataclass


class UnsupportedRuntime(RuntimeError):
    """The installed GPU runtime is unsupported or inconsistent."""


@dataclass(frozen=True)
class RuntimeTarget:

    vendor: str

    backend: str

    architecture: str

    wave_size: int

    device_index: int

    torch_version: str

    triton_version: str

    runtime_version: str


def select_vendor(cuda_version, hip_version):

    if hip_version and not cuda_version:
        return "amd", "hip"

    if cuda_version and not hip_version:
        return "nvidia", "cuda"

    raise UnsupportedRuntime(
        "Expected an unambiguous CUDA or ROCm PyTorch build"
    )


def validate_target_backend(
    expected_backend,
    actual_backend
):

    if expected_backend != actual_backend:
        raise UnsupportedRuntime(
            "PyTorch/Triton runtime mismatch: "
            f"expected {expected_backend}, "
            f"got {actual_backend}"
        )


def detect_target(device_index=0):

    # Optional dependencies remain lazy.

    import torch
    import triton

    if (
        type(device_index) is not int
        or device_index < 0
    ):
        raise ValueError(
            "Invalid GPU device index"
        )

    vendor, backend = select_vendor(
        torch.version.cuda,
        torch.version.hip
    )

    # ROCm PyTorch intentionally uses torch.cuda.

    if not torch.cuda.is_available():
        raise UnsupportedRuntime(
            "GPU runtime is unavailable"
        )

    if device_index >= torch.cuda.device_count():
        raise ValueError(
            "GPU device index out of range"
        )

    with torch.cuda.device(device_index):

        target = (
            triton.runtime.driver.active
            .get_current_target()
        )

    validate_target_backend(
        backend,
        target.backend
    )

    wave_size = int(target.warp_size)

    if wave_size not in (32, 64):
        raise UnsupportedRuntime(
            f"Unsupported warp/wavefront size: {wave_size}"
        )

    if vendor == "nvidia":

        if wave_size != 32:
            raise UnsupportedRuntime(
                "Unexpected NVIDIA warp size"
            )

        architecture = f"sm{target.arch}"

        runtime_version = str(
            torch.version.cuda
        )

    else:

        architecture = str(target.arch)

        if not architecture.startswith("gfx"):
            raise UnsupportedRuntime(
                "Unexpected AMD architecture: "
                f"{architecture}"
            )

        runtime_version = str(
            torch.version.hip
        )

    return RuntimeTarget(
        vendor=vendor,
        backend=backend,
        architecture=architecture,
        wave_size=wave_size,
        device_index=device_index,
        torch_version=str(torch.__version__),
        triton_version=str(triton.__version__),
        runtime_version=runtime_version
    )

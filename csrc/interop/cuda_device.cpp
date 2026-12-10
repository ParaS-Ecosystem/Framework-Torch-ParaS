// CUDA runtime-only translation unit.
//
// Do not include CLAP headers here. CLAP declares
// compatibility CUDA types that conflict with the
// official CUDA runtime declarations.

#include <cuda_runtime_api.h>

extern "C" int
ptsycl_cuda_current_device() noexcept
{
    int device = -1;

    const auto status = cudaGetDevice(&device);

    if (status != cudaSuccess)
        return -1;

    return device;
}

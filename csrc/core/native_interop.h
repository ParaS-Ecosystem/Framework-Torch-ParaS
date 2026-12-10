#pragma once

#include <cstdint>
#include <string>
#include <tuple>

#include <c10/util/Exception.h>

#include "core/context.h"

#if defined(PTSYCL_CUDA_INTEROP)
#include <cuda_runtime_api.h>
#elif defined(PTSYCL_HIP_INTEROP)
#include <hip/hip_runtime_api.h>
#endif

namespace ptsycl {
namespace native_interop {

using StreamInfo =
    std::tuple<std::string, int, std::uintptr_t>;

inline std::string backend_name() {

#if defined(PTSYCL_CUDA_INTEROP)
    return "cuda";
#elif defined(PTSYCL_HIP_INTEROP)
    return "hip";
#else
    return "unsupported";
#endif

}

inline StreamInfo stream_info(int index) {

#if defined(PTSYCL_BACKEND_SYCL) && \
    (defined(PTSYCL_CUDA_INTEROP) || \
     defined(PTSYCL_HIP_INTEROP))

    auto& context = Context::instance();

    TORCH_CHECK(
        index >= 0 &&
        index < context.device_count(),
        "Invalid ParaS device index");

    auto& queue = context.queue(index);

    TORCH_CHECK(
        queue.is_gpu(),
        "Native interop requires a GPU device");

    auto& sycl_queue = queue.sycl_queue();

    const auto device = sycl_queue.get_device();

    int native_index = -1;

    std::uintptr_t stream = 0;

#if defined(PTSYCL_CUDA_INTEROP)

    TORCH_CHECK(
        device.get_backend() == sycl::backend::cuda,
        "Expected a CUDA ParaS queue");

    native_index =
        sycl::get_native<
            sycl::backend::cuda>(device);

    sycl_queue.parasSYCL_enqueue_custom_operation(
        [&](sycl::interop_handle ih) {

            auto handle =
                ih.get_native_queue<
                    sycl::backend::cuda>();

            TORCH_CHECK(
                handle != nullptr,
                "Null ParaS CUDA stream");

            stream =
                reinterpret_cast<std::uintptr_t>(
                    handle);
        });

#elif defined(PTSYCL_HIP_INTEROP)

    TORCH_CHECK(
        device.get_backend() == sycl::backend::hip,
        "Expected a HIP ParaS queue");

    native_index =
        sycl::get_native<
            sycl::backend::hip>(device);

    sycl_queue.parasSYCL_enqueue_custom_operation(
        [&](sycl::interop_handle ih) {

            auto handle =
                ih.get_native_queue<
                    sycl::backend::hip>();

            TORCH_CHECK(
                handle != nullptr,
                "Null ParaS HIP stream");

            stream =
                reinterpret_cast<std::uintptr_t>(
                    handle);
        });

#endif

    TORCH_CHECK(
        native_index >= 0,
        "Invalid native GPU ordinal");

    TORCH_CHECK(
        stream != 0,
        "Native stream discovery failed");

    // Borrowed handle. ParaS owns the queue.
    return std::make_tuple(
        backend_name(),
        native_index,
        stream);

#else

    TORCH_CHECK(
        false,
        "Native GPU interop is not compiled in");

#endif

}

inline int pointer_device(std::uintptr_t address) {

    TORCH_CHECK(
        address != 0,
        "Null GPU pointer");

#if defined(PTSYCL_CUDA_INTEROP)

    cudaPointerAttributes attributes{};

    const auto status =
        cudaPointerGetAttributes(
            &attributes,
            reinterpret_cast<const void*>(address));

    TORCH_CHECK(
        status == cudaSuccess,
        "cudaPointerGetAttributes failed: ",
        cudaGetErrorString(status));

    TORCH_CHECK(
        attributes.type == cudaMemoryTypeDevice ||
        attributes.type == cudaMemoryTypeManaged,
        "Expected CUDA device-accessible allocation");

    TORCH_CHECK(
        attributes.device >= 0,
        "Invalid CUDA allocation ordinal");

    return attributes.device;

#elif defined(PTSYCL_HIP_INTEROP)

    hipPointerAttribute_t attributes{};

    const auto status =
        hipPointerGetAttributes(
            &attributes,
            reinterpret_cast<const void*>(address));

    TORCH_CHECK(
        status == hipSuccess,
        "hipPointerGetAttributes failed: ",
        hipGetErrorString(status));

    TORCH_CHECK(
        attributes.type == hipMemoryTypeDevice ||
        attributes.isManaged,
        "Expected HIP device-accessible allocation");

    TORCH_CHECK(
        attributes.device >= 0,
        "Invalid HIP allocation ordinal");

    return attributes.device;

#else

    TORCH_CHECK(
        false,
        "GPU pointer validation is unavailable");

#endif

}

} // namespace native_interop
} // namespace ptsycl

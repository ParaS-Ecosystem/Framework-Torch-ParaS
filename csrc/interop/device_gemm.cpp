// Internal device-resident GEMM bridge.
//
// Compiled with the host C++ compiler, independently
// of PyTorch and ParaS compiler-specific headers.
//
// NVIDIA: CLAP cuBLAS.
// AMD: official rocBLAS mixed-precision API.

#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <thread>

#if defined(PTSYCL_GEMM_CUDA)

#include <clap/blas/cublas/cublas_backend.hpp>

// Defined in the CUDA runtime-only translation unit.
extern "C" int
ptsycl_cuda_current_device() noexcept;

#elif defined(PTSYCL_GEMM_HIP)

#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>

#else
#error "Select one native GEMM provider"
#endif

#if defined(PTSYCL_GEMM_CUDA) && defined(PTSYCL_GEMM_HIP)
#error "Multiple native GEMM providers selected"
#endif

namespace {

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

int current_device()
{
    int index = -1;

#if defined(PTSYCL_GEMM_CUDA)

    index = ptsycl_cuda_current_device();

    require(
        index >= 0,
        "cudaGetDevice failed");

#elif defined(PTSYCL_GEMM_HIP)

    require(
        hipGetDevice(&index) == hipSuccess,
        "hipGetDevice failed");

#endif

    return index;
}

#if defined(PTSYCL_GEMM_HIP)

void check_rocblas(rocblas_status status)
{
    if (status != rocblas_status_success) {

        std::fprintf(
            stderr,
            "rocBLAS status: %d\n",
            static_cast<int>(status));

        throw std::runtime_error(
            "rocBLAS operation failed");
    }
}

#endif


class GemmHandle {
public:

    explicit GemmHandle(int device)
        : device_(device),
          owner_(std::this_thread::get_id())
    {
        require(
            current_device() == device_,
            "Incorrect current GPU");

#if defined(PTSYCL_GEMM_CUDA)

        cuda_backend_ =
            std::make_unique<clap::CuBlasBackend>();

#elif defined(PTSYCL_GEMM_HIP)

        check_rocblas(
            rocblas_create_handle(&hip_handle_));

        const auto status =
            rocblas_set_pointer_mode(
                hip_handle_,
                rocblas_pointer_mode_host);

        if (status != rocblas_status_success) {

            rocblas_destroy_handle(hip_handle_);

            hip_handle_ = nullptr;

            check_rocblas(status);
        }

#endif
    }

    ~GemmHandle() noexcept
    {
#if defined(PTSYCL_GEMM_HIP)

        if (hip_handle_) {

            rocblas_destroy_handle(
                hip_handle_);
        }

#endif
    }

    GemmHandle(const GemmHandle&) = delete;
    GemmHandle& operator=(const GemmHandle&) = delete;

    void guard() const
    {
        require(
            owner_ == std::this_thread::get_id(),
            "GEMM handle owner mismatch");

        require(
            current_device() == device_,
            "GEMM handle device mismatch");
    }

    void run(
        const void* a,
        const void* b,
        void* c,
        int m,
        int n,
        int k,
        void* stream)
    {
        guard();

        require(
            a && b && c && stream,
            "Null GEMM pointer or stream");

        require(
            m > 0 && n > 0 && k > 0,
            "Invalid GEMM dimensions");

        require(
            c != a && c != b,
            "GEMM output alias unsupported");

#if defined(PTSYCL_GEMM_CUDA)

        using DT = clap::BlasDataType;

        cuda_backend_->gemm_ex_strided_batched_device(
            clap::Layout::RowMajor,
            clap::Transpose::NoTrans,
            clap::Transpose::NoTrans,

            m, n, k,
            1.0f,

            a, DT::Float16, k,
            static_cast<long long>(m) * k,

            b, DT::Float16, n,
            static_cast<long long>(k) * n,

            0.0f,

            c, DT::Float16, n,
            static_cast<long long>(m) * n,

            1,
            stream);

#elif defined(PTSYCL_GEMM_HIP)

        check_rocblas(
            rocblas_set_stream(
                hip_handle_,
                reinterpret_cast<hipStream_t>(
                    stream)));

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Row-major A[M,K] * B[K,N] -> C[M,N].
        //
        // rocBLAS is column-major:
        // C^T[N,M] = B^T[N,K] * A^T[K,M].
        //
        // Swap A/B and M/N, without copying.

        check_rocblas(
            rocblas_gemm_ex(
                hip_handle_,

                rocblas_operation_none,
                rocblas_operation_none,

                n, m, k,

                &alpha,

                b,
                rocblas_datatype_f16_r,
                n,

                a,
                rocblas_datatype_f16_r,
                k,

                &beta,

                c,
                rocblas_datatype_f16_r,
                n,

                c,
                rocblas_datatype_f16_r,
                n,

                rocblas_datatype_f32_r,

                rocblas_gemm_algo_standard,
                0,
                0));

#endif
    }

private:

    int device_;

    std::thread::id owner_;

#if defined(PTSYCL_GEMM_CUDA)

    std::unique_ptr<clap::CuBlasBackend>
        cuda_backend_;

#elif defined(PTSYCL_GEMM_HIP)

    rocblas_handle hip_handle_ = nullptr;

#endif
};


template <typename Function>
int checked_call(Function&& fn) noexcept
{
    try {

        fn();

        return 0;

    } catch (const std::exception& exc) {

        std::fprintf(
            stderr,
            "Torch-ParaS GEMM: %s\n",
            exc.what());

        return -1;

    } catch (...) {

        return -2;
    }
}

} // namespace


extern "C" const char*
ptsycl_gemm_provider() noexcept
{
#if defined(PTSYCL_GEMM_CUDA)

    return "clap_cuda";

#elif defined(PTSYCL_GEMM_HIP)

    return "direct_rocblas";

#endif
}


extern "C" int ptsycl_gemm_create(
    int device,
    void** output) noexcept
{
    return checked_call([&] {

        require(output != nullptr,
                "Null handle destination");

        *output = nullptr;

        *output = new GemmHandle(device);
    });
}


extern "C" int ptsycl_gemm_fp16(
    void* handle,
    const void* a,
    const void* b,
    void* c,
    int m,
    int n,
    int k,
    void* stream) noexcept
{
    return checked_call([&] {

        require(handle != nullptr,
                "Null GEMM handle");

        static_cast<GemmHandle*>(handle)->run(
            a, b, c,
            m, n, k,
            stream);
    });
}


extern "C" int ptsycl_gemm_destroy(
    void* handle) noexcept
{
    return checked_call([&] {

        require(handle != nullptr,
                "Null GEMM handle");

        auto* h =
            static_cast<GemmHandle*>(handle);

        h->guard();

        // Caller must already have synchronized
        // every operation using this handle.

        delete h;
    });
}

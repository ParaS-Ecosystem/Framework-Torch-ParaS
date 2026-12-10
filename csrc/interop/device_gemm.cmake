# Optional standalone native device GEMM bridge.

option(
    PTSYCL_ENABLE_TRITON_GEMM
    "Build the experimental native FP16 GEMM bridge"
    OFF
)

if(PTSYCL_ENABLE_TRITON_GEMM)

    if(NOT PTSYCL_FLAVOR_DEFINE STREQUAL "PTSYCL_BACKEND_SYCL")
        message(FATAL_ERROR
            "Triton GEMM requires a GPU SYCL flavor")
    endif()

    set(_gemm_cxx "${PTSYCL_GCC_TOOLCHAIN}/bin/g++")

    if(NOT EXISTS "${_gemm_cxx}")
        message(FATAL_ERROR
            "Host C++ compiler not found: ${_gemm_cxx}")
    endif()

    set(_gemm_output
        "${CMAKE_BINARY_DIR}/libptsycl_device_gemm.so")

    set(_gemm_source
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/interop/device_gemm.cpp")

    set(_gemm_flags
        -std=c++17
        -O3
        -fPIC
        -shared
        -pthread
        -Wl,--no-undefined
    )

    set(_gemm_sources "${_gemm_source}")

    set(_gemm_libraries)
    set(_gemm_dependencies "${_gemm_source}")

    # ==================================================
    # NVIDIA CUDA + CLAP
    # ==================================================

    if(PTSYCL_PARASDEVICE_TARGET MATCHES "^cuda:")

        set(_gemm_cuda_helper
            "${CMAKE_CURRENT_SOURCE_DIR}/csrc/interop/cuda_device.cpp")

        list(APPEND _gemm_sources
            "${_gemm_cuda_helper}")

        list(APPEND _gemm_dependencies
            "${_gemm_cuda_helper}")

        find_path(PTSYCL_GEMM_CLAP_INCLUDE
            NAMES clap/blas/cublas/cublas_backend.hpp
            HINTS "$ENV{CLAP_HOME}/include")

        find_library(PTSYCL_GEMM_CLAP_LIBRARY
            NAMES clap
            HINTS
                "$ENV{CLAP_HOME}/lib64"
                "$ENV{CLAP_HOME}/lib")

        if(NOT PTSYCL_GEMM_CLAP_INCLUDE OR
           NOT PTSYCL_GEMM_CLAP_LIBRARY OR
           NOT PTSYCL_CUDART_LIBRARY)

            message(FATAL_ERROR
                "CLAP CUDA GEMM dependencies unavailable")

        endif()

        list(APPEND _gemm_flags
            -DPTSYCL_GEMM_CUDA
            "-I${PTSYCL_CUDA_HOME}/include"
            "-I${PTSYCL_GEMM_CLAP_INCLUDE}"
        )

        get_filename_component(
            _gemm_clap_dir
            "${PTSYCL_GEMM_CLAP_LIBRARY}"
            DIRECTORY
        )

        get_filename_component(
            _gemm_cuda_dir
            "${PTSYCL_CUDART_LIBRARY}"
            DIRECTORY
        )

        list(APPEND _gemm_libraries
            "${PTSYCL_GEMM_CLAP_LIBRARY}"
            "${PTSYCL_CUDART_LIBRARY}"
            "-Wl,-rpath,${_gemm_clap_dir}"
            "-Wl,-rpath,${_gemm_cuda_dir}"
        )

        list(APPEND _gemm_dependencies
            "${PTSYCL_GEMM_CLAP_LIBRARY}"
            "${PTSYCL_CUDART_LIBRARY}"
        )

        message(STATUS
            "Triton GEMM provider: CLAP CUDA")

    # ==================================================
    # AMD HIP + rocBLAS
    # ==================================================

    elseif(PTSYCL_PARASDEVICE_TARGET MATCHES "^hip:")

        find_path(PTSYCL_GEMM_ROCBLAS_INCLUDE
            NAMES rocblas/rocblas.h
            HINTS "${PTSYCL_ROCM_HOME}/include"
            NO_DEFAULT_PATH)

        find_library(PTSYCL_GEMM_ROCBLAS_LIBRARY
            NAMES rocblas
            HINTS
                "${PTSYCL_ROCM_HOME}/lib"
                "${PTSYCL_ROCM_HOME}/lib64"
            NO_DEFAULT_PATH)

        if(NOT PTSYCL_GEMM_ROCBLAS_INCLUDE OR
           NOT PTSYCL_GEMM_ROCBLAS_LIBRARY OR
           NOT PTSYCL_HIP_RUNTIME_LIBRARY OR
           NOT PTSYCL_HIP_INCLUDE_DIR)

            message(FATAL_ERROR
                "HIP/rocBLAS GEMM dependencies unavailable")

        endif()

        list(APPEND _gemm_flags
            -DPTSYCL_GEMM_HIP
            -D__HIP_PLATFORM_AMD__
            "-I${PTSYCL_HIP_INCLUDE_DIR}"
            "-I${PTSYCL_GEMM_ROCBLAS_INCLUDE}"
        )

        get_filename_component(
            _gemm_hip_dir
            "${PTSYCL_HIP_RUNTIME_LIBRARY}"
            DIRECTORY
        )

        get_filename_component(
            _gemm_rocblas_dir
            "${PTSYCL_GEMM_ROCBLAS_LIBRARY}"
            DIRECTORY
        )

        list(APPEND _gemm_libraries
            "${PTSYCL_GEMM_ROCBLAS_LIBRARY}"
            "${PTSYCL_HIP_RUNTIME_LIBRARY}"
            "-Wl,-rpath,${_gemm_hip_dir}"
            "-Wl,-rpath,${_gemm_rocblas_dir}"
        )

        list(APPEND _gemm_dependencies
            "${PTSYCL_GEMM_ROCBLAS_LIBRARY}"
            "${PTSYCL_HIP_RUNTIME_LIBRARY}"
        )

        message(STATUS
            "Triton GEMM provider: direct rocBLAS")

    else()

        message(FATAL_ERROR
            "Unsupported native GEMM target: "
            "${PTSYCL_PARASDEVICE_TARGET}")

    endif()

    add_custom_command(
        OUTPUT "${_gemm_output}"

        COMMAND "${_gemm_cxx}"
            ${_gemm_flags}
            ${_gemm_sources}
            -o "${_gemm_output}"
            ${_gemm_libraries}

        DEPENDS ${_gemm_dependencies}

        COMMENT "Building portable native device GEMM bridge"

        VERBATIM
    )

    add_custom_target(
        ptsycl_device_gemm ALL
        DEPENDS "${_gemm_output}"
    )

    add_dependencies(
        torch_paras_C
        ptsycl_device_gemm
    )

    message(STATUS
        "Native GEMM library: ${_gemm_output}")

endif()

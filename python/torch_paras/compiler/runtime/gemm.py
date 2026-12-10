"""Portable FP16 device GEMM with FP32 accumulation.

NVIDIA: CLAP CUDA.
AMD: direct rocBLAS.

The runtime retains every referenced allocation
until native execution completes.
"""

import ctypes
import os

from pathlib import Path


class GemmError(RuntimeError):
    pass


PROVIDERS = {
    "cuda": "clap_cuda",
    "hip": "direct_rocblas",
}


def require(condition, message):

    if not condition:
        raise GemmError(message)


def memory_range(tensor):

    start = int(tensor.data_ptr())

    end = start + (
        tensor.numel()
        * tensor.element_size()
    )

    require(
        start > 0 and end > start,
        "Invalid GEMM allocation"
    )

    return start, end


def overlaps(a, b):

    a0, a1 = memory_range(a)
    b0, b1 = memory_range(b)

    return a0 < b1 and b0 < a1


def validate_gemm_layout(a, b, c, expected_dtype):

    for tensor in (a, b, c):

        require(
            len(tensor.shape) == 2,
            "GEMM requires rank-2 tensors"
        )

        require(
            tensor.dtype == expected_dtype,
            "GEMM requires FP16 tensors"
        )

        require(
            tensor.is_contiguous(),
            "GEMM requires contiguous tensors"
        )

    m, k = map(int, a.shape)
    kb, n = map(int, b.shape)

    require(
        k == kb,
        "GEMM inner dimension mismatch"
    )

    require(
        tuple(c.shape) == (m, n),
        "Incorrect GEMM output shape"
    )

    require(
        all(
            0 < x <= 2147483647
            for x in (m, n, k)
        ),
        "Unsupported GEMM dimensions"
    )

    require(
        not overlaps(a, c),
        "GEMM output overlaps matrix A"
    )

    require(
        not overlaps(b, c),
        "GEMM output overlaps matrix B"
    )

    return m, n, k


def resolve_library(library_path=None):

    path = (
        library_path
        or os.environ.get(
            "PTSYCL_DEVICE_GEMM_LIBRARY"
        )
    )

    require(
        bool(path),
        "Provide library_path or set "
        "PTSYCL_DEVICE_GEMM_LIBRARY"
    )

    path = Path(path).expanduser().resolve()

    require(
        path.is_file(),
        f"Native GEMM library unavailable: {path}"
    )

    return path


class DeviceGemm:

    def __init__(
        self,
        runtime,
        library_path=None
    ):

        runtime.check_active()

        self.runtime = runtime
        self.torch = runtime._torch

        self.closed = False

        self.handle = ctypes.c_void_p()

        self.library_path = resolve_library(
            library_path
        )

        self.lib = ctypes.CDLL(
            str(self.library_path)
        )

        self._bind_functions()

        provider = self.lib.ptsycl_gemm_provider()

        require(
            provider is not None,
            "Native GEMM provider unavailable"
        )

        self.provider = provider.decode("ascii")

        require(
            self.provider == PROVIDERS.get(
                runtime.target.backend
            ),
            "Native GEMM provider/vendor mismatch"
        )

        with self.torch.cuda.device(
            runtime.native_index
        ):

            status = self.lib.ptsycl_gemm_create(
                runtime.native_index,
                ctypes.byref(self.handle)
            )

        require(
            status == 0
            and self.handle.value is not None,
            f"GEMM handle creation failed: {status}"
        )

    def _bind_functions(self):

        ptr = ctypes.c_void_p
        integer = ctypes.c_int

        self.lib.ptsycl_gemm_provider.argtypes = []
        self.lib.ptsycl_gemm_provider.restype = (
            ctypes.c_char_p
        )

        self.lib.ptsycl_gemm_create.argtypes = [
            integer,
            ctypes.POINTER(ptr)
        ]

        self.lib.ptsycl_gemm_create.restype = integer

        self.lib.ptsycl_gemm_fp16.argtypes = [
            ptr,
            ptr,
            ptr,
            ptr,
            integer,
            integer,
            integer,
            ptr
        ]

        self.lib.ptsycl_gemm_fp16.restype = integer

        self.lib.ptsycl_gemm_destroy.argtypes = [
            ptr
        ]

        self.lib.ptsycl_gemm_destroy.restype = integer

    def check_handle(self):

        self.runtime.check_owner()

        require(
            not self.closed,
            "GEMM handle is closed"
        )

        require(
            self.handle.value is not None,
            "Invalid GEMM handle"
        )

    def submit(self, a, b, c):

        """Submit inside NativeRuntime.execute().

        No new GPU allocation or synchronization
        is performed by this submission wrapper.
        """

        self.check_handle()

        runtime = self.runtime

        require(
            runtime.busy,
            "GEMM requires active native execution"
        )

        require(
            not runtime.poisoned,
            "Native runtime is poisoned"
        )

        for tensor in (a, b, c):

            require(
                any(
                    tensor is retained
                    for retained in
                    runtime._active_buffers
                ),
                "GEMM tensor not retained by runtime"
            )

        current = self.torch.cuda.current_stream(
            runtime.native_index
        )

        require(
            int(current.cuda_stream)
            == runtime.stream_pointer,
            "Incorrect native execution stream"
        )

        m, n, k = validate_gemm_layout(
            a, b, c,
            self.torch.float16
        )

        # Raw-pointer writes bypass the dispatcher.
        # Conservatively invalidate the output version
        # before handing the pointer to native BLAS.

        self.torch.autograd.graph.increment_version(c)

        status = self.lib.ptsycl_gemm_fp16(
            self.handle,
            a.data_ptr(),
            b.data_ptr(),
            c.data_ptr(),
            m, n, k,
            runtime.stream_pointer
        )

        require(
            status == 0,
            f"Native FP16 GEMM failed: {status}"
        )

        return c

    def mm(self, a, b, out):

        """Synchronous GEMM with a fresh completion boundary."""

        self.check_handle()

        validate_gemm_layout(
            a, b, out,
            self.torch.float16
        )

        return self.runtime.execute(
            lambda: self.submit(a, b, out),
            (a, b, out)
        )

    def close(self):

        self.runtime.check_owner()

        if self.closed:
            return

        require(
            not self.runtime.busy,
            "Cannot destroy active GEMM handle"
        )

        # If synchronization fails, do not destroy
        # the potentially in-use native handle.

        self.runtime.synchronize()

        with self.torch.cuda.device(
            self.runtime.native_index
        ):

            status = self.lib.ptsycl_gemm_destroy(
                self.handle
            )

        require(
            status == 0,
            f"GEMM handle destruction failed: {status}"
        )

        self.handle = ctypes.c_void_p()

        self.closed = True

    def __enter__(self):

        self.check_handle()

        return self

    def __exit__(self, exc_type, exc, traceback):

        self.close()

"""Synchronous native interop for NVIDIA and AMD.

Private implementation interface. External asynchronous
submissions require a separate allocator lifetime contract.
"""

import threading

from .target import (
    UnsupportedRuntime,
    detect_target,
)


# Retain allocations after a failed drain.
# Such a process should not perform further GPU execution.

_QUARANTINE = []
_DRAIN_FAILED = False


def validate_mapping(
    expected_backend,
    expected_ordinal,
    actual_backend,
    actual_ordinal,
    stream
):

    if expected_backend != actual_backend:

        raise UnsupportedRuntime(
            "ParaS/PyTorch vendor mismatch"
        )

    if expected_ordinal != actual_ordinal:

        raise UnsupportedRuntime(
            "ParaS/native device ordinal mismatch"
        )

    if type(stream) is not int or stream <= 0:

        raise UnsupportedRuntime(
            "Invalid native stream handle"
        )


class NativeRuntime:

    def __init__(
        self,
        paras_index,
        native_index
    ):

        import torch
        from torch_paras import _C

        if _DRAIN_FAILED:

            raise UnsupportedRuntime(
                "Previous GPU drain failed; restart process"
            )

        if type(paras_index) is not int \
                or paras_index < 0:

            raise ValueError(
                "Invalid ParaS device index"
            )

        self.target = detect_target(
            native_index
        )

        self.paras_index = paras_index

        self.native_index = native_index

        self.device = torch.device(
            f"paras:{paras_index}"
        )

        self._torch = torch
        self._C = _C

        self.owner = threading.get_ident()

        self.closed = False
        self.poisoned = False
        self.busy = False

        self._active_buffers = ()

        if not hasattr(
            _C, "_native_interop_info"
        ):

            raise UnsupportedRuntime(
                "Rebuild Torch-ParaS with native interop"
            )

        if _C._native_interop_backend() \
                != self.target.backend:

            raise UnsupportedRuntime(
                "Torch-ParaS build vendor mismatch"
            )

        if not _C.is_gpu_device(
            paras_index
        ):

            raise UnsupportedRuntime(
                "ParaS device is not a GPU"
            )

        # Finish existing ParaS work before
        # borrowing its native queue.

        _C.synchronize(paras_index)

        vendor, ordinal, pointer = \
            _C._native_interop_info(
                paras_index
            )

        validate_mapping(
            self.target.backend,
            native_index,
            vendor,
            ordinal,
            pointer
        )

        self.stream_pointer = pointer

        with torch.cuda.device(native_index):

            # ROCm PyTorch also uses torch.cuda.
            # This wrapper does not own the stream.

            self.stream = torch.cuda.ExternalStream(
                pointer,
                device=native_index
            )

            probe = torch.empty(
                (1,),
                dtype=torch.float32,
                device=self.device
            )

            self.validate_tensor(probe)

            _C.synchronize(paras_index)

            self.stream.synchronize()

        # Graph support is deliberately disabled
        # until vendor-specific capture validation.

        self.graph_supported = False

    def check_owner(self):

        if threading.get_ident() != self.owner:

            raise RuntimeError(
                "Native runtime owner mismatch"
            )

    def check_active(self):

        self.check_owner()

        if self.closed:

            raise RuntimeError(
                "Native runtime is closed"
            )

        if self.poisoned or _DRAIN_FAILED:

            raise RuntimeError(
                "Native runtime is poisoned"
            )

        if self.busy:

            raise RuntimeError(
                "Reentrant execution is unsupported"
            )

    def validate_tensor(self, tensor):

        if not isinstance(
            tensor, self._torch.Tensor
        ):

            raise TypeError(
                "Expected a torch.Tensor"
            )

        if tensor.device != self.device:

            raise RuntimeError(
                "Unexpected ParaS tensor device"
            )

        if tensor.requires_grad:

            raise RuntimeError(
                "Autograd is unsupported"
            )

        if tensor.numel() == 0 \
                or not tensor.is_contiguous():

            raise RuntimeError(
                "Expected nonempty contiguous tensor"
            )

        ordinal = self._C._native_pointer_device(
            tensor.data_ptr()
        )

        if ordinal != self.native_index:

            raise RuntimeError(
                "GPU allocation ordinal mismatch"
            )

    def synchronize(self):

        self.check_owner()

        with self._torch.cuda.device(
            self.native_index
        ):

            self.stream.synchronize()

    def execute(self, launch, buffers):

        """Execute a preallocated operation synchronously.

        Caller must provide every tensor referenced by
        the kernels. No temporary buffer allocation or
        release inside launch(), and no competing use
        of the borrowed ParaS queue.

        launch() must not create an asynchronous task.
        """

        global _DRAIN_FAILED

        self.check_active()

        torch = self._torch

        if torch.is_grad_enabled():

            raise RuntimeError(
                "Native runtime requires inference execution"
            )

        # Strong references are retained across all
        # submissions and the final completion wait.

        retained = tuple(buffers)

        if not retained:

            raise RuntimeError(
                "No execution buffers supplied"
            )

        with torch.cuda.device(
            self.native_index
        ):

            for tensor in retained:

                self.validate_tensor(tensor)

            self.busy = True

            self._active_buffers = retained

            try:

                # Safe handoff from previous ParaS
                # operations to the native runtime.

                self._C.synchronize(
                    self.paras_index
                )

                with torch.cuda.stream(
                    self.stream
                ):

                    current = torch.cuda.current_stream(
                        self.native_index
                    )

                    if int(current.cuda_stream) \
                            != self.stream_pointer:

                        raise RuntimeError(
                            "Unexpected native stream"
                        )

                    result = launch()

                self.stream.synchronize()

                return result

            except BaseException:

                self.poisoned = True

                try:

                    self.stream.synchronize()

                except BaseException:

                    _DRAIN_FAILED = True

                    _QUARANTINE.append(
                        (self, retained)
                    )

                # Never automatically retry a
                # possibly stateful submission.

                raise

            finally:

                self._active_buffers = ()

                self.busy = False

    def close(self):

        self.check_owner()

        if self.closed:

            return

        if self.busy:

            raise RuntimeError(
                "Runtime execution is active"
            )

        self.synchronize()

        # Never destroy ParaS-owned native stream.

        self.closed = True

    def describe(self):

        return {
            "vendor": self.target.vendor,
            "backend": self.target.backend,
            "architecture": self.target.architecture,
            "wave_size": self.target.wave_size,
            "paras_index": self.paras_index,
            "native_index": self.native_index,
            "graph_supported": self.graph_supported
        }

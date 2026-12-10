"""Inference-only CPU-master weight streaming.

Retain original CPU tensors and temporarily substitute
device-resident copies during layer execution.

No GPU-to-CPU weight copy is required on successful
completion. KV caches and activation outputs are not
part of the weight substitution.
"""

import torch
import torch_paras

# Retain failed submissions until process termination
# if safe GPU completion cannot be established.
QUARANTINE = []


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def tensor_slots(layer):

    result = []

    for module in layer.modules():

        for name, tensor in module._parameters.items():

            if tensor is not None:

                result.append((
                    module,
                    "_parameters",
                    name,
                    tensor
                ))

        for name, tensor in module._buffers.items():

            if tensor is not None:

                result.append((
                    module,
                    "_buffers",
                    name,
                    tensor
                ))

    return result


def tensor_signature(t):

    return (
        id(t),
        t.data_ptr(),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
        t._version,
    )


def validate_cpu_storage(slots):

    unique = {}

    for module, table, name, tensor in slots:

        require(
            tensor.device.type == "cpu",
            f"Expected CPU master tensor: {name}"
        )

        require(
            not tensor.requires_grad,
            "Training parameters are unsupported"
        )

        require(
            not tensor.is_inference(),
            "Version-tracked tensors required"
        )

        require(
            tensor.is_contiguous(),
            f"Noncontiguous CPU master: {name}"
        )

        unique[id(tensor)] = tensor

    # Preserve exact object aliases but reject distinct
    # tensor objects with overlapping storage ranges.

    ranges = []

    for tensor in unique.values():

        if tensor.numel() == 0:
            continue

        start = tensor.data_ptr()

        end = start + (
            tensor.numel()
            * tensor.element_size()
        )

        ranges.append((start, end))

    ranges.sort()

    for previous, current in zip(
        ranges, ranges[1:]
    ):

        require(
            previous[1] <= current[0],
            "Overlapping CPU tensor views unsupported"
        )

    return unique


class CpuMasterLayer:

    def __init__(self, layer, runtime):

        require(
            not layer.training,
            "Layer must be in evaluation mode"
        )

        require(
            not torch.is_grad_enabled(),
            "Streaming requires no_grad"
        )

        self.layer = layer
        self.runtime = runtime

        self.slots = tensor_slots(layer)

        self.cpu = validate_cpu_storage(
            self.slots
        )

        self.signatures = {

            key: tensor_signature(tensor)

            for key, tensor in self.cpu.items()
        }

        self.gpu = {}

        self.gpu_signatures = {}

        self.active = False
        self.poisoned = False

        self.weight_bytes = sum(
            t.numel() * t.element_size()
            for t in self.cpu.values()
        )

    def sync(self):

        self.runtime.synchronize()

        torch_paras.synchronize(
            self.runtime.device
        )

    def validate_cpu(self):

        for key, tensor in self.cpu.items():

            require(
                tensor_signature(tensor)
                == self.signatures[key],
                "CPU master weight changed"
            )

    def validate_slots(self, expected):

        for module, table, name, original in self.slots:

            actual = getattr(
                module, table
            )[name]

            require(
                actual is expected[id(original)],
                f"Unexpected tensor replacement: {name}"
            )

    def upload(self):

        self.runtime.check_active()

        require(
            not self.active,
            "Layer already active"
        )

        require(
            not self.poisoned,
            "Layer has been poisoned"
        )

        self.validate_cpu()

        self.validate_slots(self.cpu)

        self.active = True

        try:

            # Copy each unique tensor only once.

            for key, original in self.cpu.items():

                target = original.detach().to(
                    self.runtime.device
                )

                if isinstance(
                    original,
                    torch.nn.Parameter
                ):

                    target = torch.nn.Parameter(
                        target,
                        requires_grad=False
                    )

                self.gpu[key] = target

            self.sync()

            self.gpu_signatures = {

                key: tensor_signature(tensor)

                for key, tensor in self.gpu.items()
            }

            # Substitute tensors without changing
            # module identities or registered hooks.

            for module, table, name, original in self.slots:

                getattr(module, table)[name] = (
                    self.gpu[id(original)]
                )

            self.validate_slots(self.gpu)

        except BaseException:

            self.poisoned = True

            self.abort()

            raise

    def restore_cpu(self):

        for module, table, name, original in self.slots:

            getattr(module, table)[name] = original

        self.validate_slots(self.cpu)

        self.validate_cpu()

        self.gpu_signatures.clear()

        # Safe only after successful synchronization.

        self.gpu.clear()

        self.active = False

    def release(self):

        require(
            self.active,
            "Layer has not been uploaded"
        )

        try:

            # Finish all readers of temporary weights.

            self.sync()

            self.validate_slots(self.gpu)

            for key, tensor in self.gpu.items():

                require(
                    tensor_signature(tensor)
                    == self.gpu_signatures[key],
                    "Device weight or buffer modified"
                )

            self.restore_cpu()

        except BaseException:

            self.poisoned = True

            self.abort()

            raise

    def abort(self):

        if not self.active:
            return

        self.poisoned = True

        try:

            self.sync()

        except BaseException:

            # Do not release allocations after an
            # unsuccessful completion boundary.

            QUARANTINE.append(self)

            raise RuntimeError(
                "Unable to drain GPU work; "
                "terminate this process"
            )

        self.restore_cpu()

# Experimental heterogeneous Triton integration

Torch-ParaS is developing an opt-in compiler and native
GPU interoperability layer for NVIDIA CUDA and AMD HIP/ROCm.

## Shared architecture

The intended compiler frontend, graph lowering, execution
planner and mathematical Triton kernels are vendor-neutral.

| Component | NVIDIA | AMD |
|---|---|---|
| Native runtime | CUDA | HIP |
| GEMM provider | CLAP cuBLAS | Direct rocBLAS |
| Matrix precision | FP16 | FP16 |
| Accumulation | FP32 | FP32 |
| Native stream | CUDA | HIP |
| Triton compiler | NVIDIA | AMD |

Direct rocBLAS is used because the inspected CLAP ROCm
backend does not implement the extended FP16 GEMM override.

## Optional build

The native device GEMM bridge is disabled by default.

Enable using:

    -DPTSYCL_ENABLE_TRITON_GEMM=ON

NVIDIA requires a compatible CUDA SYCL build.

AMD requires a compatible HIP SYCL build and:

    PTSYCL_ROCM_HOME=/path/to/rocm

The build produces libptsycl_device_gemm.so.

Provide the library path using:

    PTSYCL_DEVICE_GEMM_LIBRARY=/absolute/path/to/library.so

Alternatively, pass library_path to DeviceGemm.

## Runtime ownership

The native stream remains owned by ParaS.

The vendor-neutral internal interoperability API is
preferred for new compiler/runtime code.

The CUDA-specific _native_cuda_stream hook is retained
for compatibility with earlier experimental callers.
Neither hook transfers stream ownership to Python.

NativeRuntime retains the declared execution buffers
until the native operation completes.

The current experimental contract requires:

- Exclusive queue usage during native execution.
- Single-thread ownership.
- Contiguous preallocated GPU tensors.
- Inference-only execution.
- Explicit GEMM handle cleanup before runtime cleanup.
- No automatic retry after a submission failure.

This is not a general asynchronous allocator integration.

## Validation

The original NVIDIA proof of concept passed single-layer
and two-layer execution experiments.

The permanent CUDA implementation has subsequently passed
NVIDIA V100 build and numerical hardware acceptance,
including actual torch.compile execution and explicit
multi-layer decoder execution.

The HIP implementation requires separate AMD compilation
and numerical hardware validation.

The strict fixed-profile FX compiler is enabled through
its explicit backend factory. Production graph capture,
generalized graph compilation and AMD kernel tuning remain
outside the validated scope.

Run the host-only tests with:

    python tests/compiler/test_portable_gemm.py

These tests validate Python interfaces and rejection logic.
They do not prove numerical GPU correctness.

## Experimental decoder compiler

The compiler now includes a strict FX matcher and a shared
synchronous decoder execution plan.

The supported initial profile is:

- Batch size 1, single-token decode.
- FP16 activations and weights.
- Hidden dimension 4096.
- Intermediate dimension 11008.
- 32 query heads and 8 KV heads.
- Head dimension 128.
- KV cache capacity 2048.
- RMSNorm epsilon 1e-6.

The execution plan packs QKV and Gate-Up weights once,
uses persistent workspace storage, and submits four GEMMs
per decoder layer.

NativeRuntime and DeviceGemm are shared by the compiler
backend. The native provider is selected by the GPU vendor.

The compiler factory is:

    make_decoder_backend(runtime, gemm)

It returns a callable suitable for use as an explicit
torch.compile backend with fullgraph=True and dynamic=False.

Only matching graphs are accepted. Unsupported graphs are
rejected before decoder execution. There is no automatic
fallback after a potentially stateful submission.

Use torch.no_grad(), not inference_mode(), for this initial
version-tracked implementation.

Packed weights and cache tensor bindings must remain stable.
The caller supplies a valid existing KV-cache prefix and must
advance token positions sequentially.

One-time weight packing currently uses host-side copies.
Per-token decode uses persistent GPU weights and workspaces.

Close the compiler backend, then DeviceGemm, then NativeRuntime.

Automatic multi-layer FX recognition, production graph
replay and generalized decoder shapes remain pending.

The explicit decoder stack and separate Param2 model-specific
operator adapter have been implemented and validated on NVIDIA.

Host-only validation includes structural FX matching,
mutation rejection, meta-tensor workspace checks and mocked
four-GEMM decoder dispatch.

Run:

    python tests/compiler/test_decoder_compiler.py

These host tests alone do not establish numerical GPU
correctness or successful Dynamo compilation.

Separate NVIDIA hardware acceptance has validated actual
Dynamo compilation and decoder execution for the supported
fixed profile. AMD hardware acceptance remains pending.

## Explicit multi-layer decoder stack

The experimental make_decoder_stack factory connects
multiple compatible decoder execution plans.

Each layer retains independent weights, packed weights,
workspace and KV-cache storage.

Intermediate activations remain on the GPU and pass
directly between consecutive layers.

There is one synchronous NativeRuntime execution region
per token for the complete stack. Preflight synchronization
and position validation occur before that region.

The initial implementation requires exclusive access to
the underlying queue and all persistent tensor storage.

The caller supplies valid initial cache contents and the
corresponding prefix. Positions must advance sequentially.

A failed submission invalidates the complete stack.
Already-executed cache writes are not rolled back.

Graph capture remains disabled.

This is explicit layer composition, not automatic
recognition of arbitrary multi-layer FX graphs.

Run the host-only stack regression with:

    python tests/compiler/test_decoder_stack.py

The complete host regression consists of the portable GEMM,
decoder compiler and decoder stack test modules.

## Hardware acceptance

Build the corresponding CUDA or HIP Torch-ParaS flavor
with PTSYCL_ENABLE_TRITON_GEMM enabled.

Execute on an approved GPU using the native GEMM library
built for the same vendor:

    python tests/compiler/gpu_acceptance.py \
        --paras-index 0 \
        --native-index 0 \
        --layers 2 \
        --gemm-library /absolute/path/libptsycl_device_gemm.so

The test compares:

- Actual torch.compile decoder execution.
- Explicit linked ParaS decoder execution.
- Native Triton decoder execution using torch.mm.
- Independent native eager decoder mathematics.
- KV-cache updates and preserved cache regions.
- Retained output storage.

The reported timing is preliminary synchronized
stack latency, excluding initial weight packing and input
upload. Four measured tokens per case are insufficient
for a comprehensive performance claim.

The NVIDIA CUDA build and hardware acceptance tests have
passed on Tesla V100.

AMD build and execution results remain pending.

The test uses synthetic fixed-profile decoder layers,
not an end-to-end Param2 model.

## Param2 model-specific adapter

The Param2 adapter provides explicit BF16-storage
RMSNorm and fused SwiGLU operators using Triton.

FP32 arithmetic and explicit BF16 rounding preserve
the intermediate precision policy of the original
Param2 model implementation.

The adapter is opt-in and replaces only supported
RMSNorm and MLP forward methods. Existing linear
projections, attention, KV-cache management, expert
selection and expert aggregation remain unchanged.

The real-weight acceptance test uses layer streaming
on memory-constrained GPUs and compares identical
baseline and Triton-enabled token inputs.

The acceptance gate checks model logits, greedy token
selection, KV-cache tensors and routed expert identities.

Streaming and instrumentation timings are correctness
diagnostics, not representative inference benchmarks.

This is model-specific operator substitution, not
whole-model FX compilation.

AMD execution remains subject to separate validation.


## NVIDIA validation and Param2 performance

Validation environment:

- NVIDIA Tesla V100, SM70, 16 GiB device memory.
- PyTorch 2.5.1+cu121.
- Triton 3.1.0.
- BF16 checkpoint storage with FP32 arithmetic and explicit
  BF16 rounding in the Param2 Triton operators.

### Native interoperability

The runtime uses the native CUDA/HIP stream associated with
the ParaS device queue. Tensor pointers are validated before
submission and retained until completion.

The NVIDIA implementation was validated with direct FP16
CLAP GEMM, actual torch.compile execution, fixed-profile
dense decoder compilation and GPU-resident multi-layer
execution.

The HIP implementation remains subject to AMD compilation
and hardware acceptance.

### Real Param2 model validation

The opt-in Param2 adapter substitutes supported RMSNorm and
SwiGLU operations without replacing the original model's
attention, expert routing, aggregation or cache semantics.

Validation on Param2-17B-A2.4B-Thinking included:

- All 21 decoder layers.
- Eight-token prefill and one subsequent decode step.
- Exact observed logits and KV-cache agreement for the
  tested inputs.
- Matching selected experts and generated token IDs.
- 170 RMSNorm and 722 SwiGLU kernel invocations during the
  original real-model acceptance run.

This is model-specific operator substitution, not automatic
whole-model MoE compilation.

### Native Triton operator comparison

The matched operator benchmark covered 16 configurations,
six execution policies and 2,880 wall-clock timing samples.

Median ParaS-versus-native stream-event differences across
the tested configurations were:

- RMSNorm: -0.413%.
- SwiGLU: +0.357%.

These are repeated-launch stream intervals, not isolated
hardware kernel execution measurements.

### CPU-master streaming benchmark

The optional streaming benchmark retains immutable CPU
weights, uploads temporary device copies and restores the
original CPU tensor references after synchronization.

It avoids explicit device-to-host weight copy-back.

Instrumented median wall-clock latency, seconds:

| Policy | Prefill | Decode |
| --- | ---: | ---: |
| Original ParaS, roundtrip streaming | 27.033 | 13.847 |
| ParaS + Triton, roundtrip streaming | 28.227 | 16.062 |
| Original ParaS, CPU-master streaming | 12.650 | 10.586 |
| ParaS + Triton, CPU-master streaming | 11.880 | 9.841 |

Combined speedup relative to original roundtrip streaming:

- Prefill: 2.275x.
- Decode: 1.407x.

Matched CPU-master policy comparison with and without Triton:

- Prefill: 1.065x observed speedup.
- Decode: 1.076x observed speedup.

The Triton decode offload phase decreased from 6607.736 ms
to 25.380 ms, approximately 99.616%.

Logical weight copy-back avoided per model forward:
33,777,958,656 bytes (31.458 GiB).

All nine matched candidate comparisons reported exact
logits and exact KV-cache tensors for the tested sequence.
The benchmark produced 336 measured layer timing records.

Only two measured rounds were performed. The performance
results are preliminary and include diagnostic
synchronization, validation and layer-streaming overhead.

Logical transfer sizes are not physical PCIe measurements.
Weight upload remains the dominant cost.

### Reproducing the optional benchmarks

Use the isolated NVIDIA build and the matching runtime
environment. Set PYTHONPATH to the built Python package
and provide the correct ParaS/native device indices.

Set PARAS_IDX and CUDA_IDX to the verified matching ParaS
and native GPU ordinals. The values below are examples and
must be adjusted to the actual device mapping.

Operator benchmark:

    PARAS_IDX=0 CUDA_IDX=0 python tests/compiler/bench_param2_ops.py SOURCE RESULT

CPU-master streaming benchmark:

    PARAS_IDX=0 CUDA_IDX=0 STREAM_REPEATS=2 python tests/compiler/bench_master_streaming.py MODEL SOURCE RESULT

SOURCE is the framework source directory containing
python/torch_paras/_C.so. RESULT must be an existing
writable results directory.

The streaming benchmark requires a local Param2 checkpoint,
sufficient host memory and an exclusively available approved
GPU resource.

### Current limitations

- The fixed-profile dense decoder compiler does not provide
  arbitrary graph or automatic complete Param2 MoE support.
- CPU-master streaming is an opt-in benchmark helper, not
  a default runtime or general-purpose weight manager.
- It assumes immutable inference weights, supported
  registered parameters/buffers and exclusive execution.
- Version-counter checks cannot detect every raw-pointer
  mutation.
- Production graph replay is not enabled.
- AMD compilation and execution are deferred.
- Native BF16 Tensor Core acceleration is not claimed
  on V100.
- No complete native CUDA Param2 model benchmark has
  been established.

### Regression coverage

NVIDIA acceptance:

- Three direct FP16 GEMM configurations.
- Actual torch.compile decoder execution.
- Twenty-four multi-layer token validation steps.
- Thirty-six compiler host regression tests.
- Existing framework regression: 194 passed, zero failed,
  one skipped because of unavailable oneDNN CPU runtime.

The original working framework extension remained unchanged.

### Source-review compatibility correction

The original conditional CUDA runtime linkage and RPATH
behavior are preserved independently of the native CUDA
interoperability compile definitions.

HIP runtime linkage and RPATH handling remain specific to
HIP SYCL builds.

This source-level correction requires build verification.
Previously recorded NVIDIA hardware results apply to the
validated build preceding this compatibility correction.

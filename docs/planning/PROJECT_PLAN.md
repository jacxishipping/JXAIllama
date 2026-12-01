# Project Plan — Rust CPU Inference Engine

**Version:** 1.0  
**Status:** Approved planning baseline  
**Target OS:** Linux  
**Architectures:** x86-64 and AArch64  
**Distribution:** Rust library  
**Model format:** GGUF  
**Primary workload:** Prompt prefill

---

## 1. Executive summary

Build an independent, native Rust library for CPU-only large language model inference. The engine will support Linux on x86-64 and AArch64, load GGUF models, discover CPU capabilities at runtime, select safe architecture-specific kernels, and provide a reproducible benchmark suite against llama.cpp.

The primary performance objective is prompt-processing throughput. Generation speed, memory efficiency, model compatibility and concurrent execution are secondary but required capabilities.

The first implementation must favor correctness and observability over premature optimization. A scalar reference backend and a working end-to-end model path must exist before advanced SIMD and quantized kernels are treated as production-ready.

## 2. Goals

### 2.1 Primary goals

- Native Rust inference runtime; no mandatory C++ inference backend.
- Linux support on x86-64 and AArch64.
- GGUF parsing, validation and tensor access.
- Extensible model architecture registry.
- FP32 reference operations and selected lower-precision/quantized formats.
- Scalar fallback for all required operations.
- Runtime CPU feature detection and safe kernel dispatch.
- Native CPU GEMM/GEMV, normalization, activation, positional embedding and attention operations.
- Memory-mapped model loading, reusable workspaces and KV cache.
- Reproducible prefill benchmarks against pinned llama.cpp revisions.
- Public Rust API suitable for integration into other applications.

### 2.2 Secondary goals

- Competitive token generation.
- Batch and multi-request execution.
- NUMA-aware placement on systems that expose multiple nodes.
- Optional CPU affinity.
- Model memory admission estimates.
- CLI tools for hardware and model inspection.
- Stable library API and documentation.

## 3. Non-goals for initial releases

- GPU or accelerator execution.
- HTTP server or OpenAI-compatible server.
- Distributed inference.
- Training or fine-tuning.
- Every existing model architecture at launch.
- Every GGUF quantization type at launch.
- Automatic downloading of model weights.
- Guaranteeing that arbitrarily large models fit on arbitrary hardware.
- Claiming universal superiority over llama.cpp.

These may be reconsidered after the library reaches a stable, measured v1.0.

## 4. Constraints and assumptions

| Item | Current position |
|---|---|
| CPU model | Unknown; discover at runtime |
| RAM | Unknown; discover at runtime |
| Storage | Mixed; support mmap and explicit preload |
| OS | Linux |
| CPU targets | x86-64 and AArch64 |
| Model format | GGUF |
| Deployment | Library / SDK |
| GPU | Not required |
| Main metric | Prefill tokens/second |

The engine must not assume AVX2, AVX-512, AMX, NEON or SVE is present. Hardware presence, OS enablement, compiled kernel availability and runtime usability must be distinguished.

## 5. Success criteria

The project is successful when:

1. A supported GGUF model loads and completes real prompt processing and generation.
2. x86-64 and AArch64 builds and native test runs are maintained.
3. Every optimized kernel is validated against a scalar reference.
4. Unsupported CPU instructions are never executed.
5. Unsupported model architectures and tensor types fail explicitly.
6. Benchmark reports include enough metadata to reproduce comparisons.
7. Prefill performance is measured against an optimized, pinned llama.cpp build.
8. Memory use, loading behavior and errors are observable.
9. The public library API is documented and versioned.

Performance improvements are workload-specific. The initial goal is to reach parity on selected configurations, then pursue measured gains. A proposed stretch goal is at least 10% prefill improvement on one or more representative, reproducible configurations; this is not a guaranteed outcome.

## 6. System architecture

### 6.1 Layered design

Application
  -> Public Rust API
  -> Engine context
  -> Model loader / architecture registry
  -> Execution graph and runtime
  -> Tensor operations
  -> Kernel dispatcher
  -> Scalar / x86 / ARM kernels
  -> Memory manager and scheduler

### 6.2 Crate boundaries

| Crate | Responsibility |
|---|---|
| rci-core | Public API, configuration, errors |
| rci-runtime | Graph execution, sessions, execution plans |
| rci-tensor | Tensor metadata, shapes, strides, views |
| rci-model | Model metadata and architecture registry |
| rci-gguf | GGUF parser and validated tensor directory |
| rci-kernels | Scalar and architecture-specific kernels |
| rci-quant | Quantization formats, block decoding, conversion |
| rci-memory | mmap, arenas, workspaces and memory planning |
| rci-hardware | CPU discovery, topology and feature usability |
| rci-scheduler | Worker pools, affinity and scheduling |
| rci-attention | Attention implementations and KV cache |
| rci-tokenizer | Tokenizer metadata and tokenization |
| rci-bench | Independent benchmark runner and reports |

The benchmark crate must be usable without routing measurements through the public inference API.

## 7. Model and operator strategy

Start with one validated decoder-only architecture, preferably a Llama-family path. Add architecture variants only after the first path is correct.

Required initial operator set:
- Token embedding lookup.
- RMSNorm.
- Q/K/V projections.
- RoPE.
- MHA/GQA attention.
- Output projection.
- Residual addition.
- SwiGLU feed-forward network.
- Final normalization and logits.

Architecture registry entries must validate metadata and tensor mapping before graph creation. GGUF is a container format, not proof that all architectures or tensor encodings are supported.

## 8. Runtime flow

1. Caller creates Engine with resource and execution configuration.
2. Engine discovers hardware and selects safe kernel candidates.
3. Caller loads a GGUF model.
4. Loader validates file header, metadata, tensor offsets, lengths, alignment and supported types.
5. Architecture registry validates required metadata and tensors.
6. Runtime creates an execution graph and reusable workspace plan.
7. Caller creates an inference session.
8. Input is tokenized or supplied as token IDs.
9. Prefill executes through transformer layers and populates KV cache.
10. Runtime returns logits and prefill metrics.
11. Generation repeatedly samples/chooses a token and advances the model.
12. Session can be reset or dropped, releasing request-owned state.

## 9. Memory architecture

Separate memory ownership into:

- Model storage: mmap and optional explicit preload.
- Tensor arena: reusable intermediate activations.
- Kernel workspace: aligned scratch buffers sized by execution plan.
- KV cache: session-owned, block-managed attention state.
- Tokenizer/session state: request-owned reusable buffers.

Admission estimates should include weights, KV cache, workspace, runtime overhead and a safety margin. Estimates must be labeled estimates, not exact predictions.

For mixed storage environments, expose mmap and preload modes. Record page faults and loading time. HDD-backed random access can be very slow; do not claim mmap removes the need for physical RAM or storage I/O.

## 10. CPU dispatch

Dispatch must account for:
- CPU architecture and vendor/model.
- Physical and logical core counts.
- SIMD and matrix extensions.
- OS-enabled state for features requiring OS support.
- Compiled kernel availability.
- Tensor dtype, dimensions, layout and workload shape.

Use baseline-compatible binaries with isolated specialized functions or modules. Every optimized path must have a safe fallback. AMX, SVE and other optional extensions require appropriate OS/runtime support checks.

Autotuning must be bounded, safe, optional and cached by CPU identity, feature set, kernel version and workload shape. Do not run expensive tuning for every inference call.

## 11. Threading and scheduling

Use a controlled worker pool rather than spawning a new thread pool for each operation or request. Avoid oversubscription between operator-level parallelism and request-level concurrency.

Initial priorities:
- Correct single-request execution.
- Configurable thread count.
- Stable parallel GEMM.
- Request/session isolation.
- Cancellation-safe work.
- Optional affinity.

Later:
- Batch formation and length bucketing.
- Continuous batching.
- NUMA-local worker and workspace placement.
- Adaptive scheduling under concurrent load.

## 12. Dependency policy

Keep the mandatory dependency set small. Candidate dependencies:

| Crate | Purpose |
|---|---|
| thiserror | Typed library errors |
| anyhow | Application-level error context |
| serde / serde_json | Configuration and reports |
| tracing | Diagnostics |
| half | FP16/BF16 types |
| bytemuck | Validated byte casting |
| memmap2 | File mapping |
| rayon | Optional parallel iterator support |
| crossbeam-channel | Worker communication |
| parking_lot | Synchronization |
| libc | Linux interfaces |
| raw-cpuid | x86 CPU discovery |
| clap | Optional CLI |

Development:
- criterion
- proptest
- approx
- tempfile

Do not assume a dependency is required merely because it is listed. Verify current versions, MSRV, licensing and platform support when creating Cargo.lock. Keep any BLAS backend optional and outside the native baseline.

## 13. Quality and safety

- Treat model files as untrusted input.
- Validate all offsets, sizes, multiplication and alignment calculations.
- Bound metadata and allocation sizes.
- Keep unsafe Rust in narrow, documented modules.
- Document safety invariants for pointer operations.
- Use scalar implementations as correctness oracles.
- Run property-based tests on parsers and tensor operations.
- Run Miri where applicable.
- Use sanitizers and race detection where supported.
- Reject unsupported features explicitly.

## 14. Delivery approach

Deliver in vertical slices:
1. Foundation and scalar operations.
2. GGUF inspection and validated loading.
3. First end-to-end model architecture.
4. SIMD and quantization.
5. Prefill and attention optimization.
6. Memory, batching and NUMA.
7. Compatibility, qualification and stable API.

Do not spend multiple milestones building generic infrastructure without an end-to-end model path.

## 15. Definition of done

A feature is done only when:
- Its API and behavior are documented.
- Unit and integration tests pass.
- Error cases are tested.
- Unsupported cases fail explicitly.
- Performance-sensitive code has a benchmark.
- Unsafe code is reviewed.
- CI covers applicable targets.
- Results and known limitations are recorded.

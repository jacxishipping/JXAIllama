# Product Roadmap — Rust CPU Inference Engine

**Planning baseline:** 1.0  
**Scheduling model:** Milestone-based; estimates are indicative and depend on team size and hardware availability.

## Roadmap overview

| Release | Focus | Exit result |
|---|---|---|
| v0.1.0 | Foundation | Hardware, tensor, GGUF inspection, scalar kernels |
| v0.2.0 | Runtime core | Graph executor, memory plan, session lifecycle |
| v0.3.0 | First inference | One complete decoder-only GGUF model path |
| v0.4.0 | SIMD | x86-64 AVX2 and ARM NEON optimized paths |
| v0.5.0 | Quantization | Validated Q4/Q8 inference |
| v0.6.0 | Prefill optimization | Tuned GEMM and tiled attention |
| v0.7.0 | Memory and concurrency | KV cache, batching, NUMA foundations |
| v0.8.0 | Compatibility | Additional model families and GGUF variants |
| v0.9.0 | Qualification | Full correctness, portability and benchmark matrix |
| v1.0.0 | Stable library | Versioned API, docs, packaging and support policy |

---

## M0 — v0.1.0 Foundation

**Indicative duration:** 1–2 weeks

### Work
- Create Cargo workspace and crate skeletons.
- Set stable Rust toolchain and Linux CI.
- Add x86-64 and AArch64 build targets.
- Implement CPU architecture and feature discovery.
- Implement tensor shapes, dtypes, strides and views.
- Implement scalar FP32 GEMM/GEMV and basic operations.
- Implement GGUF header, metadata and tensor-directory inspection.
- Implement mmap wrapper and basic aligned workspace.
- Add benchmark report schema.

### Exit criteria
- Workspace builds on x86-64 and AArch64.
- Hardware inspector reports actual detected capabilities.
- Scalar operations pass numerical tests.
- Malformed GGUF fixtures are rejected safely.
- Benchmark runner records machine and build metadata.

### Explicitly not done
No claim of complete LLM inference.

## M1 — v0.2.0 Runtime core

**Indicative duration:** 2–4 weeks

### Work
- Tensor storage ownership and validated views.
- Execution graph representation.
- Operator registry and execution plan.
- Workspace lifetime planning and buffer reuse.
- Worker pool and thread-count configuration.
- Model metadata abstraction and architecture registry.
- Tokenizer interface.
- Session lifecycle and structured errors.

### Exit criteria
- A synthetic transformer graph executes correctly.
- Graph execution is deterministic within documented numerical tolerances.
- Memory planner detects invalid lifetimes and buffer bounds.
- Session creation, reset and drop do not leak request-owned state.

## M2 — v0.3.0 First complete inference

**Indicative duration:** 3–5 weeks

### Work
- Complete one Llama-family decoder-only architecture.
- Validate tensor names, dimensions and mappings.
- Implement embeddings, RMSNorm, QKV projections, RoPE, GQA/MHA, residuals, SwiGLU and logits.
- Implement KV cache baseline.
- Add token-ID prefill and generation.
- Add an example that loads a local GGUF model.

### Exit criteria
- At least one explicitly listed model/checkpoint and supported GGUF quantization loads.
- Prefill produces finite logits.
- Greedy generation matches reference behavior within defined tolerance/expected token checks.
- Unsupported architecture or tensor type returns an actionable error.

## M3 — v0.4.0 SIMD

**Indicative duration:** 3–6 weeks

### Work
- Isolate x86-64 and AArch64 kernel modules.
- Implement AVX2 GEMM/GEMV and common vector operations.
- Implement NEON kernels.
- Add optional AVX-512 and SVE variants where hardware and compiler support allow.
- Implement runtime dispatch and fallback tests.
- Add kernel-level benchmark suite.

### Exit criteria
- Every optimized kernel passes scalar-reference tests.
- Baseline binaries run without advanced instructions.
- Runtime dispatch never selects an unavailable or OS-disabled feature.
- Performance results are reported per CPU and workload.

## M4 — v0.5.0 Quantization

**Indicative duration:** 3–6 weeks

### Work
- Define explicit GGUF quantization block descriptors.
- Implement Q4_0 and Q8_0 decoding.
- Add Q4/Q8 dot products and matrix-vector paths.
- Add quantized matrix-matrix paths.
- Fuse dequantization with compute where beneficial.
- Add numerical and perplexity evaluation.

### Exit criteria
- Decoding matches trusted reference fixtures.
- No full-model FP32 expansion is required for supported quantized paths.
- Output and task-quality degradation are measured.
- Unsupported quantization variants are rejected explicitly.

## M5 — v0.6.0 Prefill optimization

**Indicative duration:** 4–8 weeks

### Work
- Optimize blocked GEMM and packing.
- Add shape-aware kernel selection.
- Implement tiled online-softmax attention.
- Add causal masking and GQA handling.
- Reduce activation materialization.
- Add chunked prefill.
- Add batch and variable-length experiments.
- Profile real model workloads.

### Exit criteria
- Correctness maintained across prompt lengths.
- Long-context path avoids unnecessary full attention-score materialization.
- Prefill benchmark suite is reproducible.
- At least one identified workload demonstrates improvement over the project's initial baseline.
- Results are compared against pinned optimized llama.cpp.

## M6 — v0.7.0 Memory and concurrency

**Indicative duration:** 3–6 weeks

### Work
- KV cache block allocator.
- Memory admission estimates.
- mmap/preload policies and metrics.
- Worker affinity and CPU topology awareness.
- NUMA topology and optional placement.
- Request concurrency and cancellation.
- Batch formation and length bucketing.

### Exit criteria
- Memory usage is observable.
- Resource exhaustion returns controlled errors.
- Concurrent sessions do not corrupt each other's state.
- NUMA placement is verified on a multi-node host when available.
- Thread scaling and concurrent tail latency are reported.

## M7 — v0.8.0 Compatibility expansion

**Indicative duration:** 3–8 weeks, depending on architectures

### Work
- Add Qwen-family architecture variants.
- Add Mistral-family variants.
- Add Gemma-family variants.
- Add BF16 and selected additional GGUF quantization types.
- Expand tokenizer compatibility.
- Build a model compatibility registry and test corpus.

### Exit criteria
- Each architecture has explicit supported checkpoints and tensor mappings.
- Each supported quantization type has decoder and numerical tests.
- Unsupported combinations are documented and rejected.

## M8 — v0.9.0 Qualification

**Indicative duration:** 3–5 weeks

### Work
- Full x86-64 and ARM64 validation.
- Correctness, parser fuzzing and stress tests.
- Memory and concurrency qualification.
- llama.cpp benchmark comparisons.
- Performance regression tracking.
- Unsafe Rust audit.
- API review and documentation.

### Exit criteria
- No known critical correctness or memory-safety defects.
- Reproducible benchmark reports.
- Documented hardware and model support matrix.
- Release candidate passes CI and native hardware tests.

## M9 — v1.0.0 Stable library

### Work
- Freeze public API.
- Publish API documentation.
- Publish supported model/quantization matrix.
- Add semantic versioning policy.
- Provide examples and integration guide.
- Publish release artifacts and reproducible build instructions.

### Exit criteria
- Stable public API.
- Supported configurations documented.
- Known limitations documented.
- Release qualification complete.

---

## Parallel workstreams

| Workstream | Starts | Depends on |
|---|---|---|
| Hardware and build infrastructure | M0 | None |
| Tensor and memory foundations | M0 | None |
| GGUF parser | M0 | None |
| Scalar kernels | M0 | Tensor foundation |
| Runtime graph | M1 | Tensor and scalar ops |
| First model architecture | M1 | GGUF + runtime |
| SIMD kernels | M2/M3 | Scalar references |
| Quantized kernels | M3/M4 | Quant descriptors |
| Attention optimization | M2/M5 | Correct attention |
| NUMA and batching | M5/M6 | Runtime scheduler |
| Benchmark qualification | M0 onward | Benchmark harness |

## Release governance

- Every milestone ends with a demo, test report and known-limitations list.
- No milestone is accepted based only on code merged.
- Performance changes require before/after reports on named hardware.
- API-breaking changes before v1.0 are allowed but must be documented.
- Unsupported features must fail explicitly.

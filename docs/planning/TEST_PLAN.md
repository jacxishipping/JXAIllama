# Test and Acceptance Plan

## 1. Test layers

1. Unit tests: parsers, tensor metadata, quantization blocks and utility functions.
2. Property tests: shapes, strides, offsets, lengths and malformed input.
3. Numerical tests: optimized kernels against scalar references.
4. Integration tests: GGUF load through model execution.
5. Cross-platform tests: native x86-64 and AArch64.
6. Stress tests: long prompts, memory pressure, concurrency and repeated session lifecycle.
7. Performance tests: controlled benchmarks against pinned baselines.
8. Security tests: malformed/untrusted model files and unsafe boundaries.

## 2. Acceptance matrix

| ID | Test | Required result |
|---|---|---|
| AT-001 | x86-64 build | Pass |
| AT-002 | AArch64 build | Pass |
| AT-003 | CPU discovery | Actual capabilities reported |
| AT-004 | Scalar fallback | Works on baseline CPU |
| AT-005 | GGUF valid fixture | Correct parse |
| AT-006 | GGUF truncated fixture | Safe rejection |
| AT-007 | GGUF invalid offset | Safe rejection |
| AT-008 | GGUF oversized metadata | Bounded rejection |
| AT-009 | Tensor shape overflow | Rejected |
| AT-010 | Tensor view bounds | No out-of-range access |
| AT-011 | Scalar GEMM | Reference passes |
| AT-012 | SIMD GEMM | Matches tolerance |
| AT-013 | Q4 decoding | Matches trusted fixture |
| AT-014 | Q8 decoding | Matches trusted fixture |
| AT-015 | Quantized GEMM | Numerical tolerance passes |
| AT-016 | Kernel dispatch | Only eligible kernel selected |
| AT-017 | Unsupported feature | Scalar fallback or explicit error |
| AT-018 | Model architecture | Supported graph builds |
| AT-019 | Prefill | Finite logits and valid metrics |
| AT-020 | Generation | Valid token IDs and termination |
| AT-021 | KV cache | Correct update and reset |
| AT-022 | Memory limit | Controlled admission/error |
| AT-023 | Session isolation | No cross-session state corruption |
| AT-024 | Thread scaling | Correct outputs across counts |
| AT-025 | Benchmark report | Complete reproducibility metadata |

## 3. Numerical criteria

Use operation-specific tolerances. Floating-point SIMD results may differ due to accumulation order. Do not require bitwise equality unless the operation is designed to be exact.

For quantized formats:
- Verify exact block decoding.
- Verify scale/minimum handling.
- Verify integer accumulation.
- Compare dequantized values to reference.
- Compare logits.
- Measure perplexity or task-level quality on a fixed evaluation set.

## 4. Model acceptance

For every supported architecture/model:
- Record model source and file hash.
- Record GGUF version and quantization.
- Validate metadata and tensor names.
- Validate all tensor shapes.
- Compare selected intermediate tensors to reference.
- Compare logits on fixed token sequences.
- Test multiple sequence lengths.
- Test reset and repeated session use.
- Document known deviations.

## 5. Portability acceptance

Run tests on actual native machines:
- x86-64 baseline without optional SIMD.
- x86-64 AVX2.
- AVX-512-capable host where available.
- ARM64 NEON.
- SVE-capable host where available.

Cross-compilation validates buildability but not native performance or runtime correctness.

## 6. Safety acceptance

- Fuzz GGUF parser.
- Check all arithmetic for overflow.
- Bound allocations from file-provided metadata.
- Audit unsafe blocks.
- Run Miri on applicable components.
- Run AddressSanitizer/UndefinedBehaviorSanitizer where supported.
- Run thread/race checks where supported.
- Test cancellation and failure cleanup.
- Verify malformed files cannot cause unbounded allocation or invalid memory access.

## 7. Definition of release acceptance

A release is accepted only when:
- Required tests pass.
- Known failures are documented.
- Supported model and quantization matrix is updated.
- Benchmark reports are attached.
- Unsafe code changes have review.
- No critical correctness or memory-safety issue remains open.

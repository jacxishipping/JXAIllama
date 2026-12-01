# CPU Kernel Implementation Plan

## 1. Objective

Build native CPU kernels that make prefill fast without compromising correctness or portability. The scalar backend is the numerical reference. Optimized backends are selected only when compiled, supported by hardware and OS, and valid for the operation's shape and layout.

## 2. Kernel inventory

| Operation | Scalar baseline | x86 targets | ARM targets | Priority |
|---|---|---|---|---|
| FP32 GEMM | Required | AVX2, AVX-512 | NEON, SVE | P0 |
| FP32 GEMV | Required | AVX2, AVX-512 | NEON, SVE | P0 |
| FP16/BF16 conversion and ops | Required | supported vector paths | supported vector paths | P1 |
| Q8 dot/GEMV | Required | VNNI/AMX where usable | DotProd/I8MM where usable | P1 |
| Q4 dot/GEMV | Required | packed SIMD | packed SIMD | P1 |
| RMSNorm | Required | AVX2/AVX-512 | NEON/SVE | P1 |
| RoPE | Required | AVX2/AVX-512 | NEON/SVE | P1 |
| Softmax | Required | vectorized | vectorized | P1 |
| SiLU/SwiGLU | Required | vectorized/fused | vectorized/fused | P1 |
| Attention | Reference | tiled specialized | tiled specialized | P0 |
| Embedding lookup | Required | cache-aware | cache-aware | P2 |

P0/P1/P2 indicate sequencing priority, not a performance guarantee.

## 3. GEMM strategy

For C[M,N] = A[M,K] × B[K,N]:
- Implement scalar reference first.
- Use cache blocking over M/N/K.
- Pack weights/activations when measured beneficial.
- Use architecture-specific microkernels.
- Tune tile sizes per CPU family and shape.
- Avoid one universal tile configuration.
- Record packing cost separately from compute.
- Benchmark small, medium and large matrices.

For prompt prefill, projection and feed-forward GEMMs are major targets because multiple prompt tokens create matrix-matrix workloads.

## 4. GEMV strategy

Generation often uses matrix-vector operations. Implement a correct scalar path and optimized vector paths. Keep generation optimization separate from prefill tuning so improvements in one do not conceal regressions in the other.

## 5. Quantized kernels

Initial supported target formats:
- Q4_0.
- Q8_0.

Potential follow-on formats:
- Q4_1.
- Q5_0/Q5_1.
- Other formats only after block layout and numerical tests exist.

Implement:
1. Format descriptor and validation.
2. Scalar block decoder.
3. Scalar dot product.
4. Quantized GEMV.
5. Quantized GEMM.
6. Fused dequantization/compute where beneficial.
7. SIMD-specific packed implementation.
8. Accuracy and full-model quality evaluation.

Do not equate weight-only quantization with fully integer activation/weight inference. Treat them as different execution paths.

## 6. Attention

Reference formula:

Attention(Q,K,V) = softmax(QK^T / sqrt(d_k) + mask) V

Implement a clear reference path first. Then implement tiled online-softmax attention:
- Load Q tile.
- Iterate K tiles.
- Compute score tile.
- Update numerically stable running max and normalization sum.
- Accumulate weighted V tile.
- Write output tile.

Support causal masking and GQA. Validate against reference outputs over different sequence lengths, head dimensions and masks. Do not materialize the full score matrix in the optimized long-context path.

## 7. Kernel dispatch

Dispatcher inputs:
- Operation.
- Dtype and quantization.
- Dimensions.
- Layout and strides.
- Alignment.
- CPU features.
- OS-enabled state.
- Compiled candidates.
- Optional cached tuning result.

Dispatcher output:
- Kernel identifier.
- Eligibility reason.
- Workspace requirement.
- Threading plan.

Provide diagnostic mode to report the chosen kernel. Add tests that force each backend and verify fallback behavior.

## 8. Implementation order

1. Scalar FP32 elementwise and reductions.
2. Scalar FP32 GEMM/GEMV.
3. Tensor layout and packing utilities.
4. FP16/BF16 conversions and reference operations.
5. AVX2 and NEON GEMM/GEMV.
6. RMSNorm, RoPE, Softmax, SiLU and SwiGLU.
7. Q8 reference and optimized paths.
8. Q4 reference and optimized paths.
9. Tiled attention.
10. Optional AVX-512, VNNI, AMX, SVE and other extension-specific paths.
11. Shape-aware autotuning.
12. Cross-architecture regression qualification.

## 9. Performance engineering rules

- Measure before optimizing.
- Profile whole-model prefill, not just microkernels.
- Include packing and dispatch overhead.
- Benchmark multiple sequence lengths.
- Benchmark multiple thread counts.
- Pin CPU frequency/governor policy where permitted and record it.
- Record thermal and background-load conditions.
- Avoid hard-coded claims based on instruction width alone.
- Keep a known-good scalar path.
- Do not use unsafe vector loads without proving bounds and alignment.

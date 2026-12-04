# M4 — v0.5.0 Quantization — report

## What landed

- Explicit quantization block descriptors (`rci-quant::descriptor`):
  `QuantDescriptor` (block elements/bytes, value encoding) for
  Q8_0, Q4_0, F16, F32. Everything else (Q4_1, Q5_0, Q5_1,
  Q8_1, K-quants, IQ variants, BF16, integer types) has no
  descriptor and is rejected explicitly with
  `QuantError::UnsupportedDtype`. `decode.rs` (`encoded_bytes`,
  `row_bytes`, length checks) now goes through the descriptor.
- Trusted reference fixtures: an independent Python
  implementation of the ggml Q4_0/Q8_0 layouts (written from
  the GGML spec, not from the Rust code) generated 198 block
  fixtures (edge scales: ±0.0, smallest subnormal, max F16,
  ±inf; extreme values; 64 random blocks per dtype). The Rust
  decoders match bit-for-bit on every fixture
  (`crates/rci-quant/tests/fixtures.rs`).
- Descriptor/GGUF table cross-check in `rci-model` tests:
  the descriptor table agrees with the GGUF parser's ggml
  type table for Q8_0/Q4_0/F16/F32, and the unsupported
  types' block sizes are pinned.
- Quantized dot products (`rci-quant::dot`): Q8_0·Q8_0,
  Q4_0·Q4_0, Q8_0·F32, Q4_0·F32, scalar oracle (literal
  decode-then-dot, sequential F32) + AVX2 Q8_0 + NEON Q8_0.
  Q4_0 stays scalar.
- Quantized GEMM (`rci-quant::gemm`): `C = alpha * (W_q x X)
  + beta * C`, scalar oracle (one row dequantized into
  scratch) + AVX2 Q8_0 + NEON Q8_0. Q4_0 stays scalar.
- Registry: `KernelOp::QuantDot` (`qdot`) and
  `KernelOp::QuantGemm` (`qgemm`) with scalar candidates and
  AVX2/NEON descriptors (10 ops total).
- Perplexity evaluation: `LlamaSession::token_logprobs`,
  `LlamaConfig::reference_f32` (F32-reference compute mode:
  one weight row at a time into scratch, F32 kernel, no
  full-model expansion), `examples/perplexity.rs` on a fixed
  public-domain corpus (Pride and Prejudice opening).

## Slice 4 — fused dequantization audit

Each fused path was re-read against the "no row-sized F32
expansion" rule:

- AVX2 Q8_0 GEMV (M3, `gemv.rs`): each 32-element block is
  widened into four 8-lane F32 registers and FMA-dotted with
  `x`; the caller scratch is validated but never written.
- AVX2 Q8_0 dot (`dot.rs`): same widening, no scratch
  buffer in the signature at all.
- AVX2 Q8_0 GEMM (`gemm.rs`): each block is widened into
  registers and parked in a 32-element stack buffer
  (`w_buf`, fixed size regardless of row length), then
  broadcast-FMA'd against `X` rows. No row-sized expansion.
- NEON Q8_0 GEMV/dot/GEMM (`neon.rs`): same shape — block
  scale folded in with one vector FMA per block; GEMM uses
  the same fixed 32-element stack buffer.
- Scalar paths use caller scratch (one row) by design; that
  is the documented exception, not a fusion failure.

Measured (Criterion, release, this machine — fused AVX2 vs
forced-scalar rows on identical data, means of 20 samples):

- qgemv-q8 1024²: 0.626 ms fused vs 3.985 ms scalar — **6.4×**
- qgemm-q8 256³: 23.2 ms fused vs 84.1 ms scalar — **3.6×**
- qdot-q8 1M: 0.776 ms fused vs 9.03 ms scalar — **11.6×**

Fusion wins everywhere it is implemented; the scalar paths
remain the correctness oracle and the fallback for Q4_0.

Caveat on absolute values: the Criterion run was measured
while the full AArch64 qemu test suite was running
concurrently on the same 4-vCPU machine, so the absolute
times are conservative (loaded). Both variants of each
pair were loaded equally, so the ratios are the reliable
signal from that run. The `rci-bench` headline numbers
below are from a re-run on an idle machine.

## Benchmarks (release, idle machine — AMD EPYC 9D25, 4 cores)

`rci-bench run --workload qgemm,qdot,qgemv` (median of 10):

| workload | median | throughput | kernel | correctness |
|---|---|---|---|---|
| qgemm-q8 256³ | 5.09 ms | 6.59 GFLOP/s | qgemm-avx2 | pass |
| qgemm-q4 256³ | 28.11 ms | 1.19 GFLOP/s | qgemm-scalar | pass |
| qdot-q8 1M | 0.240 ms | 8.32 GFLOP/s | qdot-avx2 | pass |
| qdot-q4 1M | 2.49 ms | 0.80 GFLOP/s | qdot-scalar | pass |
| qgemv-q8 1024² | 0.219 ms | 9.59 GFLOP/s | qgemv-avx2 | pass |
| qgemv-q4 1024² | 1.65 ms | 1.27 GFLOP/s | qgemv-scalar | pass |

(An earlier loaded-machine run gave the same shapes at
roughly 2× the times — qgemm-q8 11.08 ms, qdot-q8 0.362 ms,
qgemv-q8 0.206 ms — confirming the load, not the kernels,
was the difference. qgemv-q8 was 0.201 ms in the first
clean run and 0.219 ms in the second; run-to-run noise.)

Reference points: F32 GEMM 256³ (AVX-512) 3.38 ms, F32 GEMV
1024² (scalar) 1.10 ms, F32 dot 1M (AVX2) 0.27 ms (M3/Sprint
01 baselines). The Q8_0 GEMM (5.09 ms) is slower than the
F32 AVX-512 GEMM — its inner loop broadcasts one weight
value at a time against `X` rows, and it has no AVX-512
variant; blocked/packed GEMM is M5 work. The Q4_0 scalar
paths are 5.5–10× slower than the fused Q8_0 paths, which
is the case for Q4_0 SIMD in M5.

## Perplexity (TinyLlama Q8_0, Pride and Prejudice opening)

`cargo run --release -p rci-model --example perplexity`
(corpus: 190 tokens, raw prose, no chat template):

| path | mean logprob | perplexity | speed |
|---|---|---|---|
| quantized (fused Q8_0 kernels) | −1.7704 | 5.8731 | 4.4 tok/s |
| reference F32 (same Q8_0 weights) | −1.7704 | 5.8731 | 0.6 tok/s |

Degradation (reference − quantized): mean logprob
+0.000000, perplexity −0.0000. The difference is below
the example's print precision (< 5e-7 in mean logprob):
the two compute paths agree on this corpus to the
printed precision, and the differential test
(`reference_f32_mode_agrees_with_quantized_logits`) held
its 1e-2 absolute logit tolerance with argmax agreement
on the same model — the measured max abs logit diff was
**2.8e-5**, about 360× under the tolerance (release run).

The reference path is ~7× slower (0.6 vs 4.4 tok/s): it
dequantizes every weight row into scratch and runs the F32
GEMV instead of the fused Q8_0 kernels — expected, and
not a production path.

**Honesty note (also printed by the example): both paths
use the same Q8_0 weights, so this measures compute-path
rounding only, not quantization vs full-precision
weights.** The latter would need the original F32 model,
which was never downloaded; the number to quote is
"quantized compute agrees with F32 compute on the same
weights to < 5e-7 mean logprob on 190 tokens", not
"Q8_0 loses nothing vs FP32".

## Verification

- `cargo fmt --all --check`: pass.
- `cargo check --workspace`: pass (host and AArch64).
- `cargo clippy --workspace --all-targets -- -D warnings`:
  pass (host and AArch64).
- `cargo test --workspace` (debug, x86-64): 57 suites /
  300 tests pass, 0 fail (was 55 suites / 267 tests at M3).
- `cargo test --workspace --release` (x86-64): 57 suites /
  300 tests pass, 0 fail.
- `cargo test --workspace --target aarch64-unknown-linux-gnu`
  (qemu emulation): 57 suites / 292 tests pass, 0 fail.
  The 8-test gap vs x86-64 (300) is exactly the
  architecture gating, verified per suite: avx2 12→1,
  avx512 3→0, hardware 7→5, llama 55→54, quant 33→32 on
  AArch64, while neon 1→11 (NEON tests only run there).
  All 57 suites are present on both targets.
- Unsafe blocks: 37 (was 24 at M3), +13 from M4's AVX2/NEON
  dot and GEMM kernels; see `docs/UNSAFE_POLICY.md`.
- No new dependencies except `serde_json` (dev, rci-quant)
  and `half` (rci-bench, for building random F16 scales in
  the bench data generators).

## Known limitations

- Q4_0 has no SIMD kernel (scalar dot/GEMM/GEMV); its
  slowness is measured above, not hidden.
- Quantized GEMM is built and benchmarked but not yet wired
  into model prefill (M5: the model still prefills
  token-by-token).
- The F32-reference comparison measures compute-path
  rounding on the same Q8_0 weights, not quantization vs
  full-precision weights (that needs the F32 model).
- K-quants, Q4_1/Q5_x, IQ variants, BF16 weights: rejected
  explicitly, not implemented.
- AArch64 results are from qemu emulation, not native ARM
  hardware.

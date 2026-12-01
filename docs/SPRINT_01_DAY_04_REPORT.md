# Sprint 01 — Day 4 Report

Date: 2026-12-01
Scope: Scalar reference operations (`rci-kernels`, Sprint 01 Day 4)
Status: **Done.**

## What was done

Implemented the scalar reference backend in `rci-kernels`.
Every function is the correctness oracle that optimized
kernels are validated against later. Accumulation is
sequential and deterministic; SIMD results may differ in
accumulation order within the test plan's tolerances.
No `unsafe` code in this crate.

- `src/elementwise.rs` — `add`, `mul`, `scale`,
  `add_in_place`, `sigmoid`, `silu` (SiLU for SwiGLU).
- `src/reduce.rs` — `dot` (index order), `sum`, `mean`
  (`None` for empty input).
- `src/gemm.rs` — scalar GEMM `C = alpha*A*B + beta*C`
  (row-major, `A` `[m,k]`, `B` `[k,n]`, `C` `[m,n]`) and
  GEMV `y = alpha*A*x + beta*y`, plus `gemm_tensors()` over
  contiguous F32 `TensorView`s, validating shapes and dtypes.
  Dimensions are grouped in a `GemmDims { m, n, k }` struct.
- `src/rmsnorm.rs` — `rmsnorm` (one row, optional weight,
  `y = x / sqrt(mean(x^2) + eps) * w`) and `rmsnorm_rows`
  for a `[rows, cols]` matrix.
- `src/error.rs` — typed `KernelError`: length/shape
  mismatch, dimension overflow, tensor argument/shape.
- Zero-size handling, defined and tested: a zero dimension
  makes GEMM/GEMV a no-op that still validates slice
  lengths; the `beta` term is still applied to existing `C`
  / `y`. Empty dot/sum is 0; empty RMSNorm is a no-op.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-kernels` | Pass — 9 integration + 4 property = 13 |
| `cargo test --workspace` | Pass, no failures |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-kernels --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |

## Numerical fixtures (hand-computed, verified with Python)

- Dot `[1,2,3]·[4,5,6] = 32`.
- GEMM `[[1,2,3],[4,5,6]] × [[7,8],[9,10],[11,12]] =
  [[58,64],[139,154]]`; with `alpha=2, beta=1` from ones:
  `[[117,129],[279,309]]`.
- GEMV with `x=[1,0,-1]`: `[-2,-2]`.
- RMSNorm `[1,2,3,4]`, eps 1e-6:
  `[0.36514835, 0.7302967, 1.095445, 1.4605934]`;
  weighted `[0.5,1,1.5,2]`:
  `[0.18257418, 0.7302967, 1.6431676, 2.9211868]`;
  zero vector → zeros; `[-3,4]` →
  `[-0.8485281, 1.1313708]`. Tolerances 1e-5/1e-6 via `approx`.
- Property tests: dot/GEMM/GEMV against an independent
  reference in the test (different loop order), RMSNorm
  output mean-square ≈ 1.

## Issues found and fixed during verification

1. **Clippy `too_many_arguments`:** `gemm()` took 8
   arguments. Grouped the dimensions into a `GemmDims`
   struct (6 arguments now). This is a genuine API
   improvement, not just a lint fix — callers can no
   longer silently swap `m`/`n`/`k` as easily.
2. **Test import not updated by the refactor script:**
   `GemmDims` was used in the tests but not imported
   (the script's match string did not match the
   formatted `use` block). Fixed the import directly.

## Known limitations

- Scalar only — no SIMD, no quantized kernels yet (M3–M5).
- No transposed GEMM variants yet; transpose handling
  lands with the runtime/graph work.
- `gemv` still takes 7 arguments (the clippy limit);
  it will get the same dims-struct treatment if a
  further parameter is ever added.

## Next step

Day 5 — GGUF parser (`rci-gguf`): magic/version, metadata
types, arrays with limits, tensor directory, bounds
validation, inspect-model example.

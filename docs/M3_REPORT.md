# M3 — v0.4.0 SIMD — report

Date: 2026-12-01. Plan: `docs/M3_PLAN.md`. Baseline:
`docs/M3_BASELINE.md` (+ `docs/benchmarks/m3-baseline.json`,
`docs/benchmarks/m3-hardware-report.json`). All five slices
complete and verified at a clean boundary. No GitHub push,
no history/tag change, no `.github/workflows/ci.yml` touch.
Local commit only (see below).

## What was built

- **Slice 1 — baseline + machine capability** (docs only):
  scalar baselines re-measured on HEAD `3abf213` (release,
  `rci-bench run --runs 20 --warmup 5`, median-of-medians
  over 3 runs): GEMM 256³ 26.16 ms / 1.28 GFLOP/s, GEMV
  1024² 1.102 ms, dot 1M 1.085 ms, RMSNorm 4096 0.009 ms;
  TinyLlama Q8_0 end-to-end 0.7 tok/s. Feature table
  (rci-hardware, AMD EPYC 9D25, 4 cores): avx2, fma,
  avx512f, avx512bw, avx512vl all **usable** (advertised ∧
  OS-usable via XCR0) — so the plan's condition for an
  AVX-512 GEMM variant was met. SVE stays out: no SVE
  hardware to test on.
- **Slice 2 — AVX2 F32 kernels** (`rci-kernels/src/avx2.rs`):
  `dot_avx2`, `rmsnorm_avx2`, `gemv_avx2`, `gemm_avx2`
  (8-wide F32, FMA accumulation, scalar tails, empty-input
  and `alpha`/`beta` semantics matching the scalar kernels;
  GEMM is a simple 8-column tiled loop, no M5 packing).
  Registry flipped to `available: cfg!(target_arch =
  "x86_64")` for `dot-avx2`, `gemm-avx2`, `rmsnorm-avx2`,
  plus a new `gemv-avx2` descriptor (`avx2`+`fma`,
  priority 10); all four dispatch methods wired. 12 new
  tests. 8 new `unsafe` blocks, each with the 6-point
  safety case.
- **Slice 3 — AVX2 quantized GEMV + model wiring**
  (`rci-quant/src/gemv.rs`, `rci-model/src/llama.rs`):
  `quantized_gemv_avx2` for Q8_0 — each 32-element block
  is dequantized straight into AVX2 registers (F16 scale
  → broadcast F32, 32 int8 → four 8-wide F32 lanes) and
  FMA-dotted with `x`; no row-sized F32 expansion beyond
  the existing scratch contract (the AVX2 path never
  writes `scratch`, but it is still validated). Dispatch
  uses `rci-kernels::FeatureSet`, detected once per
  process and cached in a `OnceLock` (detection reads
  `/proc`/`/sys` — too expensive per GEMV call), double-
  gated with `is_x86_feature_detected!` before the
  `#[target_feature]` call; new testable seam
  `quantized_gemv_with_features`, public `quantized_gemv`
  signature and errors unchanged. `rci-quant` now depends
  on `rci-kernels` (regular dependency, no cycle).
  `LlamaModel` stores a `Registry` + `FeatureSet`
  detected once at load; all three RMSNorm call sites go
  through registry dispatch, and `LlamaModel::dispatch_report()`
  exposes the selection report. Q4_0 stays scalar (nibble
  unpacking into AVX2 lanes did not fit cleanly; Q4_0 is
  not the M2 hot path). 6 new quant tests + 1 model
  dispatch test. 2 new `unsafe` blocks. No M2 assertion
  changes were needed: the bitwise prefill tests compare
  same-path runs, so they still pass unchanged.
- **Slice 4 — NEON kernels** (`rci-kernels/src/neon.rs`,
  `rci-quant/src/neon.rs`, `#[cfg(target_arch =
  "aarch64")]`): `dot_neon`, `rmsnorm_neon`, `gemv_neon`,
  `gemm_neon` (4-wide, FMA, scalar tails) and — landed,
  not a follow-up — NEON Q8_0 quantized GEMV
  (dequantize straight into NEON registers, block scale
  folded in with one vector FMA per block, no scratch).
  Registry flipped for `gemm-neon` / `dot-neon` plus new
  `gemv-neon` / `rmsnorm-neon` descriptors
  (`requires: &["neon"]`, priority 10), all
  `available: cfg!(target_arch = "aarch64")`. 18 new
  tests, of which 16 are `#[cfg(target_arch =
  "aarch64")]` and were compile-checked only on this VM
  (see limitations); the 2 host-runnable ones prove NEON
  is never selected off AArch64. 11 new `unsafe` blocks.
- **Slice 5 (coordinator) — AVX-512 GEMM wiring, MSRV,
  clippy fallout, benchmarks, report, commit:**
  `gemm_avx512` (16-wide, `_mm512_fmadd_ps`, scalar tails)
  was written by a worker as an unwired module + 3 tests;
  the coordinator wired it into `lib.rs`, flipped the
  `gemm-avx512` descriptor to `available: cfg!(target_arch
  = "x86_64")`, and added the `Avx512` arm to
  `Registry::gemm` (priority 20, so it outranks
  `gemm-avx2`'s 10 where usable). Three registry/avx2
  tests were updated to expect AVX-512 for GEMM on this
  machine. The unsafe inventory was reconciled by hand:
  the policy said 23 blocks but `grep -rn "unsafe {"`
  counts **24** — the NEON Q8_0 helper
  `i8x16_to_f32x4` body is a third block in
  `rci-quant/src/neon.rs` that Slice 3's count missed;
  the policy now says 24 and documents it.

## MSRV change (deliberate, recorded)

The `_mm512_*` intrinsics stabilized in Rust **1.89**,
but the workspace declared `rust-version = "1.85"`. The
workspace MSRV is now **1.89** (`Cargo.toml`). CI pins
toolchain 1.100.1, so no CI change was needed. A side
effect of the bump: clippy lints gated on the MSRV
(`collapsible_if`, `manual_is_multiple_of`,
`chunks_exact_to_as_chunks`) newly fired on pre-existing
code — 16 findings across `rci-tensor`, `rci-memory`,
`rci-core`, `rci-hardware`, `rci-gguf`, `rci-kernels`,
`rci-attention`, `rci-quant`, `rci-tokenizer`,
`rci-model`. All were fixed mechanically (let-chains,
`is_multiple_of`, `as_chunks::<N>()` in the quant
decoders — lengths are validated exact beforehand, so
behavior is unchanged), never by allowing the lint.
The full test suite passing afterwards corroborates
that the fixes are semantics-preserving.

## Selection report observed on this machine

AMD EPYC 9D25 (baseline run) / 9D64 (after runs — the
VM host varies; same 4-core EPYC class), avx2+fma+
avx512f/bw/vl usable. From `docs/benchmarks/m3-after-1.json`
and the dispatch tests:

```text
add: add-scalar (Scalar)
mul: mul-scalar (Scalar)
dot: dot-avx2 (Avx2)
gemm: gemm-avx512 (Avx512)
gemv: gemv-avx2 (Avx2)
rmsnorm: rmsnorm-avx2 (Avx2)
sigmoid: sigmoid-scalar (Scalar)
silu: silu-scalar (Scalar)
```

Dispatch/fallback tests: AVX2/AVX-512 selected on this
machine; scalar selected with an empty `FeatureSet`, with
avx2-only (dot/gemm/gemv stay scalar, rmsnorm selects
AVX2 since it needs only avx2), and with fma-only;
dispatched results equal direct-kernel results; NEON
never selectable off AArch64; AVX-512 falls back to
AVX2 when `avx512vl` is missing (registry test).

## Measured results (release, this machine)

Method: `rci-bench run --runs 20 --warmup 5`, single
thread, median per run; table reports median-of-medians
across 3 runs. Baseline is the Slice 1 median-of-medians
on HEAD `3abf213`; after is the same method on the M3
tree. Archived: `docs/benchmarks/m3-after-{1,2,3}.json`.

| workload | baseline (scalar) | M3 | speedup |
|----------|-------------------|-----|---------|
| GEMM 64³ | 0.248 ms | 0.031 ms (avx512) | 8.0× |
| GEMM 128³ | 2.552 ms | 0.246 ms (avx512) | 10.4× |
| GEMM 256³ | 26.16 ms / 1.28 GFLOP/s | 3.378 ms / 9.93 GFLOP/s (avx512) | 7.7× |
| GEMV 256² | 0.062 ms | 0.009 ms (avx2) | 6.9× |
| GEMV 1024² | 1.102 ms | 0.193 ms (avx2) | 5.7× |
| dot 1M | 1.085 ms | 0.268 ms (avx2) | 4.0× |
| RMSNorm 4096 | 0.009 ms | 0.008 ms (avx2) | 1.1× |
| add 1M | 1.351 ms | 2.044 ms (scalar) | 0.66× |

RMSNorm at 4096 elements is 8–9 µs — at the noise
floor; the 1.1× is not a real claim. `add` is still
scalar and its code is untouched: the 0.66× is VM noise
(Slice 1 already recorded ~2× spreads on this shared
host from contention alone), not an M3 regression. The
SIMD medians themselves were stable to a few percent
across the three runs.

End-to-end (TinyLlama Q8_0, prompt `"The capital of
France is"`, 16 tokens, release, two runs):

```text
prefill: 6 tokens in 5.99s (1.0 tok/s) / 2.34s (2.6 tok/s)
generated 16 tokens in 4.26s (3.8 tok/s) / 5.38s (3.0 tok/s)
completion tokens: [3681, 29892, 322, 372, 338, 278, 1556, 14938,
  681, 4272, 297, 278, 4234, 29889, 3681, 338]
completion:  Paris, and it is the most populous city in the country. Paris is
```

Generation is **3.0–3.8 tok/s, ~4–5× M2's 0.7 tok/s**;
prefill is noisy (1.0 vs 2.6 tok/s across the two runs)
and is reported as a range, not a single number. The
16-token completion is token-for-token identical to
M2's — SIMD changed accumulation order, not the answer.

## Exit criteria — demonstrated

- Every optimized kernel passes scalar-reference tests:
  differential tests vs scalar on random + hand-computed
  + tail + empty + model-shape inputs (2048/5632/32000/
  64), tolerance max abs diff ≤ 1e-4 relative to the
  scalar result's magnitude (`1e-4 * max(1.0, |scalar|)`).
- Baseline binaries run without advanced instructions:
  every `#[target_feature]` function is called only
  after runtime detection (`FeatureSet` / `is_x86_feature_detected!`
  / `is_aarch64_feature_detected!`), wrappers fall back
  to scalar when features are absent, and dispatch tests
  prove the fallback path.
- Runtime dispatch never selects an unavailable or
  OS-disabled feature: selection is over
  `rci-hardware` *usable* features only; the report
  above is the observed dispatch, not a build-flag
  inference.
- Performance results are reported per CPU and workload
  (tables above, machine + compiler recorded).

## Verification (all exit 0)

```bash
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo check --workspace --target aarch64-unknown-linux-gnu
cargo clippy --workspace --all-targets --target aarch64-unknown-linux-gnu -- -D warnings
cargo test --workspace            # 55 suites, 267 passed, 0 failed (was 243 in M2)
```

Only warnings are the pre-existing unused-dependency
warnings (workspace and per-crate), kept deliberately
since Sprint 01. New tests: 24 run on this host
(+12 AVX2 F32, +3 AVX-512 GEMM, +6 AVX2 Q8_0 GEMV,
+1 model dispatch, +2 NEON-not-selected-off-AArch64);
16 NEON tests are `#[cfg(target_arch = "aarch64")]`
and do not run on this host. Per-crate totals:
`rci-kernels` 35 (19 M2 + 12 avx2 + 3 avx512 + 1 neon
host test), `rci-quant` 21 (14 M2 + 7), `rci-model`
llama 19 (18 M2 + 1).

## Unsafe inventory

**24 `unsafe` blocks** (was 1 in M2), all inventoried
in `docs/UNSAFE_POLICY.md` with 6-point safety cases:
1 memmap2 `map` (M0), 8 AVX2 F32, 2 AVX2 Q8_0 GEMV,
8 NEON F32, 2 AVX-512 GEMM, 3 NEON Q8_0 GEMV. No new
external dependencies (only workspace-crate edges:
`rci-quant` → `rci-kernels`).

## Known limitations

- AArch64 is a cross-check only. `cargo check` and
  `cargo clippy` pass for `aarch64-unknown-linux-gnu`
  (the `aarch64-unknown-linux-gnu` rust-std target was
  installed during M3; `gcc-aarch64-linux-gnu` /
  `qemu-aarch64` are still not installed here), so no
  AArch64 test results are claimed — including the 16
  NEON differential tests, which are compile-checked
  only. NEON speed is unmeasured.
- No llama.cpp comparison: no llama.cpp pin exists yet
  (M5/M8 work).
- Q4_0 quantized GEMV stays scalar (AVX2 and NEON);
  F16 weights are still rejected at load (M2 limitation,
  unchanged).
- RMSNorm speedup is unmeasurable at the 4096-element
  size; prefill tok/s is noisy on this shared VM (see
  ranges above).
- The `add` workload's apparent slowdown is VM noise
  (scalar code untouched).
- `rci-attention` scalar attention is unchanged; only
  the kernels it calls gained SIMD. No batching, KV
  block allocator, or NUMA (M5/M6).

## Next

M4 — v0.5.0 Quantization (Q4_0/Q8_0 decoding and
compute, perplexity evaluation), using the M3 SIMD
paths as the compute layer. Open decisions still to
settle: llama.cpp pin, numeric tolerances (per-kernel
tolerances are set in this milestone's tests),
allocation limits, CI host / AArch64 native runner.

# M3 — v0.4.0 SIMD — plan

Status: in progress (2026-12-01). M2 / v0.3.0 First inference is
complete and pushed to GitHub as snapshot `f2dfa8f` (local commits
`f1ed083` + clippy fix `3abf213`, 52 suites / 243 tests). M1 / v0.2.0
is complete; Sprint 01 / M0 v0.1.0 is tagged locally
`v0.1.0-foundation` (`f487b30`).

Sources: `docs/planning/ROADMAP.md` (M3), `docs/planning/IMPLEMENTATION_SPEC.md`,
`docs/M2_PLAN.md`, `docs/M2_REPORT.md`, `docs/UNSAFE_POLICY.md`.

## Decisions (already made, James, 2026-12-01)

- First model: **TinyLlama-1.1B-Chat-v1.0, GGUF Q8_0** — file
  `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, 1.17 GB, already on
  disk. Do NOT re-download it, do NOT commit it.
- License: **Apache-2.0** for engine code and model weights.
- Still open (do not settle in M3 unless a slice needs it):
  llama.cpp pin, numeric tolerances (per-kernel tolerances are
  set in this plan, see below), allocation limits, CI host /
  AArch64 native runner.

## Hard constraints

- **Scalar reference is the correctness oracle.** Every SIMD
  kernel is checked against the scalar reference in
  `rci-kernels` / `rci-quant` on random and hand-computed
  inputs, including non-multiple-of-lane-width tails, empty
  inputs, and the exact shapes the model uses (hidden 2048,
  FF 5632, vocab 32000, head dim 64). Tolerances (recorded
  per kernel in tests): F32 dot/gemv/gemm/rmsnorm — max abs
  diff ≤ 1e-4 relative to the scalar result's magnitude
  (accumulation reordering only); Q8_0 GEMV — same tolerance
  vs the scalar quantized GEMV (dequantized values are exact,
  only the dot order changes). No kernel lands without its
  differential test.
- **Never claim an ISA/kernel ran unless runtime dispatch
  confirms it.** Dispatch goes through `rci-kernels::Registry`
  / `FeatureSet::detect()` (built from `rci-hardware`
  usable features, i.e. advertised ∧ OS-usable). The
  selection report is recorded in the report and printed by
  the benchmark/example runs. Baseline binaries run without
  advanced instructions: every `#[target_feature]` function
  is called only after its feature was detected, and the
  scalar fallback always works.
- **No new unsafe without justification** in
  `docs/UNSAFE_POLICY.md`, with the 6-point safety case at
  each block (pointer validity, bounds, alignment, aliasing,
  feature preconditions, thread-safety). SIMD intrinsics need
  `unsafe`; keep each `unsafe` block small and audited, and
  keep the inventory exact (currently exactly one: memmap2
  `map` in `rci-memory`).
- **Stable Rust only** — `std::arch` intrinsics and
  `#[target_feature]`; no nightly features.
- **No new external dependencies** unless needed; record any
  added in the report.
- **NEON must compile for AArch64** even though this VM cannot
  run it natively. Gate it correctly (`#[cfg(target_arch =
  "aarch64")]`); do NOT claim AArch64 runtime results that
  were not measured. AArch64 is a cross-check only here.
- **Memory:** weights stay memory-mapped; no full-model F32
  expansion. SIMD scratch is bounded (one row / one tile).
- Do NOT push to GitHub, do NOT touch tag
  `v0.1.0-foundation`, do NOT rewrite history. One local
  commit at the end, authored
  `jacxishipping <jacxishipping@gmail.com>`.

## Baselines (scalar, release, this machine — AMD EPYC 9D25, 4 cores)

Recorded Sprint 01 / M2: GEMM 256³ 26.8 ms / 1.25 GFLOP/s,
GEMV 1024² 1.10 ms, dot 1M 1.08 ms, RMSNorm 4096 0.009 ms.
M2 end-to-end: TinyLlama Q8_0, ~0.7 tok/s (prefill 6 tokens
in ~8.6–8.9 s, generation ~0.7 tok/s). Slice 1 re-measures
all of these on the current tree before any SIMD lands, so
before/after is apples-to-apples.

## Slices (dependency order)

### Slice 1 — Baseline + machine capability (no kernel code)
- Run `rci-bench` kernel benchmarks (release) and the
  tinyllama example (release, prompt `"The capital of France
  is"`, 16 tokens) on the current tree; record numbers in
  `docs/M3_BASELINE.md` (or the report).
- Detect the real feature set on this machine
  (`hardware-report` example / `FeatureSet::detect()`):
  record avx2, fma, avx512f/bw/vl, and whether the OS
  enables them (XCR0 / `rci-hardware` usable vs advertised).
  The AVX-512 decision lives here: implement an AVX-512 GEMM
  variant only if avx512f+bw+vl are *usable* on this machine;
  otherwise keep the `gemm-avx512` descriptor
  `available: false` and record why. SVE is out of scope —
  no SVE hardware is available to test on, descriptor stays
  unavailable.
- Exit: baseline numbers + feature table recorded; no code
  changed except docs.

### Slice 2 — AVX2 F32 kernels (rci-kernels)
- New module(s) under `crates/rci-kernels/src/` (e.g.
  `x86.rs` / `avx2.rs`), `#[cfg(target_arch = "x86_64")]`,
  `#[target_feature(enable = "avx2,fma")]` where FMA is used:
  `dot_avx2`, `rmsnorm_avx2`, `gemv_avx2`, `gemm_avx2`.
  8-wide F32 lanes, FMA accumulation, scalar tail handling.
  GEMM: keep the scalar loop order's semantics (`C = alpha*A*B
  + beta*C`) with a simple blocked/tiled inner loop sufficient
  to beat scalar clearly; do not attempt a full M5-grade
  packing here.
- Flip the registry descriptors to `available: true` for
  `dot-avx2`, `rmsnorm-avx2`, `gemm-avx2` (and add a
  `gemv-avx2` descriptor if the registry gains one — the
  current registry has no Gemv optimized descriptor, so add
  it with `requires: &["avx2", "fma"]`, priority 10).
  Wire `Registry::dot/gemm/gemv/rmsnorm` to call the AVX2
  implementations when selected, scalar otherwise; a selected
  AVX2 candidate with no implementation must never return
  `Unavailable` for a feature set that selected it.
- Verification: differential tests vs scalar (random +
  hand-computed + tails + empty + model shapes 2048/5632/
  32000/64); dispatch tests — AVX2 selected on this machine
  (record the selection report), scalar selected when the
  feature set lacks avx2/fma (simulated `FeatureSet`), and
  the dispatched result equals the direct AVX2 result.
- Exit: F32 dot/rmsnorm/gemv/gemm run AVX2 on this machine
  via dispatch, scalar fallback proven.

### Slice 3 — AVX2 quantized GEMV (rci-quant) + model wiring
- `quantized_gemv_avx2` for Q8_0 (priority — the M2 hot
  path): per output row, dequantize each 32-element block
  (F16 scale → F32, 32 int8 → 32 F32) straight into AVX2
  registers and FMA-dot with `x`; no row-sized F32 scratch
  expansion beyond the existing scratch contract. Q4_0 AVX2
  if it fits cleanly in the slice, otherwise Q4_0 stays
  scalar with a documented note — do not half-land it.
- Dispatch inside `rci-quant` (via `rci-kernels::FeatureSet`
  detection or an equivalent `is_x86_feature_detected!`
  check — reuse one mechanism, do not invent a second
  feature-detection path): AVX2 when avx2+fma are usable,
  scalar otherwise. The public `quantized_gemv` keeps its
  signature and error behavior.
- Wire into `rci-model` (`llama.rs`): the forward pass calls
  `quantized_gemv` (already the case) so the AVX2 path is
  exercised end-to-end; RMSNorm calls go through the
  registry-dispatched path where that does not distort the
  model API — if registry wiring is awkward inside
  `rci-model`, call the AVX2 rmsnorm directly behind a
  feature check and record the decision. **Note:** SIMD
  changes accumulation order, so M2's bitwise-identical
  prefill assertions may need to become tolerance-based
  (≤1e-4 relative); expected-token checks (argmax 3681 for
  `"The capital of France is"`, coherent completion) must
  still pass. Record any changed assertion and why.
- Verification: Q8_0 GEMV differential vs scalar quantized
  GEMV (random + model shapes: rows 2048/5632/32000,
  cols 2048/5632); dispatch test (AVX2 selected on this
  machine, scalar when features absent); end-to-end
  tinyllama example still produces the same completion
  tokens.
- Exit: the M2 inference path runs Q8_0 GEMV via AVX2 on
  this machine.

### Slice 4 — NEON kernels (AArch64, compile-gated)
- New module(s) under `crates/rci-kernels/src/` (e.g.
  `neon.rs`), `#[cfg(target_arch = "aarch64")]`:
  `dot_neon`, `rmsnorm_neon`, `gemv_neon`, `gemm_neon`,
  and a NEON Q8_0 quantized GEMV in `rci-quant` if it fits
  (otherwise record it as the M4-adjacent follow-up, with
  the F32 NEON kernels still landing).
- Flip `gemm-neon` / `dot-neon` descriptors to
  `available: true` (add `gemv-neon` / `rmsnorm-neon`
  descriptors as needed, `requires: &["neon"]`, priority 10);
  wire `Registry::dot/gemm/gemv/rmsnorm` NEON arms behind
  `#[cfg(target_arch = "aarch64")]` so the x86_64 build is
  unaffected.
- Verification: differential tests vs scalar (same shapes as
  slice 2) — these tests compile and are *run* only where
  AArch64 runs; on this VM they are compile-checked via
  `cargo check --workspace --target
  aarch64-unknown-linux-gnu` and must not be claimed as run.
  Add a test that the NEON candidates are *not* selectable
  on an x86_64 build (they are not in the x86_64 registry
  path) and vice versa where expressible.
- Exit: NEON kernels exist, are registry-dispatched on
  AArch64, and cross-compile cleanly.

### Slice 5 — Benchmarks + end-to-end measurement + report + commit
- Re-run `rci-bench` kernel benchmarks (release) and the
  tinyllama example (release, same prompt/tokens as slice 1);
  record before/after per kernel and end-to-end tok/s in
  `docs/M3_REPORT.md`. Report the registry selection report
  observed on this machine. No speedup may be claimed that
  was not measured; if a kernel is slower than scalar, say
  so and say whether it stays (correctness first) or is
  reverted.
- Full workspace verification (below), `docs/M3_REPORT.md`
  (what was built, per-kernel tolerances and test counts,
  measured speedups, which ISAs were exercised on this
  machine vs only cross-checked, unsafe inventory, known
  limitations), single local commit `M3: SIMD (v0.4.0)`.

## Dependency direction

```
rci-hardware (usable features, done)
  rci-kernels (scalar oracle + avx2/neon modules + registry dispatch)
  rci-quant   (scalar + avx2/neon quantized GEMV; deps: rci-tensor, half, rci-kernels for dispatch)
  rci-attention (unchanged unless its scalar attention benefits — out of scope; M5)
  rci-model   (wiring only: quantized_gemv + rmsnorm dispatch; no new model math)
  rci-bench   (kernel benchmark suite gains the new kernels)
```

## Verification (after every slice, all must exit 0)

```bash
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace --target aarch64-unknown-linux-gnu
```

AArch64 is a cross-check only — `gcc-aarch64` / qemu may not
be installed in this VM; if AArch64 tests cannot run, say
only that the cross-check passed and do NOT claim AArch64
test results. No slice lands with a failing check. If a
slice cannot be completed cleanly, stop at the last verified
boundary and report what is done and what is next.

## Out of scope for M3 (do not start)

AVX-512 beyond one GEMM variant if the machine supports it
(SVE: not at all), fused quantized GEMM / perplexity (M4),
prefill optimisation / tiled attention (M5), KV block
allocator / batching / NUMA (M6), extra architectures (M7),
llama.cpp benchmark comparison (M5/M8), stable API (M9).
`rci-attention` scalar attention stays scalar; only the
kernels it calls (dot/rmsnorm) gain SIMD.

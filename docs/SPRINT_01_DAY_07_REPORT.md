# Sprint 01 — Day 7 Report

Date: 2026-12-01
Scope: Kernel registry (`rci-kernels`, Sprint 01 Day 7)
Status: **Done.**

## What was done

Implemented the kernel registry in `rci-kernels`
(`src/registry.rs`).

- `KernelOp` — the 8 dispatchable operations (add, mul,
  dot, gemm, gemv, rmsnorm, sigmoid, silu).
- `KernelCandidate` — descriptor plus the facts that
  decide selection: `backend`, `requires` (CPU features),
  `priority`, and `available` (whether the implementation
  is linked into this build).
- `FeatureSet` — the usable features on a machine, from
  `rci-hardware` (`discover().usable_features()`), or
  built by hand in tests to simulate a machine that lacks
  a feature. It owns its strings: feature names from
  hardware discovery borrow from a temporary and cannot
  be `&'static str`.
- `Registry::select` — highest-priority eligible and
  available candidate; ties break by registration order
  (first wins), so selection is deterministic and a pure
  function of operation, features and registry.
- `Registry::select_or_scalar` — the scalar candidate is
  always eligible (no requirements) and always available,
  so dispatch can never fail for lack of a kernel.
- `Registry::report` — diagnostic `SelectionReport` for
  every operation: what was selected, and every other
  candidate's reason for not being selected
  (`missing features: …` or `implementation not in this
  build`). Rendered by `to_text()`; `kernel-report`
  example prints it for this machine.
- Dispatch methods `dot`, `gemm`, `gemv`, `rmsnorm` run
  the selected candidate's implementation. Today only
  scalar exists, so they run scalar; a selected
  non-scalar candidate without an implementation returns
  `KernelError::Unavailable` — a path selection prevents
  for the default registry.

The default registry registers scalar implementations for
all 8 operations, plus descriptors for optimized
candidates (gemm-avx512, gemm-avx2, gemm-neon,
dot-avx2, dot-neon, rmsnorm-avx2) with `available: false`.
They can never be selected, even on a machine with the
features. M3–M5 flip them to available as the code lands.
Nothing here claims an optimized kernel ran unless the
selected candidate says so.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-kernels` | Pass — 9 kernel + 4 property + 6 registry = 19 |
| `cargo test --workspace` | Pass — 36 suites, 78 tests, no failures |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-kernels --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |
| `kernel-report` on this machine | Pass — every op selects scalar; AVX2/AVX-512/NEON listed as not in this build |

## Tests (`tests/registry.rs`)

- Scalar is always selected with no features, for all 8 ops.
- Ineligible optimized candidates are never selected:
  with no features, and with *every* feature (they are
  not in this build) — the report states the reason.
- Missing features: a hand-registered available AVX2
  dot candidate is not selected when `fma` is missing
  (reason: `missing features: fma`), and wins when both
  features are present.
- Selection is deterministic (same inputs, same result)
  and ties break by registration order.
- Dispatch runs the scalar implementation and returns
  the Day 4 fixtures (dot 32, GEMM [[58,64],[139,154]],
  GEMV [-2,-2], RMSNorm first value ≈ 0.3651).
- On this machine, `FeatureSet::detect()` sees AVX2 but
  still selects scalar for every op.

## Issues found and fixed during verification

1. **Serde cannot derive on `&'static str` fields.**
   `KernelCandidate`/`SelectionEntry`/`SelectionReport`
   lost their serde derives (they are not serialized;
   only the `KernelOp`/`KernelBackend` enums keep them).
2. **`FeatureSet` could not hold `&'static str`.**
   Hardware discovery returns names borrowed from a
   temporary `HardwareInfo`. The set now owns `String`s.
3. **`Iterator::max_by_key` returns the *last* maximum
   on ties.** Selection now uses an explicit loop with a
   strictly-greater comparison, so the first candidate
   wins ties as documented.
4. **Clippy `too_many_arguments`** on the registry's
   `gemm`/`gemv` dispatch methods. Arguments are now
   grouped in `GemmCall`/`GemvCall` structs — the same
   fix as Day 4's `GemmDims`, and a better call-site
   shape.
5. **Three failed script edits.** Batch string
   replacements of `use` blocks did not match the
   formatted text, so the `GemmCall`/`GemvCall` imports
   and export landed one step late. Fixed directly and
   verified with `grep` after each edit. Lesson: verify
   every scripted edit instead of assuming it applied.

## Known limitations

- Only scalar implementations exist; every optimized
  candidate is a descriptor, not code.
- Dispatch methods exist for dot/gemm/gemv/rmsnorm only;
  add/mul/sigmoid/silu dispatch through the registry's
  selection/report, not through a `run` method yet.
- No benchmark-driven selection: priority is static
  until M3 measures real kernels.

## Next step

Day 8 — Benchmark harness (`rci-bench`): Criterion
microbenchmarks for the scalar kernels, with the
prefill/generation reporting shape from the benchmark
protocol.

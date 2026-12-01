# Sprint 01 — Day 8 Report

Date: 2026-12-01
Scope: Benchmark harness (`rci-bench`, Sprint 01 Day 8)
Status: **Done.**

## What was done

Implemented the benchmark harness in `rci-bench`.

- `build.rs` — captures the compiler (`rustc --version`),
  git commit and build flags at build time, so every
  report records the environment it was measured in.
  Git commit is `"unknown"` here: Sprint 01 still has no
  git repository, and the report says so honestly.
- `src/environment.rs` — `EngineInfo` (name, version,
  commit, compiler, build flags) and `EnvironmentInfo`
  (CPU model, cores, sockets, OS, kernel, memory, usable
  features) from `rci-hardware`.
- `src/report.rs` — JSON report schema v1, following
  benchmark protocol §10 adapted to microbenchmarks:
  workload name and shape, elements/bytes, threads,
  selected kernel (from the registry, i.e. the kernel
  that actually ran), warm-up and measured run counts,
  median/min/max/mean/stddev latency, throughput and its
  unit, correctness status, and an output checksum.
  Median is the reported latency; best-of-many is never
  reported as typical.
- `src/run.rs` — repeatable runner: deterministic
  fixed-seed data, warm-up runs, measured runs, and an
  independent correctness check per workload (sampled
  output elements against a hand-computed dot, RMSNorm
  output mean-square ≈ 1). Workloads: GEMM 64/128/256,
  GEMV 256/1024, dot 1M, RMSNorm 4096, add 1M.
- `src/main.rs` — `rci-bench run` (repeatable CLI entry
  point; `--workload`, `--warmup`, `--runs`, `--output`)
  and `rci-bench env`.
- `benches/kernels.rs` — Criterion microbenchmarks for
  the same kernels (20 samples, 3 s per benchmark —
  deliberately small foundation defaults so `cargo bench`
  stays quick; raise them for a real campaign).

## Baseline numbers (release, this machine, 2026-12-01)

Scalar reference, median of 5 measured runs, `rci-bench run`:

| Workload | Median | Throughput |
|---|---|---|
| GEMM 64³ | 0.219 ms | 2.40 GFLOP/s |
| GEMM 128³ | 2.49 ms | 1.68 GFLOP/s |
| GEMM 256³ | 26.8 ms | 1.25 GFLOP/s |
| GEMV 256² | 0.062 ms | 2.11 GFLOP/s |
| GEMV 1024² | 1.10 ms | 1.91 GFLOP/s |
| dot 1M | 1.08 ms | 1.86 GFLOP/s |
| RMSNorm 4096 | 0.009 ms | 455 Melem/s |
| add 1M | 1.35 ms | 739 Melem/s |

All correctness checks passed. These are the scalar
baseline optimized kernels are compared against in
M3–M5 — not a claim about the engine, which does not
run models yet.

Criterion (`cargo bench`, same machine) agrees in
magnitude: GEMM 256³ ≈ 34 ms, dot 1M ≈ 1.08 ms,
GEMV 1024² ≈ 1.19 ms.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-bench` | Pass — 3 tests |
| `cargo test --workspace` | Pass — 38 suites, no failures |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-bench --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |
| `rci-bench run --release` | Pass — JSON report written, all workloads `pass` |
| `cargo bench -p rci-bench --bench kernels` | Pass — all benchmarks completed |

## Tests

- Median (odd/even/empty) and mean/stddev against
  known values.
- A dot-only run produces a valid report: schema
  version, engine/compiler fields, environment cores,
  shape, run counts, `dot-scalar` as selected kernel,
  median and throughput > 0, correctness `pass`, and a
  JSON round-trip that equals the original report.
- An unknown workload name produces an empty report
  rather than an error.

## Issues found and fixed during verification

1. **Partial move in `environment_info`.** Moving
   `info.model_name` out of `HardwareInfo` and then
   calling `info.usable_features()` does not compile.
   The usable features are now collected into a local
   before the struct literal moves the fields.
2. **`cargo bench --release` is not a valid flag.**
   `cargo bench` already builds benches in the release
   profile; the flag was dropped.

## Known limitations

- Single-threaded only; `--threads` is recorded, not
  used. No prefill/generation measurement yet — there is
  no model execution path in Sprint 01 (M2).
- Criterion defaults (20 samples, 3 s) are for quick
  development runs, not publication-grade measurement.
- `rci-core` remains an unused dependency of `rci-bench`
  (skeleton crate, same as the other Day 1 placeholders);
  it clears when `rci-core` gains its public API.

## Next step

Day 9 — Integration and portability: full workspace
tests, parser fuzz/property tests, x86-64 native tests,
AArch64 native tests or a recorded blocked hardware
dependency, unsafe-code and dependency-tree review,
fix integration failures.

# Rust CPU Inference Engine

Native Rust library for CPU-only LLM inference on Linux x86-64 and AArch64.
GGUF first. Primary objective: prompt-processing (prefill) throughput.
GPU is out of scope for the initial project.

**Status: Sprint 01 complete — `v0.1.0-foundation`.**
Foundation only: hardware discovery, tensor metadata, scalar kernel
reference, GGUF parser, memory primitives, kernel registry, benchmark
harness. **No end-to-end inference yet.** No model loading beyond
parsing GGUF headers, no optimized kernels, no performance claims
against llama.cpp. See `docs/planning/` for the full planning pack
and `docs/SPRINT_01_REPORT.md` for the sprint review.

## Quick start

```bash
cargo check --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Toolchain is pinned in `rust-toolchain.toml` (Rust 1.100.1, verified
2026-12-01). Minimum supported Rust version declared in `Cargo.toml`
is 1.85, per the Implementation Spec. Edition 2024.

## Benchmarks

```bash
# Repeatable JSON report (release build, median of 10 runs)
cargo run --release -p rci-bench -- run --output docs/benchmarks/baseline.json
# Criterion microbenchmarks
cargo bench -p rci-bench --bench kernels
```

The scalar baseline on the Day 1 machine (AMD EPYC 9D25, 4 vCPUs,
release): GEMM 256³ 26.8 ms / 1.25 GFLOP/s, GEMV 1024² 1.10 ms,
dot 1M 1.08 ms. See `docs/benchmarks/baseline.json` and
`docs/SPRINT_01_DAY_08_REPORT.md`. Every report records the engine,
compiler, build flags, CPU/OS and the kernel the registry actually
selected — never infer a kernel from build flags alone.

## AArch64

Cross-checks run on any machine:

```bash
cargo check --workspace --target aarch64-unknown-linux-gnu
cargo clippy --workspace --target aarch64-unknown-linux-gnu --all-targets -- -D warnings
```

Running the AArch64 tests needs the cross toolchain and qemu
(`sudo apt-get install gcc-aarch64-linux-gnu qemu-user` on Ubuntu);
`.cargo/config.toml` already points the linker and runner at them:

```bash
cargo test --workspace --target aarch64-unknown-linux-gnu
```

AArch64 tests run under qemu emulation — correctness only, never
present emulated results as native ARM results. Native AArch64
hardware testing is still unavailable; see `docs/PORTABILITY.md`.

## Layout

13 crates under `crates/`, per `docs/planning/IMPLEMENTATION_SPEC.md`:

| Crate | Sprint 01 state |
|---|---|
| `rci-hardware` | Implemented: CPUID/HWCAP detection, Linux topology, JSON report |
| `rci-tensor` | Implemented: dtypes, shapes, descriptors, views, owned tensors |
| `rci-kernels` | Implemented: scalar reference kernels + registry (optimized candidates are descriptors only) |
| `rci-gguf` | Implemented: GGUF v2/v3 parser with bounds validation |
| `rci-memory` | Implemented: mmap, aligned buffers, workspace, arena prototype, admission |
| `rci-bench` | Implemented: Criterion benches, JSON report, `rci-bench run` CLI |
| `rci-core`, `rci-runtime`, `rci-model`, `rci-quant`, `rci-scheduler`, `rci-attention`, `rci-tokenizer` | Skeletons — land in later milestones |

Approved external versions live in the root `Cargo.toml`
`[workspace.dependencies]`. Skeleton crates still declare
dependencies they do not use yet, so `cargo check` emits
unused-dependency warnings (exit code is still 0). Those warnings
clear as real code lands in each crate; do not silence them, or
they will stop catching genuinely dead dependencies later.

## Project rules

1. Never claim a kernel, instruction set or acceleration path was used
   unless runtime dispatch confirms it.
2. Keep a correct scalar implementation as the reference for every
   optimized operation.
3. Do not silently reinterpret unsupported GGUF tensor types or model
   architectures.
4. Benchmark against an optimized, pinned llama.cpp build using
   equivalent inputs and settings.
5. Report prefill and generation separately.
6. Treat model files as untrusted input and validate all offsets,
   lengths and arithmetic.
7. Do not claim support for a model architecture until its complete
   execution path passes integration tests.
8. Keep the core inference library independent of HTTP servers, Python
   and mandatory C++ inference runtimes.

## Open decisions (deferred from the kickoff audit, not silently settled)

- **License:** `Cargo.toml` uses Apache-2.0 from the Implementation
  Spec, but the Decisions doc lists the license as an open question.
  Confirm Apache-2.0 before publishing.
- **First model:** no exact GGUF model/checkpoint is named yet.
  Required before v0.3.0, not before Sprint 01.
- **CI host / repo host:** GitHub Actions is used in
  `.github/workflows/ci.yml` as the default. Confirm or replace it
  when the repository is published; the `v0.1.0-foundation` tag
  currently exists only in the local repository, with no remote.
- **AArch64 native runner:** none available. Emulated tests run
  under qemu (see above). See `docs/PORTABILITY.md`.
- **serde_json float parsing:** 1.0.154 is off by 1 ULP when parsing
  some decimals it serialized itself. Benchmark reports compare
  floats with tolerance; see `docs/SPRINT_01_DAY_09_REPORT.md`.

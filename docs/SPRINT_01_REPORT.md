# Sprint 01 Report — Foundation

Date: 2026-12-01
Tag: **`v0.1.0-foundation`** → `f487b30961f50dc4a4b0016b451cd87f50d60788`
Status: **Complete.** All 10 days delivered, all acceptance
criteria met. No end-to-end inference — that was never the
sprint's promise.

## What Sprint 01 built

A native Rust workspace (13 crates, edition 2024, MSRV 1.85)
for CPU-only LLM inference on Linux x86-64 + AArch64, GGUF
first, with the foundation every later milestone stands on:

| Day | Deliverable | Tests |
|---|---|---|
| 1 | Workspace, toolchain, CI skeleton, planning docs | 0 (skeletons) |
| 2 | `rci-hardware`: CPUID/HWCAP detection, Linux topology, JSON report | 16 |
| 3 | `rci-tensor`: dtypes, shapes, descriptors, views, owned tensors | 23 |
| 4 | `rci-kernels`: scalar reference (elementwise, dot, GEMM/GEMV, RMSNorm) | 13 |
| 5 | `rci-gguf`: GGUF v2/v3 parser, bounds validation | 12 |
| 6 | `rci-memory`: mmap, aligned buffers, workspace, arena, admission | 8 |
| 7 | `rci-kernels`: registry with deterministic dispatch, scalar always available | 6 (+13 kernel, +4 property) |
| 8 | `rci-bench`: Criterion benches, JSON report schema v1, `rci-bench run` CLI | 4 |
| 9 | Integration: 3 failures fixed, AArch64 under qemu, unsafe audit, dep review | — |
| 10 | Review, README rewrite, baseline, clean-checkout verification, git tag | — |

Final counts: **82 tests on x86-64** (debug and release),
**80 on AArch64 under qemu** (two tests are x86-only by
design). 38 test suites, zero failures. `cargo fmt`,
`cargo check`, `cargo clippy -D warnings` pass on both
targets.

## Scalar baseline (release, AMD EPYC 9D25, 4 vCPUs)

Recorded in `docs/benchmarks/baseline.json`:

- GEMM 256³: 26.9 ms / 1.25 GFLOP/s
- GEMV 1024²: 1.10 ms / 1.91 GFLOP/s
- dot 1M: 1.07 ms / 1.88 GFLOP/s
- add 1M: 1.35 ms / 0.74 Gelem/s
- RMSNorm 4096: 0.009 ms

This is the baseline optimized kernels are measured
against in M3–M5. It is not an engine result: nothing
runs a model yet.

## Rules the sprint held

- Scalar reference is the correctness oracle for every
  optimized kernel; optimized candidates exist only as
  descriptors (`available: false`) and can never be
  selected until implemented.
- No kernel/ISA is ever claimed from build flags — the
  registry records the kernel that actually ran.
- GGUF files are treated as untrusted: every offset,
  length and count is validated before allocation.
- One `unsafe` block in the whole workspace (the memmap2
  `map` call), with its safety case recorded in
  `docs/UNSAFE_POLICY.md`.
- Nothing is marked passed that was not run: AArch64
  results are labelled emulated, never native.

## What did not go as planned (and what changed)

1. **AArch64 was "blocked", then wasn't.** The blocker
   was the toolchain, not the code: no cross linker, no
   ARM sysroot, no runner. Installing
   `gcc-aarch64-linux-gnu` + `qemu-user` and wiring them
   into `.cargo/config.toml` turned a blocked item into
   80 passing tests under emulation. Native ARM hardware
   is still the open item — emulation proves correctness,
   not performance.
2. **Integration day found real bugs.** Day 9's sweep
   caught a serde_json 1-ULP round-trip error (test now
   uses tolerance), a non-deterministic hardware test
   (free memory moves), and an x86-only registry test.
   The sprint's "fix integration failures" day earned
   its place.
3. **The build script went stale.** `build.rs` recorded
   the git commit but never declared `.git/HEAD` as an
   input, so cargo never re-ran it. Fixed on Day 10;
   a fresh clone now records the tag commit correctly.
4. **`/tmp` is a 512 MiB tmpfs.** It filled during the
   clean-checkout test. Scratch checkouts live under
   `~/workspace` now.

## Known limitations

- No end-to-end inference, no model execution path, no
  tokenizer, no scheduler, no attention, no quantization
  beyond type metadata. Seven crates are still skeletons.
- No optimized kernels: AVX2/AVX-512/NEON/SVE are
  detected, never executed.
- No llama.cpp comparison, no prefill/generation numbers.
- No git remote; CI has never run (the GitHub Actions
  file is a default, unconfirmed).
- AArch64 native hardware testing unavailable.
- Open decisions from the kickoff audit, still open:
  license (Apache-2.0 in Cargo.toml vs "open" in the
  Decisions doc), first exact GGUF model/checkpoint,
  GGUF version and tokenizer type for models, llama.cpp
  pinned commit, numeric tolerances, allocation limits,
  minimum Linux kernel/distro.
- serde_json 1.0.154 float parsing is off by 1 ULP on
  some round-trips (benchmark tests use tolerance).
- Admission overhead (64 MiB) is a planning estimate to
  calibrate in M2. Arena is a prototype (no per-item
  free, no NUMA).

## Next sprint (M2, per roadmap)

Model loading and first execution: `rci-model`,
`rci-tokenizer`, `rci-runtime` come alive, first GGUF
model runs end to end, admission limits calibrated.
Blocked on James's decisions first: the exact first
model/checkpoint and the license.

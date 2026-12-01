# Sprint 01 — Day 1 Report

Date: 2026-12-01
Scope: Repository and CI (Sprint 01 Day 1, `docs/planning/SPRINT_01.md`)
Status: **Done, with the known limitations below. No inference yet.**

## What was done

- Installed Rust via rustup: **1.100.1 stable (2026-11-27)**,
  `rustc 1.100.1`, `cargo 1.100.1`, with rustfmt and clippy.
  Pinned in `rust-toolchain.toml`. Declared MSRV remains 1.85
  (Implementation Spec), edition 2024.
- Initialised the Cargo workspace at `rust-cpu-inference/` with all
  13 crates from the Implementation Spec: rci-core, rci-runtime,
  rci-tensor, rci-model, rci-gguf, rci-kernels, rci-quant, rci-memory,
  rci-hardware, rci-scheduler, rci-attention, rci-tokenizer,
  rci-bench. Each has a minimal `lib.rs` skeleton only.
- Root `Cargo.toml` follows Implementation Spec §2 (resolver 2,
  workspace dependencies, release profile with thin LTO,
  `codegen-units = 1`).
- Added `rustfmt.toml` (edition 2024, max_width 100),
  `.cargo/config.toml`, `.gitignore` (`/target` only, so
  `Cargo.lock` is committed), `README.md`, `CONTRIBUTING.md`,
  `docs/UNSAFE_POLICY.md`, `docs/PORTABILITY.md`.
- Copied the 9-document planning pack to `docs/planning/`.
- Added GitHub Actions CI (`.github/workflows/ci.yml`):
  Linux x86-64 job (fmt, clippy `-D warnings`, check, test) and
  Linux AArch64 cross-check job. CI itself has not run yet — no
  repository / remote exists on this machine. The CI file is the
  Day 1 deliverable; first CI run happens when the repo is created.

## Verification (this machine, 2026-12-01)

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass (exit 0) |
| `cargo check --workspace` | Pass (exit 0) |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass (exit 0) |
| `cargo test --workspace` | Pass (exit 0; 0 tests — skeleton, as expected) |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass (exit 0; buildability only) |

Machine: AMD EPYC 9D25, 4 vCPUs, 1 NUMA node, 7.7 GB RAM.
AArch64 std target is installed locally (`rustup target list`
shows `aarch64-unknown-linux-gnu`).

## Dependency versions resolved and pinned in Cargo.lock

thiserror 2.0.21, serde 1.0.229, serde_json (via lock), half 2.7.1,
bytemuck 1.25.2, memmap2 0.9.12, raw-cpuid 11.6.0, clap 4.6.10,
parking_lot 0.12.5, crossbeam-channel 0.5.17, libc 0.2.191.
`anyhow`, `tracing`, `tracing-subscriber`, `rayon` are declared in
`[workspace.dependencies]` but not yet adopted by any crate, so
they are not in `Cargo.lock` yet; they will be pinned on first use.

## Known limitations / deviations

1. **Unused-dependency warnings.** Skeleton code does not yet use
   its declared dependencies, so `cargo check` emits
   unused-dependency warnings (exit code still 0). This was a
   deliberate trade-off to keep the spec's dependency list and a
   meaningful `Cargo.lock` at init. The warnings clear as Days 2–7
   land real code. Do not silence them.
2. **First `cargo fmt --check` failed, then passed.** The first
   invocation triggered a rustup toolchain/target sync that
   collided with a concurrent `rustup target add aarch64` run
   (two rustup processes updating the same toolchain). Killed the
   duplicate, and all later runs are clean. Lesson recorded here:
   run rustup operations sequentially, never concurrently.
3. **CI has not executed.** No git remote / repo host exists yet.
   GitHub Actions is the default in the CI file; confirm or replace
   it when the repository is created. AArch64 native tests remain
   blocked (no ARM64 host here) — cross-check only, never marked
   passed.
4. **License still open.** `Cargo.toml` uses Apache-2.0 from the
   Implementation Spec; the Decisions doc lists the license as an
   open question. Confirm before publishing.
5. **No git repository initialised yet.** `git` was not run on
   Day 1; initialise and push when the repo host is confirmed.

## Next step

Day 2 — Hardware discovery (`rci-hardware`): architecture, x86 CPU
identity/features, ARM feature detection via platform-correct
methods, core counts, Linux memory/NUMA topology, distinguishing
advertised vs OS-usable vs compiled features.

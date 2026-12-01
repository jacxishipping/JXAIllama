# Portability

## Targets

- Linux x86-64 — native build and test on the Day 1 machine.
- Linux AArch64 — cross-compiled check in CI. Native test is
  **blocked / not available** on the Day 1 machine (AMD EPYC x86-64
  VM, no ARM64 host).

## AArch64 status (Sprint 01, Day 9 — updated)

- `rust-toolchain.toml` includes the
  `aarch64-unknown-linux-gnu` target, so `cargo check --workspace
  --target aarch64-unknown-linux-gnu` runs locally and in CI.
- **Emulated AArch64 tests now run on this machine** (Day 9):
  `.cargo/config.toml` sets the cross linker to
  `aarch64-linux-gnu-gcc` (package `gcc-aarch64-linux-gnu`)
  and the runner to `qemu-aarch64 -L /usr/aarch64-linux-gnu`
  (package `qemu-user`). `cargo test --workspace --target
  aarch64-unknown-linux-gnu` passes: 38 suites, 80 tests.
  This is **emulation, not native hardware** — qemu reports a
  generous virtual CPU (ARMv8 rev 0, NEON/SVE/SVE2/dotprod/
  i8mm/bf16/fp16 all usable). Never present emulated results
  as native ARM results.
- Native AArch64 hardware testing remains unavailable on
  this machine and is still the Day 9 acceptance item to
  track: emulated tests unblock correctness, not
  performance. A native ARM runner is still needed before
  any AArch64 performance claim.

## Day 1 machine (checked 2026-12-01)

- CPU: AMD EPYC 9D25, 4 vCPUs, 1 socket, 1 NUMA node.
- SIMD flags present: AVX2, AVX-512 (F/BW/VL/VNNI/VBMI2), AVX-VNNI,
  BF16, FMA. Presence is not use: the baseline binary must run
  without executing any of these unless runtime dispatch selects them.
- RAM: 7.7 GB total. Suitable for Sprint 01 and a 0.5B–1B test model
  only; not for 7B+ models or the full benchmark matrix.
- Rust: 1.100.1 stable (2026-11-27), installed via rustup on Day 1.
  MSRV declared in `Cargo.toml` is 1.85.

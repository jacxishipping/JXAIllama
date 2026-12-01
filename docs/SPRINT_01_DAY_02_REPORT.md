# Sprint 01 — Day 2 Report

Date: 2026-12-01
Scope: Hardware discovery (`rci-hardware`, Sprint 01 Day 2)
Status: **Done.**

## What was done

Implemented `rci-hardware` as a real crate, not a skeleton:

- `src/types.rs` — `Architecture`, `FeatureInfo`, `CacheInfo`,
  `NumaNode`, `OsInfo`, `HardwareInfo` (all `serde` serializable).
  The central model: a feature's **advertised** (hardware reports
  it), **os_usable** (`Option<bool>`, only when that can be
  established) and **usable** (advertised *and* OS-usable) are kept
  apart. Usability is never claimed on advertisement alone.
- `src/detect.rs` — x86-64 detection via CPUID (`raw-cpuid`, which
  only executes CPUID) for advertisement and
  `std::arch::is_x86_feature_detected!` for usability (the std
  check includes OS XCR0 state). 37 features probed, including
  SSE–AVX-512, AVX-VNNI, GFNI/VAES/VPCLMULQDQ, SHA, RDRAND.
  AMX tile/bf16/int8 are reported advertised-only
  (`os_usable = None`, `usable = false`): the XCR0 tile-state
  check is not implemented, so usability is never claimed for them.
  AArch64 detection via `is_aarch64_feature_detected!` (NEON, SVE,
  SVE2, DotProd, I8MM, BF16, FP16), reading kernel HWCAP.
  No optional instruction is executed anywhere; the crate has no
  `unsafe` code.
- `src/linux.rs` — Linux topology from `/proc` and `/sys`:
  `/proc/meminfo`, `/proc/cpuinfo` (model, physical cores,
  sockets), sysfs caches for CPU 0, NUMA nodes (`cpulist` +
  `meminfo`), `/etc/os-release` and kernel release. All parsers
  are pure functions, unit-tested; readers return `None` on
  failure instead of fabricating a value.
- `src/lib.rs` — `discover()` and `discover_json()`.
- `examples/hardware-report.rs` — prints the report as JSON:
  `cargo run -p rci-hardware --example hardware-report`.
- `tests/hardware.rs` — integration tests, including the crate
  invariants (usable implies advertised and `os_usable == Some(true)`,
  AMX never usable, determinism, JSON round-trip).

## Verification (this machine, 2026-12-01)

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-hardware` | Pass — 8 unit + 7 integration + 1 doctest = 16 |
| `cargo test --workspace` | Pass |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-hardware --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |

## Report on this machine (verified against `lscpu` / sysfs)

- AuthenticAMD, AMD EPYC 9D25, family 26, model 17, stepping 0.
- 4 logical cores, 4 physical cores, 1 thread/core, 1 socket.
- Caches: L1d 48K, L1i 32K, L2 1M, L3 32M — matches `lscpu`.
- NUMA: 1 node (0), CPUs 0–3, 8,319,602,688 bytes.
- Memory: total 8.32 GB (MemTotal 8,124,612 KiB).
- OS: Ubuntu 24.04, kernel 7.0.0-44-generic.
- Features: 33 of 37 usable. Correctly *not* usable:
  `avx512fp16` (not advertised on this CPU) and the three AMX
  features (not advertised here; and never usable without the
  XCR0 check even where advertised).

## Issues found and fixed during verification

1. **Clippy `-D warnings` (x86):** `map_or(false, …)` → `is_some_and`,
   5-tuple return type factored into a `X86Identity` alias,
   `sort_by` → `sort_by_key`.
2. **AArch64 clippy failed while x86 passed:** `advertised_only`
   was dead code on ARM (x86-only use) and `raw-cpuid` was an
   unused dependency there. Fixed by `#[cfg(target_arch =
   "x86_64")]` on the helper and making `raw-cpuid` a
   target-specific dependency. This is why the AArch64 cross-check
   matters even with no native ARM host.
3. **NUMA memory was `None`:** `/sys/.../node0/meminfo` lines are
   prefixed `Node 0 MemTotal:`, which the first parser missed.
   Parser now finds the key token anywhere in the line; unit test
   added for the NUMA format. Node memory now reports correctly.

## Known limitations

- AArch64 feature detection is compiled and cross-checked, but
  **not natively tested** — no ARM64 host here (same Day 1
  limitation).
- Physical-core counting relies on `/proc/cpuinfo` physical/core
  id fields; on systems without them it returns `None` rather
  than guessing. In this VM it reports 4, matching `lscpu`.
- AMX usability remains unimplemented by design (see above).

## Next step

Day 3 — Tensor foundation (`rci-tensor`): `DType`, `TensorShape`
with checked products, strides/layout, validated views, alignment
metadata, quantized block metadata placeholder.

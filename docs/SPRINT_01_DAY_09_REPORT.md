# Sprint 01 — Day 9 Report

Date: 2026-12-01
Scope: Integration and portability (Sprint 01 Day 9)
Status: **Done.**

## What was done

Full integration sweep of the Sprint 01 foundation:
workspace tests in debug and release, property/fuzz tests
at 1,000 cases, unsafe-code inventory, dependency-tree
review, AArch64 cross-checks, and end-to-end example
smoke tests. Three integration failures were found and
fixed; the AArch64 test story changed from "blocked" to
"emulated tests pass, native hardware still blocked".

## Test results

| Check | Result |
|---|---|
| `cargo test --workspace` (debug) | Pass — 38 suites, 82 tests |
| `cargo test --workspace --release` | Pass — 38 suites, 82 tests |
| Property tests, `PROPTEST_CASES=1000` | Pass — all property suites |
| `cargo test --workspace --target aarch64-unknown-linux-gnu` (qemu) | Pass — 38 suites, 80 tests |
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy --workspace --target aarch64-unknown-linux-gnu --all-targets -- -D warnings` | Pass |

The AArch64 count (80) is two fewer than x86-64 (82)
because two rci-hardware tests are `#[cfg(target_arch =
"x86_64")]` by design (AMX and x86 vendor/model). No
test is silently skipped on AArch64.

## Integration failures found and fixed

### 1. serde_json float round-trip is off by 1 ULP

`run_dot_benchmark_produces_a_valid_report` failed once
in the full workspace run: after a JSON round-trip,
`throughput_per_sec` differed by one ULP
(184372648.09640774 vs 184372648.09640777). Reproduced
in isolation: serde_json 1.0.154 **serializes** the
value exactly (`184372648.09640774`) but **parses** that
same decimal back as the neighbouring double. The bug
is in the dependency's float parser, not in rci-bench's
arithmetic; the JSON is exact and a correctly-rounded
reader gets the exact value. Impact on benchmark numbers
is ~1.6e-16 relative — nil.

Fix: the test now compares f64 fields within a 1e-9
relative tolerance instead of asserting exact equality
after a round-trip, with a comment recording the cause,
plus a regression test pinning serde_json's behaviour
for that value so a future upgrade that fixes it is
visible. Verified with three consecutive full workspace
runs, no failures.

### 2. `discover_is_deterministic` is not deterministic

Under qemu, two back-to-back `discover()` calls returned
different `available_memory_bytes` (1,348,132,864 vs
1,347,678,208) — free memory changes as the system runs.
The test's premise was wrong, not the code.

Fix: the test now normalizes `available_memory_bytes`
to `None` on both sides before comparing. Hardware
identity is deterministic; live memory is not.

### 3. Registry test assumed x86-64

`detected_features_select_scalar_on_this_machine`
asserted `features.has("avx2")` and that the report
mentions `gemm-avx512`. On AArch64 there is no AVX2,
so it failed — while the registry itself correctly
selected scalar for every op.

Fix: the scalar-selection assertion is now
architecture-independent; the AVX2/AVX-512 assertions
are `#[cfg(target_arch = "x86_64")]`.

## AArch64: from blocked to emulated

The Day 1–8 position was "cross-compile only, native
tests blocked". Day 9 found the real blocker was the
linker, not the code:

1. `cargo test --target aarch64 --no-run` failed at
   **link** time: the host `cc` cannot link AArch64
   objects (it chokes on the Cortex-A53 erratum flag
   rustc passes for this target).
2. Pointing the linker at the toolchain's `rust-lld`
   got further, then failed on missing AArch64 system
   libraries (`-lgcc_s -lutil -lrt -lpthread -lm -ldl
   -lc`) — no AArch64 sysroot existed on the machine.
3. Installed `gcc-aarch64-linux-gnu` and `qemu-user`
   via apt (sudo works on this machine). `.cargo/
   config.toml` now sets the AArch64 linker to
   `aarch64-linux-gnu-gcc` and the runner to
   `qemu-aarch64 -L /usr/aarch64-linux-gnu`.

Result: AArch64 test binaries link and **run** under
qemu — 38 suites, 80 tests, all passing. qemu reports
a generous virtual CPU (ARMv8 rev 0, NEON/SVE/SVE2/
dotprod/i8mm/bf16/fp16 all usable). This is emulation,
not native hardware: it unblocks correctness, not
performance. Native ARM hardware testing remains
unavailable, and emulated results must never be
presented as native ARM results. `docs/PORTABILITY.md`
records the new setup and the remaining native gap.

## Unsafe-code review

Exactly **one** `unsafe` block exists in the workspace:
`crates/rci-memory/src/mmap.rs`, the memmap2
`MmapOptions::map` call (an `unsafe fn` in memmap2
0.9.12). Its safety case — read-only file, read-only
mapping, only exposed through bounds-checked slices —
is now recorded in `docs/UNSAFE_POLICY.md`, which
gained an inventory section. rci-tensor, rci-kernels,
rci-gguf, rci-hardware and rci-bench are safe Rust
throughout. Every future `unsafe` block must be added
to that inventory with its safety case when it lands.

## Dependency-tree review

- 140 packages in `Cargo.lock`. No duplicate versions
  of any workspace dependency. `cargo tree -d` shows
  only `syn` v2 vs v3 — different major versions
  required by different crates, which is normal and not
  a problem.
- Known warnings (unchanged, deliberate): unused
  workspace dependencies on the still-skeleton crates
  (`rci-core`, `rci-runtime`, `rci-model`, `rci-quant`,
  `rci-scheduler`, `rci-attention`, `rci-tokenizer`,
  `rci-bench`, plus `anyhow`/`libc`/`rayon`/`tracing`
  reserved for later milestones). These are cargo
  manifest warnings; they do not fail
  `clippy -D warnings`.

## Examples smoke test

All five examples run end to end: `hardware-report`
(JSON), `inspect-model` and `memory-report` (regenerated
the Day 5 GGUF fixture — `/tmp` had been cleaned
between sessions, so the old fixture file was gone;
the fixture now lives under `target/` where scratch
belongs), `kernel-report`, and `rci-bench env`.

## Known limitations

- AArch64 results are emulated (qemu), not native.
- No git repository yet, so benchmark reports still
  record the git commit as `"unknown"`.
- `cargo audit` / `cargo deny` were not run (not
  installed); dependency review was tree-based only.

## Next step

Day 10 — Review and tag `v0.1.0-foundation`.

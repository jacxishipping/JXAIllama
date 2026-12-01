# Sprint 01 — Day 10 Report

Date: 2026-12-01
Scope: Review and tag (Sprint 01 Day 10)
Status: **Done. Sprint 01 complete.**

## What was done

Final review of the Sprint 01 foundation, release build,
baseline capture, clean-checkout verification, git
repository creation and the `v0.1.0-foundation` tag.

## Review findings

### Crate boundaries — clean

- Dependency direction is strictly downward with no
  cycles: `rci-bench` → `rci-kernels`/`rci-hardware`/
  `rci-tensor`; `rci-memory` → `rci-hardware`;
  `rci-kernels` → `rci-hardware`/`rci-tensor`;
  `rci-gguf` and `rci-tensor` standalone.
- Implemented crates re-export their public API at the
  crate root and expose their modules; nothing reaches
  into another crate's internals.
- No `TODO`/`FIXME`/`unimplemented!`/`todo!`/`panic!`
  in any `src/` file.
- Seven crates remain skeletons by design
  (`rci-core`, `rci-runtime`, `rci-model`, `rci-quant`,
  `rci-scheduler`, `rci-attention`, `rci-tokenizer`);
  they land in later milestones. Their declared-but-unused
  dependencies are cargo warnings only, deliberately kept.

### Public interfaces — clean

Six implemented crates (`rci-hardware`, `rci-tensor`,
`rci-kernels`, `rci-gguf`, `rci-memory`, `rci-bench`)
all have a coherent root-level API. No interface change
was needed on Day 10.

### README — was stale, fixed

The README still said "Sprint 01, Day 1 — foundation
skeleton only" and "AArch64 native runner: none
available". Rewritten to the Sprint 01-complete state:
per-crate implementation table, benchmark instructions,
AArch64 cross-check and qemu instructions, and the
serde_json 1-ULP note as an open item.

## Verification (final)

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo build --workspace --release` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test --workspace` (debug) | Pass — 38 suites, 82 tests |
| `cargo test --workspace --target aarch64-unknown-linux-gnu` (qemu) | Pass — 38 suites, 80 tests |

## Baseline benchmark

`docs/benchmarks/baseline.json` (release, this machine,
AMD EPYC 9D25, 4 vCPUs): GEMM 256³ 26.9 ms / 1.25
GFLOP/s, GEMV 1024² 1.10 ms, dot 1M 1.07 ms, add 1M
1.35 ms — consistent with the Day 8 numbers within
noise. All workloads `pass`, all kernels `*-scalar`.

## Clean-checkout verification

Verified twice: once from a tar copy of the tree, once
from a real `git clone` of the tagged commit
(`v0.1.0-foundation`, `f487b30`). In the clone: `cargo
fmt --check` passes, 38 test suites pass, and
`rci-bench run` works. The clone's bench run records
the tag commit as its git commit, which also proves the
build.rs fix below.

## Issues found and fixed during Day 10

### 1. Build script recorded a stale git commit

`rci-bench`'s `build.rs` captured the git commit at
build time, but cargo only re-runs a build script when
a declared input changes — and the commit was not a
declared input. Consequences observed: the first
baseline recorded `"unknown"` (built before the repo
existed), and `cargo clean -p rci-bench` did not help
(the binary stayed at its Day 8 timestamp).

Fix: `build.rs` now declares
`cargo:rerun-if-changed=../../.git/HEAD` and
`.../refs/heads/main`. Verified: a fresh clone's build
records the tag commit `f487b30` correctly.

### 2. A baseline can never record its own commit

The committed baseline records the commit the code was
measured at (`baf63a1`), one commit before the tag
(`f487b30`). The tag commit differs from it only by the
build.rs fix above and the baseline file itself — no
measured code changed, so the numbers are valid for the
tag. This is inherent (a file cannot contain its own
commit's hash); it is recorded here rather than hidden.

### 3. `/tmp` is a 512 MiB tmpfs

The first clean-checkout attempt filled `/tmp` (the
checkout's `target/` reached 471 MiB) and failed with
"no space left on device". Clean checkouts now go under
`~/workspace` instead. `/tmp` was cleaned out.

## Git repository and tag

- Repository initialized in `~/workspace/rust-cpu-inference/`
  (branch `main`, 108 files, one root commit).
- Commit author: `jacxishipping <jacxishipping@gmail.ckm>`
  (as supplied by James; note the `.ckm` domain — confirm
  it is not a typo for `.com` before publishing anywhere).
- Annotated tag **`v0.1.0-foundation`** →
  `f487b30961f50dc4a4b0016b451cd87f50d60788`.
- Working tree clean at the tag. **No remote exists** —
  the tag lives only in the local repository until James
  creates one.

## Acceptance (Sprint 01 Day 10)

- All sprint deliverables present: 6 implemented crates,
  7 skeletons, planning pack, 10 day reports, sprint
  report, baseline benchmark, CI file.
- Build/test/benchmark instructions work from a clean
  checkout (tar copy and git clone both verified).
- No claim of complete inference anywhere in the code,
  README or reports.

## Known limitations (carried into the sprint report)

- No end-to-end inference; no optimized kernels; no
  llama.cpp comparison yet.
- AArch64 results are emulated (qemu), not native.
- No remote repository; CI has never run.
- License, first model, llama.cpp pin, numeric
  tolerances and allocation limits still open.
- serde_json 1.0.154 float parsing is off by 1 ULP on
  some round-trips (Day 9).

# M3 — v0.4.0 SIMD — Slice 1 baseline + machine capability

Date: 2026-12-01. Plan: `docs/M3_PLAN.md` (slice 1). No kernel
code, no crate edits in this slice — docs only.

Tree measured: local HEAD `3abf213` ("M2: fix clippy ptr_arg in
tinyllama example"), compiler `rustc 1.100.1 (20ddd0171
2026-11-25)`, release profile (opt-level 3, LTO thin,
codegen-units 1). All numbers below are scalar: every workload
reports a `*-scalar` selected kernel, confirmed in the archived
JSON report.

## Machine

- CPU: **AMD EPYC 9D25 126-Core Processor**, 4 logical / 4
  physical cores, 1 socket, 1 thread per core
- Caches: L1D 48 KiB, L1I 32 KiB, L2 1 MiB, L3 32 MiB
- Memory: 8,319,598,592 bytes total (8 GiB class); 1 NUMA node
- OS: Ubuntu 24.04, kernel 7.0.0-44-generic
- Full report: `docs/benchmarks/m3-hardware-report.json`
  (output of the `hardware-report` example)

## Feature table (rci-hardware: advertised vs OS-usable vs usable)

`usable` = advertised ∧ OS-usable (XCR0 / OS state checked by
`rci-hardware`; `FeatureSet::detect()` is built from these).
Only the features relevant to the M3 decision are listed here;
the full list (37 features) is in `m3-hardware-report.json`.

| feature | advertised | os_usable | usable |
|---------|-----------|-----------|--------|
| avx2 | true | true | **true** |
| fma | true | true | **true** |
| avx512f | true | true | **true** |
| avx512bw | true | true | **true** |
| avx512vl | true | true | **true** |
| avx512dq | true | true | true |
| avx512cd | true | true | true |
| avx512vbmi | true | true | true |
| avx512vbmi2 | true | true | true |
| avx512vnni | true | true | true |
| avx512bitalg | true | true | true |
| avx512vpopcntdq | true | true | true |
| avx512bf16 | true | true | true |
| avx512ifma | true | true | true |
| avx512fp16 | false | — | false |
| avxvnni | true | true | true |
| amx-tile / amx-bf16 / amx-int8 | false | — | false |

## AVX-512 decision: YES

**An AVX-512 GEMM variant is in scope for M3.** The plan's
condition is met: `avx512f` + `avx512bw` + `avx512vl` are all
**usable** on this machine — not merely advertised. The OS
enables them (XCR0 check passes: `os_usable: true` for all
three), so `#[target_feature]` AVX-512 code can run here.
Per the plan, scope is one GEMM variant; SVE stays out of
scope (no SVE hardware available to test on, descriptor stays
unavailable).

## Scalar kernel baselines (release, `rci-bench run`)

Method: `rci-bench run --runs 20 --warmup 5`, single thread,
median per run; the table reports the **median-of-medians
across 3 runs** on the clean tree, with the per-run medians
in brackets. Archived report (one representative run):
`docs/benchmarks/m3-baseline.json` (schema v1).

| workload | median | per-run medians | throughput |
|----------|--------|-----------------|------------|
| GEMM 64³ | 0.248 ms | [0.220, 0.248, 0.274] | — |
| GEMM 128³ | 2.552 ms | [2.512, 2.552, 3.079] | — |
| **GEMM 256³** | **26.16 ms** | [26.11, 26.16, 31.83] | **1.28 GFLOP/s** |
| GEMV 256² | 0.062 ms | [0.062, 0.062, 0.080] | — |
| **GEMV 1024²** | **1.102 ms** | [1.097, 1.102, 1.270] | **1.90 GFLOP/s** |
| **dot 1M** | **1.085 ms** | [1.080, 1.085, 1.240] | **1.84 GFLOP/s** |
| **RMSNorm 4096** | **0.009 ms (9 µs)** | [0.009, 0.009, 0.009] | 446 M element/s |
| add 1M | 1.351 ms | [1.351, 1.351, 1.539] | — |

Comparison with the Sprint 01 / M2 recorded baselines (same
shapes, same runner family): GEMM 256³ 26.8 ms / 1.25 GFLOP/s,
GEMV 1024² 1.10 ms, dot 1M 1.08 ms, RMSNorm 4096 0.009 ms.
The re-measurement reproduces them within a few percent —
before/after for slices 2–5 is apples-to-apples.

## End-to-end baseline (release, tinyllama example)

Model: `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf` (1.17 GB,
TinyLlama-1.1B-Chat-v1.0, GGUF Q8_0 — already on disk, not
re-downloaded, not committed). Prompt `"The capital of France
is"`, 16 generated tokens.

```text
loaded ... (22 layers, hidden 2048, vocab 32000) in 0.01s
prompt tokens (6): [1, 1576, 7483, 310, 3444, 338]
prefill: 6 tokens in 8.70s (0.7 tok/s); next-token argmax: 3681
generated 16 tokens in 22.95s (0.7 tok/s), stopped_on_eos: false
completion tokens: [3681, 29892, 322, 372, 338, 278, 1556, 14938,
  681, 4272, 297, 278, 4234, 29889, 3681, 338]
completion:  Paris, and it is the most populous city in the country. Paris is
```

Matches M2 exactly (8.59 s prefill / 22.68 s generation,
same tokens and completion, argmax 3681).

## Measurement conditions and caveats

- **This is a shared, noisy VM** (1.5 shared vCPUs visible as
  4 logical cores; load average observed between 1.0 and 3.5
  during this slice). Short-burst `rci-bench run` medians are
  stable to a few percent across runs, but individual runs
  and long-running measurements vary: two tinyllama runs in
  the main tree took 9.37 s / 22.65 s and 19.81 s / 42.30 s
  for identical tokens — a ~2× spread from host contention
  alone. Slice 5 must use the same `rci-bench run` method
  and report the same way; a speedup claim needs to exceed
  this noise floor, and the prefill/generation comparison
  should be repeated if the numbers look marginal.
- **Contaminated runs were discarded, not reported.** While
  this slice was running, Slice 2's AVX2 work landed in the
  main working tree as uncommitted changes (new
  `crates/rci-kernels/src/avx2.rs`, registry dispatch wired
  to AVX2, first modified 09:08 UTC). Benchmark runs in the
  main tree after that point measured AVX2 dispatch, not the
  scalar baseline (e.g. GEMM 256³ dropped to ~10.8 ms, dot
  1M to ~0.28 ms), and a Criterion run from that window was
  also discarded. All numbers in this document were
  re-measured in a clean worktree at HEAD `3abf213`
  (`~/workspace/m3-baseline-clean`, since removed), where
  every workload reports a `*-scalar` selected kernel.
  The first main-tree `rci-bench run` (before 09:08 UTC)
  agrees with the clean-tree numbers and with Sprint 01,
  which corroborates the baseline.
- No AArch64 runtime results in this slice (cross-check only,
  per plan); NEON is slice 4.

## Exact commands used

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cd ~/workspace/rust-cpu-inference

# Feature set (JSON report)
cargo run --release -p rci-hardware --example hardware-report \
  > docs/benchmarks/m3-hardware-report.json

# Kernel baselines (clean worktree at HEAD 3abf213; the main
# tree was contaminated by in-progress Slice 2 changes)
git worktree add ~/workspace/m3-baseline-clean HEAD
cd ~/workspace/m3-baseline-clean
cargo run --release -p rci-bench -- run --runs 20 --warmup 5 \
  --output /tmp/m3_clean_<1..3>.json   # 3 runs; run 2 archived
                                       # as docs/benchmarks/m3-baseline.json

# End-to-end (clean worktree; model path is absolute because
# the gitignored models/ dir is not in the worktree)
cargo run --release -p rci-model --example tinyllama -- \
  /home/hatch/workspace/rust-cpu-inference/models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
  "The capital of France is" 16

git worktree remove --force ~/workspace/m3-baseline-clean
```

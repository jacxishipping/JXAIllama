# M1 — v0.2.0 Runtime core — report

Date: 2026-12-01. Plan: `docs/M1_PLAN.md`. All five slices complete
and verified at a clean boundary. No GitHub push, no history/tag
change, no `.github/workflows/ci.yml` touch.

## What was built

- **Slice 1 — core errors/config + graph + registry + scalar executor**
  (`rci-core`, `rci-runtime`): typed `EngineError` / `InferenceError`,
  `EngineConfig` with validation, execution graph with deterministic
  topological order and full build-time validation (unknown operator,
  cycle, missing input, duplicate tensor, missing output, shape/dtype
  mismatch), `OperatorRegistry` (9 built-in ops), scalar `Executor`
  over `rci-kernels` (Add, Mul, Scale, Sigmoid, SiLU, Dot, Gemm, Gemv,
  RmsNorm; F32 contiguous only). Also fixed a real `rci-tensor` bug
  found by the executor tests: derived `Clone` for `Tensor` copied
  the buffer offset verbatim, so a clone could land misaligned and
  fail view validation — `Clone` now re-allocates aligned, with a
  regression test.
- **Slice 2 — tensor storage + memory planner** (`rci-tensor`,
  `rci-memory`, `rci-runtime`): `TensorStore` (owned named tensors,
  duplicate/empty-name rejection, writes only via `get_mut`),
  `MemoryPlanner` (lifetime-based workspace ranges, best-fit reuse,
  touching lifetimes do not share, over-capacity and invalid
  lifetimes are errors), `ExecutionPlan` (graph → lifetimes → plan).
  One required deviation: `rci-runtime` gained the workspace-internal
  `rci-memory` dependency (no new external crate).
- **Slice 3 — worker pool** (`rci-scheduler`): `WorkerPool` over
  `crossbeam-channel`, `run_all` returning results in submission
  order, `submit`, `new_for_config` mirroring
  `EngineConfig::resolved_threads`, `Drop` joins all workers,
  task panics caught and reported as `PoolError::TaskPanicked`
  with the pool surviving. No new dependencies; no `rci-core` dep.
- **Slice 4 — model metadata + architecture registry + tokenizer**
  (`rci-model`, `rci-tokenizer`): `ModelInfo` extracted from
  `GgufFile` with untrusted-input range checks, `ArchitectureRegistry`
  with a `llama` entry (required metadata keys + tensor patterns,
  unknown architectures rejected with an actionable error),
  `Tokenizer` trait + `NullTokenizer` (byte↔token-id identity,
  test-only, documented as such).
- **Slice 5 — session lifecycle + Engine integration + demo**
  (`rci-core`, `rci-runtime`): `Engine::new` (validates config,
  discovers hardware, starts the worker pool),
  `Session::run_graph` (executes a graph, stores outputs, clears
  previous outputs first), `Session::reset` / drop releasing
  request-owned state, documented determinism tolerance `1e-5`
  relative (scalar path is bitwise exact), and the example
  `cargo run -p rci-runtime --example synthetic_transformer`
  (RMSNorm → Gemm → SiLU → Add, run twice, identical outputs).

## Exit criteria — all demonstrated

- Synthetic transformer graph executes correctly: example output
  `y = [3.4520485, 4.420964, 3.7069478, 4.120226]`, matching the
  hand-computed scalar-kernel reference.
- Deterministic: two runs are bitwise-identical; tolerance `1e-5`
  relative is documented for future backends.
- Memory planner detects invalid lifetimes and buffer bounds:
  planner tests cover invalid lifetime, step out of range,
  over-capacity (`WorkspaceExhausted`), alignment violations, and
  disjoint ranges for simultaneously-live tensors. Synthetic graph:
  peak 104 bytes (16-byte-aligned descriptors) vs 132-byte sum.
- Session creation, reset and drop do not leak request-owned state:
  100-run loop keeps exactly 1 stored tensor, reset clears store
  and run count, reuse after reset works, a failed run stores
  nothing.

## Verification (all exit 0)

```bash
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace            # 48 suites, 160 passed, 0 failed
cargo check --workspace --target aarch64-unknown-linux-gnu
cargo run -p rci-runtime --example synthetic_transformer
```

Only warnings are the pre-existing unused-dependency warnings for
skeleton crates, kept deliberately since Sprint 01.

## Known limitations

- AArch64 is a cross-check only. `cargo test --workspace --target
  aarch64-unknown-linux-gnu` could **not** run in this VM:
  `aarch64-linux-gnu-gcc` / qemu-user are not installed here
  (linker not found), so no AArch64 test results are claimed,
  emulated or otherwise.
- `prefill_tokens` / `generate` are M2 work: no model is loaded
  in M1, and `Session::run_graph` is the M1 stand-in.
- `rci-quant` and `rci-attention` remain skeletons; no KV cache,
  batching, or NUMA placement yet (M6).
- The `v0.1.0-foundation` tag and local git history are still
  local-only; the GitHub snapshot has no history/tag (per James's
  earlier decision). The local git identity is now
  `jacxishipping <jacxishipping@gmail.com>`.

## Next

M2 — v0.3.0 First complete inference. Blocked on James's decisions
(first exact GGUF model/checkpoint, license), as recorded in the
project memory. No code in M1 depends on those decisions.

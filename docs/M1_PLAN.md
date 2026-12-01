# M1 — v0.2.0 Runtime core — plan

Status: complete (2026-12-01). All five slices landed and verified:
160 tests passing, 0 failed. Sprint 01 / M0 v0.1.0 Foundation is
complete and tagged locally `v0.1.0-foundation` (`f487b30`); the GitHub
snapshot (`46a3fffb`) carries code only, no local history/tag.

Sources: `docs/planning/ROADMAP.md` (M1), `docs/planning/IMPLEMENTATION_SPEC.md`
§3, §9, §10, §11, `docs/planning/PROJECT_PLAN.md` §6–§11.

## Dependency direction (strictly downward, no cycles)

```
rci-core            (errors, EngineConfig — no workspace-crate deps)
  ^   ^   ^   ^
  |   |   |   |
rci-tensor  rci-kernels  rci-memory  rci-hardware  rci-gguf  (M0, done)
  ^           ^              ^
  |           |              |
rci-runtime (graph, registry, executor, planner, session)
rci-scheduler (worker pool; depends only on std + crossbeam/parking_lot)
rci-model (rci-core, rci-tensor, rci-gguf)
rci-tokenizer (rci-core)
rci-attention (rci-tensor, rci-kernels) — KV cache lands here in slice 5's
  wake; M1 itself only needs its interface, not attention math.
```

No new dependencies in M1 unless checked against `Cargo.lock` / MSRV 1.85 /
license first. No new `unsafe` blocks (the workspace has exactly one, the
memmap2 `map` call in `rci-memory`, see `docs/UNSAFE_POLICY.md`). Scalar
`rci-kernels` is the correctness oracle and the only execution backend in
M1; no SIMD kernels are invented. Never claim a kernel/ISA ran unless
runtime dispatch confirms it. GGUF files are untrusted input; unsupported
types fail explicitly.

## Slices (dependency order)

### Slice 1 — Core errors/config + graph + operator registry + scalar executor
Crates: `rci-core`, `rci-runtime`.
- `rci-core`: typed `EngineError` / `InferenceError` (thiserror, actionable
  context, no addresses or unsafe details), `EngineConfig` with
  `validate()` (spec §3 fields: `num_threads`, `memory_limit_bytes`,
  `numa_enabled`, `kernel_autotuning`, `allow_mmap`).
- `rci-runtime`: execution graph (`Graph`, `GraphBuilder`, nodes/edges,
  deterministic topological order), shape/dtype inference, validation
  (unknown operator, cycle, missing input, duplicate tensor, missing
  output, shape/dtype mismatch), `OperatorRegistry` (built-in ops, lookup,
  custom registration), scalar `Executor` executing a graph via
  `rci-kernels` (Add, Mul, Scale, Sigmoid, SiLU, Dot, Gemm, Gemv,
  RmsNorm — F32, contiguous only in M1).
- Verification: graph fixture tests, validation-error tests, determinism
  (two runs, exact equality), registry tests.
- Exit: a graph can be built, validated, and executed correctly.

### Slice 2 — Tensor storage ownership + memory planner
Crates: `rci-tensor`, `rci-memory`, `rci-runtime`.
- Owned storage: a `TensorStore` / storage handle that owns `Tensor`s by
  name, validates views against stored descriptors, and refuses aliasing
  writes through an immutable view. Reuses `rci-tensor::Tensor` (aligned,
  owned) and `rci-memory::Workspace`/`Arena`.
- `MemoryPlanner`: from a validated graph + input descriptors, compute
  per-tensor lifetimes (first use → last use), assign each intermediate
  a workspace range, reuse ranges whose lifetimes do not overlap, and
  report peak bytes. Detects invalid lifetimes (use before definition,
  use after free) and buffer bounds (range outside the workspace,
  overlapping live ranges, alignment violations) as errors, never
  silently.
- Verification: planner fixtures (reuse reduces peak, overlapping live
  tensors do not share a range), invalid-lifetime / out-of-bounds tests,
  proptest on lifetime intervals if cheap.
- Exit: the M1 memory-planner exit criterion is met for the graph.

### Slice 3 — Worker pool + thread-count configuration
Crate: `rci-scheduler`.
- Bounded worker pool over `crossbeam-channel` + `parking_lot`, explicit
  thread-count configuration from `EngineConfig` (`num_threads`, resolved
  against available cores, 0 rejected in slice 1's validation), no nested
  oversubscription: the pool owns parallelism, kernels run single-threaded
  in M1. Shutdown joins threads; a dropped pool does not leak threads.
  Affinity/NUMA is explicitly out of scope for M1 (M6).
- Verification: pool executes N tasks, returns results in submission
  order, thread-count 1/0/invalid handling, drop joins (test with a
  counter / short sleeps, no timing assertions).
- Exit: `EngineConfig::num_threads` drives a real pool.

### Slice 4 — Model metadata + architecture registry + tokenizer interface
Crates: `rci-model`, `rci-tokenizer`.
- `rci-model`: `ModelInfo` / `ModelMetadata` abstracted from
  `rci-gguf::GgufFile` (architecture string, layer count, hidden size,
  vocab size, tensor inventory), `ArchitectureRegistry` with a built-in
  `llama` entry that validates required metadata keys and tensor names
  and rejects anything else with an actionable error. No real model
  loading yet — that is M2; this slice is metadata + validation only.
- `rci-tokenizer`: `Tokenizer` trait + `TokenizerInfo` (vocab size,
  bos/eos ids, model name), a `NullTokenizer` / identity test
  implementation (token ids pass through, text is out of scope until a
  real tokenizer format is chosen), and strict validation of token-id
  ranges against vocab size.
- Verification: llama metadata validation (good fixture passes, missing
  key / wrong tensor name fails with an actionable message), unknown
  architecture rejected, tokenizer bounds tests.
- Exit: a GGUF file's metadata can be classified as a supported or
  explicitly unsupported architecture.

### Slice 5 — Session lifecycle + Engine integration + synthetic transformer demo
Crates: `rci-core`, `rci-runtime` (+ example).
- `Engine::new(EngineConfig)` (validates config, discovers hardware via
  `rci-hardware`, builds the worker pool), `Session` holding
  request-owned state (input tensors, intermediate store, workspace),
  `Session::reset()` clearing request state, `Drop` releasing it.
  `Session::prefill_tokens` / `generate` are *not* M1 work — M2 owns
  them; slice 5 exposes `Session::run_graph(&Graph, inputs)` returning
  `InferenceError` instead, so the M1 exit criteria can be exercised
  without a model.
- Synthetic transformer demo (example `examples/synthetic_transformer.rs`
  or a test): RMSNorm → Gemm (QKV-style) → SiLU → Add (residual) →
  Gemm, executed twice with identical outputs, compared against a
  hand-computed / scalar-kernel reference within a documented tolerance
  (exact equality for the scalar sequential path; tolerance is
  documented as `1e-5` relative for future non-sequential backends).
- Leak check: create/reset/drop many sessions in a loop, assert the
  session store is empty after reset/drop and that a dropped session's
  tensors are not reachable (API-level: no retained `Tensor` handles;
  workspace `peak_used` does not grow across resets).
- Verification: full workspace verification after every slice (below).
- Exit: all four M1 exit criteria are demonstrated.

## Verification (after every slice, all must exit 0)

```bash
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace --target aarch64-unknown-linux-gnu
```

AArch64 is a cross-check only — never present emulated results as native.
No slice lands with a failing check. If a slice cannot be completed
cleanly, stop at the last verified boundary and report what is done and
what is next.

## Out of scope for M1 (do not start)

Real model loading / execution (M2), SIMD kernels (M3), quantization
decoding (M4), prefill/attention optimisation (M5), KV cache, batching,
NUMA (M6), extra architectures (M7), qualification (M8), stable API
(M9). `rci-quant` and `rci-attention` stay skeletons except where slice 5
needs a KV-cache *interface* placeholder — no attention math in M1.

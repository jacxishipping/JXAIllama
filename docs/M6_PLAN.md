# M6 Plan — v0.7.0 Memory and concurrency

Roadmap exit criteria: memory usage is observable;
resource exhaustion returns controlled errors;
concurrent sessions do not corrupt each other's state;
NUMA placement is verified on a multi-node host when
available; thread scaling and concurrent tail latency
are reported.

## Ground truth (what exists)

- `KvCache` (rci-attention): dense, per-layer
  `[max_seq][kv_heads][head_dim]` F32, one allocation
  per layer at session creation (88 MB for TinyLlama at
  max_seq 2048). Appends in order, no eviction, no
  sharing. `k_layer`/`v_layer` give strided per-head
  access for the batched path (M5 Slice 4).
- `attend_blocked` (rci-attention): tiled online
  softmax over a contiguous strided store; finalizes
  with `/ l`. No resumable state.
- rci-memory: `MappedFile` (preload hint),
  `AlignedBuffer`, `Workspace` (bump), `Arena`
  prototype, `MemoryMetrics`, `admission::estimate` /
  `check_admission` (vs `MemAvailable`).
- rci-scheduler `WorkerPool`: bounded pool,
  `run_all` / `submit`, generic jobs. No affinity.
- rci-hardware: NUMA nodes read from sysfs
  (`NumaNode`); this VM has 1 node, 1 socket, 4 vCPUs.
- `InferenceError::Cancelled` exists; there is no
  token/mechanism behind it yet.
- The model is single-threaded; `LlamaModel` is
  mmap-backed (read-only after load).
- `LlamaConfig` has `max_seq_len` and
  `reference_f32` only — no thread count, no cache
  policy, no cancellation.

## Slices

### Slice 1 — KV cache block allocator + paged cache

- `KvBlockPool` in rci-memory: fixed-size blocks
  (16 positions × kv_heads × head_dim F32 per layer,
  16 KB/layer for TinyLlama), free list, `allocate` /
  `free`, capacity bound, metrics (allocated, peak,
  free). Exhaustion is a typed error, never a panic
  or silent truncation.
- `PagedKvCache` in rci-attention: maps (layer,
  position) to block id + offset; appends allocate a
  new block when the current one fills; `k_row` /
  `v_row` unchanged in shape (rows are contiguous
  within a block). The dense `KvCache` stays as the
  correctness oracle.
- Stateful online softmax: split `attend_blocked`
  into `OnlineSoftmax` state (`m`, `l`, `acc`) +
  `attend_blocked_into(q, keys, ..., state)` over one
  block of positions + `finish` (divide by `l`).
  `attend_blocked` becomes a wrapper. The paged
  attention loops over blocks, resuming the state —
  this is what makes paged attention possible without
  gathering.
- The model switches to `PagedKvCache` (config-gated
  at first: `LlamaConfig::paged_kv`, default on once
  the differential tests pass). Differential tests:
  paged == dense logits (1e-2) and generation on the
  usual prompts; block-boundary tests (positions 15,
  16, 17, 31, 32); pool exhaustion test.
- Memory win to measure: a 512-token session holds
  32 blocks/layer × 22 layers ≈ 11 MB of KV, not 88.

### Slice 2 — Memory admission, metrics, preload

- Session admission: `admit_session` in rci-memory
  — weights (mmap, shared) + KV blocks (paged pool
  capacity) + activations (chunk bound, M5) vs
  `MemAvailable` with a safety margin; returns a
  typed error when the margin would be breached.
  `LlamaSession::create` (or model load) consults it.
- Observability: record actual peak RSS
  (`/proc/self/status` VmHWM) and page faults
  (`/proc/self/stat` minflt/majflt) in
  `MemoryMetrics` / `MemorySnapshot`; the prefill
  bench prints them. The spec warns against
  promising exact RAM from a rough estimate — report
  measured peak RSS next to the estimate.
- mmap/preload policy: `LlamaConfig::preload`
  (on/off — preload pages the weights in at load,
  off leaves them faulted in on first use); measure
  load time + first-prefill time for both.

### Slice 3 — Worker affinity + topology + NUMA

- `WorkerPool::with_affinity` (or a `pin_to_cores`
  builder): pin each worker to one core via
  `sched_setaffinity` (libc — the workspace already
  carries the dep, unused). Affinity is best-effort
  on hosts where it is permitted; failure is a
  typed error, not a silent no-op.
- NUMA policy: bind workers to one node's cores
  (from `rci_hardware::numa_nodes`); memory
  allocation stays on the default node (no `mbind`
  without a multi-node host to verify against).
  On this VM there is 1 node, so the policy is
  "single node, no placement" — verified by the
  hardware report, and documented as the limitation.
  The multi-node verification the roadmap asks for
  cannot run here; say so in the report, do not
  claim it.

### Slice 4 — Parallel GEMM + thread scaling

- Row-sharded quantized GEMM over the `WorkerPool`:
  the model's large GEMMs (Q, gate, up, down,
  output) split by row blocks; each worker runs the
  existing tiled kernel on its rows. Threading
  ownership is explicit (spec §10): the scheduler
  parallelizes the operator; the kernel never spawns
  threads.
- Gated by `LlamaConfig::threads` (0/1 = the current
  single-threaded path, the default; N > 1 = the
  parallel path). Differential test: parallel ==
  single-threaded logits (1e-2) — the GEMM is
  row-independent, so the result should be bitwise
  identical.
- Measurement: prefill at 1/2/4 threads (32/128/512
  tokens) + a thread-scaling table in the report.
  This is also the first data point on the M5
  llama.cpp gap (their `-t 4` was only ~11% faster
  than `-t 1`, so expect modest gains here too).

### Slice 5 — Concurrent sessions + cancellation

- Prove `LlamaModel: Send + Sync` (compile-time
  assert) and add a test: two sessions on two
  threads, prefill concurrently, logits match the
  sequential run (bitwise — the sessions share only
  read-only weights).
- `CancelToken` (rci-core or rci-runtime): an
  `Arc<AtomicBool>`; `LlamaSession::cancel()` sets
  it; `prefill_chunked` checks it per chunk and
  `generate` per token, returning
  `InferenceError::Cancelled`. A session cancelled
  mid-prefill keeps its KV cache consistent (the
  chunk either completed or did not start).
- Concurrent tail latency: N sessions prefilling
  concurrently, report p50/p95/p99 per-session
  latency vs the single-session baseline.

### Slice 6 — Batch formation + length bucketing

- `BatchScheduler` (rci-scheduler): groups pending
  prefill requests into length buckets (powers of
  two: ≤32, ≤64, ≤128, ≤256, ≤512, >512) and forms
  batches of similar-length sequences; the executor
  runs each batch chunk-interleaved (the M5
  experiment pattern), in bucket order.
- Measurement: a mixed set of requests (varied
  lengths), total time for bucketed+interleaved
  vs naive arrival order vs fully sequential.
  The M5 finding (32-token chunks keep X in L2)
  predicts bucketing helps; measure it, don't
  assume it.

## Verification (each slice)

`cargo fmt --all --check`; `cargo check`;
`cargo clippy --workspace --all-targets -- -D
warnings` (host + AArch64); `cargo test
--workspace` debug + release; `cargo test
--workspace --target aarch64-unknown-linux-gnu`
(qemu). The M5 differential-test pattern (token path
== batched == paged == parallel, 1e-2 on logits,
greedy generation match) applies to every new path.

## Order and dependencies

Slices 1 → 2 → 3 → 4 → 5 → 6. Slice 1 is the
largest and gates the model's cache switch. Slice 4
needs Slice 3's pool affinity (workers pinned
before they shard GEMMs). Slice 6 needs Slice 5's
concurrency proof (the scheduler runs sessions on
the pool). The M5 commit lands before any M6 code.

# M6 Report — v0.7.0 Memory and concurrency

Roadmap exit criteria: memory usage is observable; resource
exhaustion returns controlled errors; concurrent sessions do
not corrupt each other's state; NUMA placement is verified on
a multi-node host when available; thread scaling and
concurrent tail latency are reported.

Plan: `docs/M6_PLAN.md`. Status: Slice 1 done (2026-12-04,
pushed in `b5cdf2e3`); Slice 2 in progress (2026-12-04);
Slices 3–6 not started.

## Slice 1 — KV cache block allocator + paged cache (done)

Implemented (2026-12-04, pushed in snapshot `b5cdf2e3` with
M5):

- `rci-memory::KvBlockPool` (`crates/rci-memory/src/kv_blocks.rs`):
  `KV_BLOCK_POSITIONS = 16`; blocks lazily grown, zeroed on
  (re-)allocate, free-list reuse; `allocate` / `free` /
  `block` / `block_mut`; `allocated()` / `free_count()` /
  `peak()` / `capacity()` / `block_floats()`. Non-zero
  `block_floats`/`capacity` validated
  (`MemoryError::InvalidBlockPool`), checked total floats /
  bytes (`MemoryError::SizeOverflow`). Double-free and
  out-of-range ids error (`MemoryError::InvalidBlockId`);
  a freed block is not readable (`block()` returns `None`).
- `rci-attention::OnlineSoftmax` (`crates/rci-attention/src/lib.rs`):
  the `attend_blocked` implementation refactored into a
  resumable state (`m`, `l`, `acc`, plus a scores scratch
  grown to the largest block seen), with `new(head_dim)`,
  `is_empty()`, `finish(out)`, and `attend_blocked_into`
  carrying all of `attend_blocked`'s validation;
  `attend_blocked` is now a wrapper. Error *messages* for
  q/out length changed slightly (tests only assert
  `is_err()`).
- `rci-attention::PagedKvCache` (`crates/rci-attention/src/paged.rs`):
  mirrors `KvCache`'s append contract (in-order, no gaps,
  past max_seq is an error) with blocks from one shared
  `KvBlockPool` (K and V blocks from the same pool; capacity
  bounds the session's total KV). `new(layers, max_seq,
  kv_heads, head_dim, max_blocks)`; `append` allocates a new
  K then V block at a block boundary — if the V allocation
  fails, the K block stays allocated for that layer,
  `filled` is NOT advanced, no half-visible position, and a
  retry works; pool errors map to
  `EngineError::ExecutionFailed`. Accessors: `k_row` /
  `v_row`, `k_block` / `v_block`, `block_positions(layer,
  block_idx)`, `worst_case_blocks()` (Option, checked),
  `reset()`, and the `layers` / `max_seq` / `kv_heads` /
  `head_dim` / `blocks_per_layer` / `block_floats` /
  `positions` / `allocated_blocks` / `peak_blocks` /
  `pool_capacity` getters.
- Model switch (`crates/rci-model/src/llama.rs`):
  `LlamaSession.cache: PagedKvCache`; `create_session`
  computes worst-case blocks with checked arithmetic
  (layers × ceil(max_seq / 16) × 2 = 5632 for TinyLlama)
  and passes it as pool capacity (lazy allocation means
  the capacity is an admission bound, not an upfront
  allocation). The batched attention loop was rewritten:
  per (t, h) an `OnlineSoftmax` is resumed across blocks,
  with `in_block = min(16, total − block_idx × 16)` where
  `total = pos + 1`. New `LlamaSession::cache_blocks() ->
  (allocated, capacity, bytes)` accessor; `prefill_bench`
  prints KV blocks / capacity / MiB per length.

Bug found by the differential tests and fixed: the first
version used `block_positions()` (the block's FILLED count)
instead of the causal prefix — since the whole batch is
appended before attention runs, a block can hold positions
beyond the query position, and reading them both broke
causality and underflowed the loop counter (`remaining`
hit `usize::MAX`). The fix caps each block at the causal
total; future positions in the same block are never read.

### Slice 1 verification

- Attention suite 25/25, including `attend_blocked_into_matches_attend_across_chunks`
  (one state resumed over chunks of 5/7/rest vs `attend`,
  tol 1e-5), `paged_cache_matches_dense_cache_across_blocks`
  (37 positions × 2 layers, rows identical to the dense
  cache, **12 blocks allocated**), `paged_cache_attention_matches_attend`
  (per-block resumed attention vs gathered `attend`, tol
  1e-5), `paged_cache_exhaustion_is_controlled` (capacity
  2, position 16 fails cleanly, cache still consistent,
  reset+retry works), `paged_cache_rejects_bad_inputs`.
- rci-memory tests pass. Model tests **30/30 in release**
  — all batched/chunked differentials pass against the
  paged cache. fmt + clippy (`-D warnings`) pass for
  rci-memory, rci-attention, rci-model.

### Slice 1 memory win (measured 2026-12-04, prefill_bench)

- 32 tokens → 88 blocks / 1.4 MiB; 128 → 352 blocks /
  5.5 MiB; 512 → **1408 blocks / 22.0 MiB** (pool capacity
  5632), vs 88 MiB for the dense cache at any length.
- Correction to the plan: the plan's "~11 MB KV at 512
  tokens" was an arithmetic slip — it counted one store;
  the true figure is 22 MiB for K+V.

### Slice 1 speed — answered (2026-12-04)

The prefill_bench runs taken right after the push showed
6.04 / 4.30 / 2.88 tok/s — **invalid numbers**: the VM was
under severe memory pressure (143 MiB free, 483 MiB
swapped, the 1.17 GB model file evicted from the page
cache), and a bisection proved the slowdown is
environmental (the pure M5 tree, all M6 changes stashed,
showed the same 6-token prefill in 19.71 s / 0.5 tok/s
generation). After the VM was replaced (2026-12-04
~06:33), clean runs on the fresh machine gave
**36.73 / 22.18 / 12.70 tok/s** at 32 / 128 / 512 tokens,
and a second run **35.84 / 23.48 / 13.24** — vs M5's
36.05 / 23.09 / 14.40. The paged cache costs no material
speed: 32 and 128 tokens are at parity, 512 is ~10%
slower, within cross-VM run-to-run noise (the M5 re-run
measured 14.59 there).

## Slice 2 — Admission, metrics, preload (done, committed 2026-12-05 as 1a25d57, pushed as snapshot 1c7899da)

- Session admission (`crates/rci-memory/src/admission.rs`):
  `SessionEstimate` (`kv_bytes`, `activation_bytes`,
  `margin_bytes`, `required_bytes`, `available_bytes`,
  `fits`, `margin_remaining`), `estimate_session` (saturating
  arithmetic — an absurd request saturates at `u64::MAX`
  and fails the check instead of wrapping), `admit_session`
  (errors `MemoryError::InsufficientMemory` when the
  session does not fit in known-available memory;
  unknown availability is not an error, `fits == false`).
  `SESSION_MARGIN_BYTES` = 256 MiB default safety margin.
  The required total is KV (pool capacity bytes) +
  activations (largest single prefill) +
  `ADMISSION_OVERHEAD_BYTES` (64 MiB) + margin. The model
  weights are NOT counted again — they are already mapped
  when a session is created — but they are reflected in
  `MemAvailable`, which is read at check time.
- `LlamaModel::activation_bytes(n)`
  (`crates/rci-model/src/llama.rs`): BatchScratch buffers
  sized to `n` plus the token-path Scratch (gather buffers
  sized to `n`). Per token: 7 × hidden + 2 × kv_dim +
  2 × feed_forward floats; ~104 KB/token for TinyLlama.
  For TinyLlama: 3,500,288 bytes at 32 tokens,
  215,099,648 bytes (~205 MiB) at 2048 tokens — verified
  against the buffer inventory by test. Full session
  requirement on this machine: KV 88 MiB + activations
  205 MiB + overhead 64 MiB + margin 256 MiB ≈ 618 MiB.
- `create_session` now calls `admit_session` before
  constructing the session and maps the error to
  `EngineError::InsufficientMemory`.
- Real metrics (`crates/rci-memory/src/metrics.rs`):
  `MemorySnapshot` / `MemoryMetrics` gained
  `peak_rss_bytes` (VmHWM from `/proc/self/status`,
  Linux only), `page_faults_minor` / `page_faults_major`
  (minflt / majflt from `/proc/self/stat`, Linux only),
  with `refresh_process()` re-reading them (best-effort:
  leaves previous values on read/parse failure; no-op
  off Linux). The `/proc/self/stat` parse splits after
  the last `)` (the comm may contain spaces; the fields
  after it never contain parens), taking minflt as the
  8th and majflt as the 10th field after the comm.
- Preload (`LlamaConfig::preload`, default `false`,
  `LlamaConfig::with_preload` constructor): wired through
  `LlamaModel::load` to the existing
  `MappedFile::open_with_preload`. `prefill_bench` gains
  a `--preload` flag and prints load time and the session
  bound (KV worst case + activations at 2048 tokens).

### Slice 2 verification

- rci-memory: 12 tests pass (new: `session_estimate_fits_and_margin`,
  `admit_session_rejects_when_it_does_not_fit`,
  `process_metrics_read_real_values` — VmHWM and minor
  faults read as real values after an 8 MiB allocation,
  and the snapshot round-trips through serde with the new
  fields). `serde_json` added as a dev-dependency of
  rci-memory (same pattern as rci-quant).
- rci-model (release): new tests
  `activation_bytes_matches_buffer_inventory`,
  `session_admission_fits_on_this_machine` (cache capacity
  5632 blocks, live bytes 0 at creation, capacity bytes
  92,274,688 by arithmetic — the first version of this
  test wrongly expected `cache_blocks()` to return the
  capacity bytes; it returns *live* bytes, so 0 at
  creation; fixed, then passed),
  `preload_does_not_change_results` (same 3-token prompt,
  bitwise-identical logits with and without preload).

### Slice 2 verification — complete (2026-12-04)

- fmt / check / clippy (`-D warnings`) clean, host and
  AArch64 targets.
- Full workspace sweep: **331 tests pass, 0 fail, debug
  AND release** (was 316 at M5; +15 are the Slice 1 and
  Slice 2 tests). The sweep was interrupted once by a VM
  replacement (debug run, 25 suites / 150 tests, 0
  failures at the interruption) and re-run to completion.
- AArch64 qemu full run: the M5-era run died in the VM
  replacement (log still 0 bytes, no qemu process) and
  was restarted on the current tree
  (`~/workspace/m6-aarch64.log`). The first attempt ran
  22 suites (104 passed, 1 failed) and stopped — `cargo
  test` fails fast by default, so the remaining suites
  never ran. The one failure was the new
  `process_metrics_read_real_values` test: it asserted
  minor page faults > 0 after allocating, but qemu-user
  synthesizes `/proc/self/stat` with minflt/majflt
  zeroed — verified with a standalone aarch64 binary
  under qemu (VmHWM 19240 kB, minflt 0, majflt 0, after
  an 8 MiB allocation). The product code reads /proc
  faithfully; the test's assumption was an environment
  property, not a code property. Fixed by asserting
  VmHWM > 0 (meaningful everywhere) and fault-counter
  monotonicity instead of an absolute value; the fixed
  test passes on x86-64 and under qemu. Full AArch64
  re-run started 2026-12-04 ~08:00; it reached 25 suites
  / 0 failures before a second VM replacement killed it
  (~09:59). The OS-intent replay did NOT restore the
  cross toolchain this time (5 min wait, no packages),
  so the toolchain was reinstalled manually (`apt-get
  update` — the Ubuntu lists were absent — then
  `apt-get install gcc-aarch64-linux-gnu qemu-user`,
  13.2.0 / 8.2.2 era). Full AArch64 run restarted a
  third time 2026-12-04 ~10:12 and finished 11:02 UTC:
  **134 passed, 15 failed** — the only failing suite was
  rci-model tests/llama.rs (17 passed, 15 failed, 50
  min); everything after rci-model never ran (cargo
  test fails fast). The diagnosis was confirmed by the
  log's own text: all 15 failures are
  `InsufficientMemory { required: 642918656, available:
  449527808..590086144 }` from `create_session` —
  required is exactly the 613 MiB bound, available
  fluctuated 429–563 MiB. A re-run right now would fail
  identically: MemAvailable 576 MiB < 613 MiB required,
  nothing to free (no large process; the pressure is
  qemu-user's own footprint plus VM state; drop_caches
  is read-only). The race is structural under qemu on
  this VM, so the fix is a design decision for James:
  relax the 256 MiB margin, admit on the actual largest
  prefill instead of max_seq, use a smaller max_seq_len
  in the AArch64 model tests, or accept that AArch64
  model tests need a bigger host. The decision is still
  open (2026-12-05); it gates a clean AArch64 result,
  not the push — Slice 2 was committed locally as
  1a25d57 and pushed to GitHub as snapshot 1c7899da on
  2026-12-05, verified back from GitHub.

### Slice 2 measurements (2026-12-04, fresh VM after replacement)

prefill_bench, TinyLlama Q8_0, three runs:

| run | load | warmup (first) prefill 32 | prefill 32 / 128 / 512 tok/s |
| --- | --- | --- | --- |
| no preload (cold file, first run after VM replacement) | 0.02 s | not timed | 36.73 / 22.18 / 12.70 |
| preload (warm cache) | 0.03 s | not timed | 36.81 / 26.13 / 12.93 |
| no preload (partially warm cache) | 0.04 s | 15.73 tok/s (2.03 s) | 35.84 / 23.48 / 13.24 |

Conclusions, honestly stated:

- **Load time is unaffected**: 0.02–0.04 s with or without
  preload. `preload()` is `madvise(WILLNEED)` — a hint,
  not a synchronous fault-in — so `load` returns
  immediately either way and the kernel readaheads in the
  background.
- **Timed prefills are unaffected**: identical within
  noise. The warmup prefill already faults the whole
  weight file in (every layer's weights are touched by
  every token), so by the timed runs the cache is warm
  in both cases.
- **The preload benefit is unproven on this VM.** The
  first (cold) prefill is where the disk cost lands
  (15.73 tok/s when the cache was partially cold, vs
  ~36 warm), and preload should move that cost from the
  first prefill into background readahead — but the
  magnitude cannot be measured here: `/proc/sys` is
  read-only on this VM, so the page cache cannot be
  dropped (`echo 3 > /proc/sys/vm/drop_caches` fails),
  and no two runs can be started from the same cache
  state. The feature is correct (the differential test
  proves it changes no results) and the mechanism is
  sound; quantifying it needs a machine where the cache
  can be controlled.
- **Slice 1 speed, answered here too**: the no-preload
  numbers above (36.73 / 22.18 / 12.70) are the clean
  post-Slice-1 prefill figures; see the Slice 1 section.

## Slice 3 — Worker affinity + topology + NUMA (done, 2026-12-05)

- `WorkerPool::with_affinity(num_threads, cores)`
  (`crates/rci-scheduler/src/pool.rs`): worker `i` is
  pinned to `cores[i % cores.len()]` via
  `sched_setaffinity` (Linux), called inside the worker
  before it runs any job. The constructor waits for
  every worker to confirm its pin — a pool is never
  created with a worker the OS refused to pin, and a
  worker whose pin fails exits without running jobs.
  Failure is a typed error, never a silent no-op: new
  `PoolError` variants `InvalidAffinity` (empty core
  list / node with no CPUs) and `AffinityFailed`
  (invalid core or refused pin). A core at or above
  `CPU_SETSIZE` (1024) is rejected before spawning,
  since `CPU_SET` would write out of bounds.
- `WorkerPool::with_numa_node(num_threads, node)`:
  pins workers round-robin over one NUMA node's cores
  (from `rci_hardware::NumaNode`; rci-scheduler now
  depends on rci-hardware — no cycle, hardware is a
  leaf). Memory allocation stays on the default node:
  this binds threads only, it never calls `mbind`,
  because there is no multi-node host to verify
  placement against.
- `WorkerPool::affinity()` reports the pinned cores,
  or `None` for an unpinned pool (created with `new` /
  `new_for_config`, whose behavior is unchanged).
- New example `crates/rci-scheduler/examples/
  affinity_report.rs`: prints the NUMA nodes from
  `rci_hardware::discover`, builds a pool pinned to
  node 0's cores, runs tasks reporting `sched_getcpu`,
  and asserts every task ran on the node's cores.

### Slice 3 verification (2026-12-05)

- fmt / check / clippy (`-D warnings`) clean, host and
  AArch64 targets. One clippy fix en route: `map_or`
  in the spawn loop → `map(...).unwrap_or(true)`.
- rci-scheduler: **18 tests pass, 0 fail** (was 11; +7
  are the affinity/NUMA tests), x86-64 debug, stable
  across repeated runs. **AArch64 qemu: 18 pass, 0
  fail** — `sched_setaffinity` works under qemu-user,
  so the pinning tests run there too.
- Full workspace, release: **338 tests pass, 0 fail**
  (was 331 at Slice 2; +7 are the Slice 3 tests).
  Full workspace, debug: 318 pass, 20 fail — all 20
  are the known Slice 2 admission failures in the
  rci-model suite (`InsufficientMemory`, required
  642,918,656, available ~490 MB during that run vs
  the 613 MiB bound). The same 20 tests passed in the
  release run minutes later, and a standalone debug
  re-run of the model suite passed **33/33** — the
  machine's `MemAvailable` had recovered to 5.8 GiB
  by then. This is the same fluctuating-`MemAvailable`
  race as under qemu, now observed on x86-64 too: the
  fresh VM after a replacement runs with only ~480 MB
  available (no large process; the gap is host-side,
  not reclaimable from inside — `drop_caches` is
  read-only and the cache is only ~500 MB). It is not
  a Slice 3 regression: Slice 3 touched only
  rci-scheduler, and the failing tests are all
  `create_session` admission in rci-model. It does
  strengthen the pending design decision (the
  256-token AArch64 test scope, or relaxing the
  bound) — the bound now bites on x86-64 as well when
  the VM is freshly replaced.
- Unsafe blocks: **43 (was 42)**. The one new block
  is `pin_current_thread`'s `sched_setaffinity` call;
  it carries its safety case in a comment at the
  block and is inventoried as item 8 in
  `docs/UNSAFE_POLICY.md` (count updated 42 → 43).
- One test bug of Dash's, found and fixed: the first
  version of `pool_with_affinity_pins_workers_to_cores`
  asserted the observed CPU set equals the pinned
  set after a flood of 200 tiny tasks — it passed
  alone but failed in the full run, because one
  worker can drain the whole queue before the other
  runs. Exact per-core coverage is now proven with
  two slow (100 ms) tasks submitted back-to-back
  (the first occupies one worker, so the second must
  run on the other); the 200-task flood asserts only
  the subset property, which pinning guarantees.

### Slice 3 single-node verification (2026-12-05, affinity_report)

- 1 NUMA node, cpus [0, 1, 2, 3], 8,319,602,688 bytes.
  Pool pinned to [0, 1, 2, 3]; tasks ran on CPUs {0, 1};
  "placement verified: every task ran on node 0's
  cores". The outcome on this VM is "single node, no
  placement", verified from the hardware report. The
  roadmap's multi-node NUMA verification cannot run
  here and is not claimed.

### Slice 3 verification saga (environmental, not code)

- The VM was replaced twice during Slice 3
  verification. The first full sweep died mid-run at
  25 suites / 123 passed / 0 failed; the replacement
  took the cross toolchain with it, and the OS-intent
  replay was still holding the apt lock, so the
  reinstall retried until the lock cleared.
- The reinstall itself needed a fix: `gcc-aarch64-
  linux-gnu` + `qemu-user` alone left the linker
  without `Scrt1.o` / `crti.o` (`libc6-dev-arm64-cross`
  was not installed — the first qemu scheduler run
  failed at link time). Installing
  `libc6-dev-arm64-cross` explicitly fixed it; future
  reinstalls after a VM replacement must include all
  three packages.

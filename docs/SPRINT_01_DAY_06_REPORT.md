# Sprint 01 — Day 6 Report

Date: 2026-12-01
Scope: Memory foundation (`rci-memory`, Sprint 01 Day 6)
Status: **Done.**

## What was done

Implemented the memory foundation in `rci-memory`.

- `src/mmap.rs` — `MappedFile`: read-only mmap of a model
  file, zero-copy `as_bytes()`, bounds-checked `slice()`,
  and a `preload` option (a `MADV_WILLNEED` hint via
  memmap2's safe `advise`, not a residency guarantee).
  Empty files map to an empty slice; missing files and
  failed maps are `MemoryError::Io`.
- `src/buffer.rs` — `AlignedBuffer`: owned zero-filled
  buffer aligned to 1..=4096 (power of two), built by
  over-allocating a `Vec<u8>` and starting at an aligned
  offset. Safe Rust, no `unsafe`.
- `src/workspace.rs` — `Workspace`: fixed-size bump
  allocator for one inference pass's scratch. `alloc`
  returns a byte range, `slice`/`slice_mut` only expose
  allocated ranges, `reset` reclaims everything at once,
  `peak_used` tracks the high-water mark. Exhaustion is
  `MemoryError::WorkspaceExhausted`, never a panic.
- `src/arena.rs` — `Arena` prototype: chunked bump arena
  for long-lived allocations, addressed by stable
  `ArenaHandle` (chunk, offset, length) that stays valid
  as the arena grows. Chunks start at 64 KiB and double
  up to 16 MiB; larger single allocations get a dedicated
  chunk. Nothing is freed individually.
- `src/metrics.rs` — `MemoryMetrics` counters and
  `MemorySnapshot` (mapped bytes, workspace capacity/
  peak, arena bytes/allocated).
- `src/admission.rs` — `estimate` / `check_admission`:
  model bytes + workspace bytes + a documented 64 MiB
  overhead for runtime, metadata and tokenizer, compared
  with system available memory from `rci-hardware`
  (`/proc/meminfo` `MemAvailable`). Unknown availability
  is reported as `fits == false` with no margin, not
  silently assumed to fit.
- `examples/memory-report.rs` — prints a file's size,
  available memory, required bytes, margin and fit.

## Safety note

Only the mmap wrapper uses `unsafe`: memmap2's `map` is
an unsafe call because the underlying file could change
while mapped. The mapping is read-only and the file is
opened by us. Every other module is safe Rust.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-memory` | Pass — 6 integration + 2 property = 8 |
| `cargo test --workspace` | Pass, no failures |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-memory --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |
| `memory-report` on the Day 5 fixture file | Pass — 264-byte file fits, margin ~1.46 GB on this machine |

## Tests

- Aligned buffers at 1/2/16/64/256/4096 with address
  checks, zero-fill, empty buffer, and invalid
  alignments (0, 3, 8192) rejected.
- Workspace: allocation alignment in absolute terms,
  bounds and unallocated-range rejection, exhaustion as
  a controlled error, alignment above the workspace
  alignment rejected, reset and peak tracking.
- Arena: 100 allocations survive growth, a 20 MiB
  allocation gets a dedicated chunk, foreign handles
  return `None`.
- Mmap: 100,000-byte file reads back byte-for-byte,
  sub-range and reversed-range errors, empty file,
  missing file, preload.
- Admission: fits / does not fit / unknown availability,
  `check_admission` accepts a tiny model and rejects a
  huge one on this machine.
- Property tests: workspace allocations never overlap
  and never exceed capacity; arena allocations are
  readable with the bytes written.

## Issues found and fixed during verification

1. **Type error in the arena** (`Some(&last)` on an
   `Option<usize>`): corrected to `Some(last)`.
2. **Clippy `reversed_empty_ranges`** on the test that
   deliberately passes `20..10` to `slice`: the range
   is now built from variables, so the test still
   exercises the rejection without a literal the lint
   can flag.

## Known limitations

- The arena is a prototype: no per-allocation free, no
  NUMA placement, no reuse of freed chunks. It is the
  starting point for the runtime's allocator in M2, not
  the finished design.
- Preload is a hint; `MappedFile` does not (and cannot)
  guarantee pages are resident.
- The 64 MiB admission overhead is a planning estimate,
  not measured; it will be calibrated against real
  models in M2.

## Next step

Day 7 — Kernel registry (`rci-kernels` registry):
candidate trait/descriptor, scalar registration,
feature eligibility, deterministic fallback, selection
report.

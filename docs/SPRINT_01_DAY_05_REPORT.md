# Sprint 01 — Day 5 Report

Date: 2026-12-01
Scope: GGUF parser (`rci-gguf`, Sprint 01 Day 5)
Status: **Done.**

## What was done

Implemented a validating GGUF parser in `rci-gguf`. Model
files are untrusted input: every count, length and offset is
bounded and checked before any allocation or access. No
`unsafe` code in this crate.

- `src/types.rs` — `GgufFile`, `TensorInfo`, `MetadataKv`,
  `MetadataValue`, `GgufType`. Format facts verified
  against the GGUF specification and ggml's type tables
  before coding (see below).
- `src/reader.rs` — bounded little-endian cursor; every
  read checks the remaining length first. Truncation is an
  error, never a panic or out-of-bounds read.
- `src/parser.rs` — `parse(&[u8])`: header, metadata block,
  tensor directory, then validation of offsets, dimensions,
  alignment and data ranges against the file length.
- `src/error.rs` — typed `GgufError` for every rejection.
- `examples/inspect-model.rs` — prints version, alignment,
  data start, architecture, all metadata, all tensors with
  file ranges, and any trailing bytes after the last tensor.

## Format decisions (verified, not assumed)

- Header is 24 bytes: magic `GGUF`, version u32,
  tensor_count u64, metadata_kv_count u64.
- **Versions 2 and 3 only.** Version 1 used 32-bit counts
  and is extinct; big-endian v3 files carry no flag and
  are not supported (readers assume little-endian).
- Strings are u64 length + UTF-8, no NUL. Metadata keys
  must be ASCII, hierarchical `lower_snake_case` segments,
  at most 65,535 bytes (per the spec).
- Metadata value tags 0–12 as specified; BOOL must be
  0/1; arrays are one-dimensional (array-of-arrays rejected).
- `general.alignment` is a multiple of 8, 32 when absent.
- Tensor offsets are relative to the data area start
  (after alignment padding) and must be multiples of the
  alignment.
- ggml type ids 0–30 mapped, with block sizes from ggml
  (e.g. Q4_0 18/32, Q8_0 34/32, Q4_K 144/256, Q6_K
  210/256, IQ4_XS 136/256). Removed types Q4_2/Q4_3 and
  unknown ids are rejected, never reinterpreted.

## Parser limits (documented in code)

Max metadata KV 100,000; max tensors 100,000; max key
65,535 bytes; max value string 1 MiB; max array 1,000,000
elements; max dimensions 8; max alignment 4,096. Counts
and lengths are checked *before* the allocation they
would drive — a header claiming `u64::MAX` tensors or a
string claiming `u64::MAX` bytes is rejected without
allocating.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-gguf` | Pass — 9 integration + 2 property + 1 doctest = 12 |
| `cargo test --workspace` | Pass, no failures (33 suites, two consecutive runs) |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-gguf --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |
| `inspect-model` on an independently built fixture file (Python) | Pass — correct version, tensors and file ranges |

## Tests

- Valid fixture: v3 file with 5 metadata entries
  (architecture, alignment, context length, name, a
  string array of tokenizer tokens) and two tensors
  (F32 `[4,2]`, F16 `[4]`), asserting every field and
  the tensor file ranges.
- Malformed fixtures, each asserting the specific error:
  empty/short files, bad magic, versions 1 and 99,
  truncation at six different cut points, huge
  counts/lengths, unknown value type, invalid bool,
  array-of-arrays, invalid and duplicate keys, unknown
  and removed tensor types, zero dimension, Q4_0 with
  10 elements (not a whole number of blocks), duplicate
  tensor name, unaligned offset, tensor data past EOF.
- Property tests: arbitrary bytes and arbitrary
  truncations never panic the parser.

## Issues found and fixed during verification

1. **Doctest read a nonexistent file.** The lib.rs
   example called `fs::read("model.gguf")`. Replaced
   with an in-memory minimal header that parses.
2. **Clippy `manual_contains`.** `dimensions.iter().any(|&d| d == 0)`
   became `dimensions.contains(&0)`.
3. **Unused `serde_json` dependency.** The parser uses
   `serde` (derive) but never `serde_json`; removed it
   rather than keeping a dead dependency.

## Known limitations

- Tensor data is not accessed or decoded (Day 6: mmap
  loader; M2: dequantization).
- Tensor offsets are validated for alignment and bounds
  but not checked for overlap or for matching the
  sequential packed layout llama.cpp enforces.
- Trailing bytes after the last tensor are reported by
  `trailing_bytes()`, not rejected — the format does not
  forbid them, and rejecting them would break files
  with legitimate trailing data.
- No big-endian support.

## Next step

Day 6 — Memory foundation (`rci-memory`): mmap loader,
aligned allocation, tensor buffers, zero-copy views.

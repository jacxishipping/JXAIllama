# Sprint 01 — Day 3 Report

Date: 2026-12-01
Scope: Tensor foundation (`rci-tensor`, Sprint 01 Day 3)
Status: **Done.**

## What was done

Implemented `rci-tensor` as a real crate:

- `src/dtype.rs` — `DType`: F32, F64, F16, BF16, I8, I16, I32,
  I64, U8, U32, Q4_0, Q8_0. `element_size_bytes()` returns
  `None` for quantized types; `quant_block()` gives the GGUF
  block descriptor: Q4_0 = 32 elements / 18 bytes per block
  (2-byte FP16 scale + 16 packed bytes), Q8_0 = 32 / 34.
  Metadata and validation only — no decoding yet.
- `src/shape.rs` — `TensorShape` (max rank 8), checked
  `num_elements()`, row-major `contiguous_strides()`,
  `TensorLayout` (Contiguous / Strided), `max_element_offset()`.
- `src/desc.rs` — `TensorDesc`: dtype, shape, strides, layout,
  alignment (power of two, 1..=4096). `contiguous()` and
  `strided()` constructors, `validate()`, `byte_length()` and
  `offset_for()` / `byte_offset_for()`, all with checked
  arithmetic. Contiguous byte length is `elements * size`
  (or `blocks * block_bytes` for quantized); strided byte
  length is `(max_offset + 1) * size`. Quantized tensors must
  be contiguous and have a whole number of blocks.
- `src/error.rs` — typed `TensorError` (thiserror): rank,
  overflow, stride mismatch/overflow, quantized mismatch,
  byte-length mismatch, misaligned, invalid alignment,
  index out of bounds, dtype mismatch, not contiguous.
- `src/view.rs` — `TensorView` / `TensorViewMut`: construction
  validates descriptor, byte length and pointer alignment.
  Typed contiguous slices (F32, F16, BF16, I32) via bytemuck;
  `element_bytes()` / `get_f32()` / `set_f32()` bounds-checked;
  `quant_block_bytes()` exposes blocks, never plain slices.
- `src/tensor.rs` — owned `Tensor`: zero-filled or from exact
  bytes, stored in an over-allocated `Vec<u8>` so the data
  slice always starts at an aligned address. Safe Rust only —
  no `unsafe` code in this crate.
- Tests: 17 integration tests in `tests/tensor.rs` and 5
  proptest property tests in `tests/property.rs` (shape
  products vs u128, contiguous strides, offset bounds,
  strided byte length), plus the lib doctest.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all --check` | Pass |
| `cargo check --workspace` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| `cargo test -p rci-tensor` | Pass — 17 integration + 5 property + 1 doctest = 23 |
| `cargo test --workspace` | Pass, no failures |
| `cargo check --workspace --target aarch64-unknown-linux-gnu` | Pass |
| `cargo clippy -p rci-tensor --target aarch64-unknown-linux-gnu -- -D warnings` | Pass |

## Issues found and fixed during verification

1. **`half::f16` / `bf16` are not `bytemuck::Pod` by default.**
   The `half` crate gates that behind its optional `bytemuck`
   feature. Enabled it in the workspace dependency
   (`half = { version = "2", features = ["bytemuck"] }`); the
   lock gains `bytemuck_derive`.
2. **`TensorView` cannot derive `Copy`.** Its `TensorDesc`
   field contains `Vec`s. Removed `Copy`, kept `Clone`.
3. **A test bug, not a code bug.** My strided test claimed
   shape `[2, 3]`, strides `[10, 1]` needs 14 elements; the
   true max offset is `1*10 + 2*1 = 12`, so 13 elements.
   The property test (max offset + 1) already had it right.
   Fixed the test expectation.

## Known limitations

- No compute kernels yet — Day 3 is metadata and access only.
- Quantized support is metadata/validation only; block
  decoding lands in M4. Strided quantized layouts are
  rejected explicitly.
- `IndexOutOfBounds` and `IndexCountMismatch` error variants
  exist for callers; `offset_for()` itself returns `None`
  (its `Option` API predates the error type) — the variants
  will be used by the graph/runtime layers.
- Unused-dependency warnings remain on the still-skeleton
  crates (Day 1 known limitation); `rci-tensor` itself now
  uses its dependencies.

## Next step

Day 4 — Scalar reference operations (`rci-kernels`):
FP32 elementwise, dot product, scalar GEMM/GEMV, RMSNorm
reference, numerical test fixtures.

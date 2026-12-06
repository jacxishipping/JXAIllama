# Unsafe-Code Policy

## Unsafe-code inventory (audited M6 Slice 3, 2026-12-05)

Exactly forty-three `unsafe` blocks exist in the workspace:

1. `crates/rci-memory/src/mmap.rs`: the `memmap2`
   `MmapOptions::map` call, which is an `unsafe fn` in
   memmap2 0.9.12. Its safety case: the file is opened
   read-only, the mapping is read-only, and the returned
   `Mmap` is only exposed through bounds-checked slices
   (`MappedFile::slice`).
2. `crates/rci-kernels/src/avx2.rs` — eight blocks, all in
   the AVX2 F32 kernels (M3 Slice 2). Each block carries
   its 6-point safety case in a comment at the block; the
   cases are summarised here:
   - `dot_avx2` call site (line ~99) and `dot_avx2_inner`
     vector loop + horizontal reduction (line ~129):
     pointers are the borrowed `a`/`b` slices (lengths
     checked equal, empty handled before); the loop runs
     only while `i + 8 <= n`; only unaligned
     `loadu`/`storeu` are used (no 32-byte alignment
     assumed); `a`/`b` are only read; `avx2`+`fma` were
     just confirmed with `is_x86_feature_detected!` (and
     by the registry's `FeatureSet` check before
     dispatch); pure function over caller-owned slices.
   - `rmsnorm_avx2` call site (line ~206) and
     `rmsnorm_avx2_inner` sum-of-squares + scale passes
     (line ~240): slice lengths checked equal (`weight`
     optional, same length when present); vector loops
     run only while `i + 8 <= n`; unaligned loads/stores
     only; `x`/`weight` only read, `out` written
     lane-wise after the corresponding `x` lane was
     loaded and after the sum pass completed, so in-place
     use is safe; `avx2` (no FMA) confirmed with
     `is_x86_feature_detected!` (and by the registry
     before dispatch); pure function over caller-owned
     slices.
   - `gemv_avx2` call site (line ~326) and
     `gemv_avx2_inner` per-row dot products (line ~369):
     lengths checked against `m`/`n` (zero sizes handled
     before, `beta` applied to `y`); row `i` loads stay
     inside row `i` and inside `x`; unaligned loads
     only; `a`/`x` only read, each `y[i]` written once
     after its row dot product; `avx2`+`fma` confirmed
     with `is_x86_feature_detected!` (and by the registry
     before dispatch); pure function over caller-owned
     slices.
   - `gemm_avx2` call site (line ~444) and
     `gemm_avx2_inner` tiled loop (line ~489): lengths
     checked against `m`/`k`/`n` (zero sizes handled
     before, `beta` applied to `c`); each 8-lane `B`
     load stays inside row `p` and each `C` load/store
     inside row `i`; unaligned loads/stores only; `a`/`b`
     only read, each `C` tile written once after its
     accumulation over `k`; `avx2`+`fma` confirmed with
     `is_x86_feature_detected!` (and by the registry
     before dispatch); pure function over caller-owned
     slices.

   In every case the `#[target_feature]` inner function is
   an `unsafe fn` called only from its public wrapper after
   the wrapper confirmed the features at runtime, and the
   public wrappers themselves fall back to the scalar
   kernel when the features are not usable — so an AVX2
   kernel can never execute an optional instruction the
   machine does not support.
3. `crates/rci-quant/src/gemv.rs` — two blocks, in the AVX2
   Q8_0 quantized GEMV (M3 Slice 3). Each block carries
   its 6-point safety case in a comment at the block; the
   cases are summarised here:
   - `quantized_gemv_avx2` call site: pointers are the
     borrowed `weight`/`x`/`y` slices (lengths validated
     by `validate`, `cols` a multiple of 32 for Q8_0, so
     no tail); only unaligned `loadu`/`storeu` are used
     inside (no 32-byte alignment assumed for the
     mmap-backed weight bytes); `weight`/`x` are only
     read, each `y[j]` is written once after its dot
     product; `avx2`+`fma` were just confirmed with
     `is_x86_feature_detected!` (and by the `FeatureSet`
     dispatch before `quantized_gemv` reaches here);
     pure function over caller-owned slices.
   - `quantized_gemv_q8_0_avx2_inner` per-row
     dequantize-and-dot loop: every block's 2 scale
     bytes and 32 int8 bytes stay inside its row
     (`rows * row_bytes == weight.len()`, validated);
     each 8-lane `x` load stays inside its 32-element
     block; the F16 scale is read from the block head
     with plain byte reads; `buf` is a stack array of
     exactly 8 `f32`; `weight`/`x` only read, `y[j]`
     written once per row; `avx2`+`fma` confirmed by the
     caller (see above); no shared mutable state.
4. `crates/rci-kernels/src/neon.rs` — eight blocks, all in
   the NEON F32 kernels (M3 Slice 4). Each block carries
   its 6-point safety case in a comment at the block; the
   cases are summarised here:
   - `dot_neon` call site and `dot_neon_inner` vector
     loop + horizontal reduction: lengths checked equal
     (empty handled before); the loop runs only while
     `i + 4 <= n`; only unaligned `vld1q_f32` loads
     (no 16-byte alignment assumed); `a`/`b` only read;
     `neon` confirmed with `is_aarch64_feature_detected!`
     (and by the registry's `FeatureSet` check before
     dispatch); NEON is part of the AArch64 base ISA;
     pure function over caller-owned slices.
   - `rmsnorm_neon` call site and `rmsnorm_neon_inner`
     sum-of-squares + scale passes: slice lengths checked
     equal (`weight` optional, same length when present);
     vector loops run only while `i + 4 <= n`; unaligned
     loads/stores only; `x`/`weight` only read, `out`
     written lane-wise after the corresponding `x` lane
     was loaded and after the sum pass completed, so
     in-place use is safe; `neon` confirmed with
     `is_aarch64_feature_detected!` (and by the registry
     before dispatch); pure function over caller-owned
     slices.
   - `gemv_neon` call site and `gemv_neon_inner` per-row
     dot products: lengths checked against `m`/`n` (zero
     sizes handled before, `beta` applied to `y`); row
     `i` loads stay inside row `i` and inside `x`;
     unaligned loads only; `a`/`x` only read, each `y[i]`
     written once after its row dot product; `neon`
     confirmed with `is_aarch64_feature_detected!` (and
     by the registry before dispatch); pure function over
     caller-owned slices.
   - `gemm_neon` call site and `gemm_neon_inner` tiled
     loop: lengths checked against `m`/`k`/`n` (zero sizes
     handled before, `beta` applied to `c`); each 4-lane
     `B` load stays inside row `p` and each `C`
     load/store inside row `i`; unaligned loads/stores
     only; `a`/`b` only read, each `C` tile written once
     after its accumulation over `k`; `neon` confirmed
     with `is_aarch64_feature_detected!` (and by the
     registry before dispatch); pure function over
     caller-owned slices.

   In every case the `unsafe fn` inner function is called
   only from its public wrapper after the wrapper
   confirmed `neon` at runtime, and the public wrappers
   themselves fall back to the scalar kernel when NEON is
   not usable.
5. `crates/rci-kernels/src/avx512.rs` — two blocks, in the
   AVX-512 F32 GEMM (M3 Slice 2 AVX-512 variant; summary
   merged here from `docs/M3_AVX512_UNSAFE.md`). Each block
   carries its 6-point safety case in a comment at the
   block; the cases are summarised here:
   - `gemm_avx512` call site and `gemm_avx512_inner`
     tiled loop: lengths checked against `m`/`k`/`n`
     (zero sizes handled before, `beta` applied to `c`);
     each 16-lane `B` load stays inside row `p`
     (`p*n + j + 15 < (p+1)*n <= k*n`) and each `C`
     load/store inside row `i`
     (`i*n + j + 15 < (i+1)*n <= m*n`); only unaligned
     `loadu`/`storeu` are used (no 64-byte alignment
     assumed); `a`/`b` only read, each 16-wide `C` tile
     written once after its accumulation over `k`;
     `avx512f`+`avx512bw`+`avx512vl`+`fma` confirmed with
     `is_x86_feature_detected!` (and by the registry's
     `FeatureSet` check before dispatch); pure function
     over caller-owned slices. The public wrapper falls
     back to the scalar kernel when AVX-512/FMA are not
     usable.
6. `crates/rci-quant/src/neon.rs` — three blocks, in the NEON
   Q8_0 quantized GEMV (M3 Slice 4). Each block carries
   its 6-point safety case in a comment at the block; the
   cases are summarised here:
   - `i8x16_to_f32x4` conversion helper body (line ~63): a
     pure register operation — it widens one 16-lane int8
     NEON vector to four f32 vectors through i16/i32. It
     touches no memory and has no preconditions beyond the
     caller's NEON availability (established by
     `quantized_gemv_q8_0_neon`). The explicit `unsafe`
     block is required because the widening intrinsics are
     `unsafe fn` (an `unsafe fn` body is safe by default).
   - `quantized_gemv_q8_0_neon` call site: pointers are
     the borrowed `weight`/`x`/`y` slices (lengths
     validated); only unaligned `vld1q_s8`/`vld1q_f32`
     loads are used inside (no 16-byte alignment
     assumed); `weight`/`x` only read, each `y[j]`
     written once after its row dot product; `neon`
     confirmed with `is_aarch64_feature_detected!`
     (and by the dispatch in `quantized_gemv`, which
     runs only on AArch64 builds); NEON is part of the
     AArch64 base ISA; pure function over caller-owned
     slices.
   - `quantized_gemv_q8_0_neon_inner` per-row, per-block
     dequantize-and-dot loop: each row slice and each
     34-byte block slice is in bounds (validated
     lengths); the two int8 loads read block offsets
     2..18 and 18..34; each `x` load stays inside its
     32-element block; unaligned loads only; `weight`/`x`
     only read, `y[j]` written once per row; with
     `cols == 0` there are no blocks and `y[j]` is set
     to `0.0`, matching the scalar kernel; `neon`
     confirmed by the caller (see above); no shared
     mutable state.
7. `crates/rci-quant/src/dot.rs` — four blocks, in the AVX2
   Q8_0 dot products (M4 Slice 2); `crates/rci-quant/src/
   gemm.rs` — eight blocks, in the AVX2 Q8_0 GEMM (M4 Slice
   3) and the AVX2/AVX-512 tiled GEMMs (M5 Slice 3);
   `crates/rci-quant/src/neon.rs` — six further blocks,
   in the NEON Q8_0 dot products and GEMM (M4 Slices 2–3).
   Each block carries its 6-point safety case in a comment
   at the block; the cases are summarised here:
   - `dot_q8_0_avx2_qq`/`dot_q8_0_avx2_qf` call sites and
     inner loops: `a`/`b` block slices are validated to
     the exact expected length (`blocks * 34`) before
     dispatch; per-block widening reads only block
     offsets 2..34; the `x` loads in the `qf` variant
     stay inside their 32-element block; only unaligned
     `loadu` is used; `avx2`+`fma` confirmed with
     `is_x86_feature_detected!` (and by the dispatch,
     which checks the same features); pure functions
     over caller-owned slices.
   - `gemm_q8_0_avx2` call site and inner loop: row
     slices are validated to `cols * 34 / 32` bytes and
     `x`/`y` to their matrix sizes; the 32-element stack
     buffer `w_buf` is written by four 8-lane stores
     and read back by 8-lane broadcasts — never
     indexed out of bounds; `avx2`+`fma` confirmed as
     above; `y` rows are written once per `(i, j)` tile
     and the alpha/beta accumulation is in registers.
   - `gemm_q8_0_avx2_tiled` / `gemm_q8_0_avx512` call
     sites, tiled inner loops and the AVX-512 dequant
     helper (M5 Slice 3, five blocks): validated
     lengths as above, plus the tileability
     precondition (`rows % 4 == 0`, `n % 16 == 0` AVX2
     / `n % 32 == 0` AVX-512) checked by the wrapper
     before the inner call, so every `j0 + r` and
     `c0 + 8/16` index is in bounds; the 4 x 32 stack
     buffer `w_buf` is written by 8-/16-lane stores
     and read back by broadcasts; each `y` element is
     written once, after its accumulation over all
     k-blocks is complete; `avx2`+`fma` /
     `avx512f`+`fma` confirmed with
     `is_x86_feature_detected!` (and by the dispatch);
     `weight`/`x` only read.
   - NEON dot/GEMM call sites and inner functions:
     same shape as the NEON GEMV case (item 6) —
     `vld1q_s8`/`vld1q_f32` unaligned loads inside
     validated block slices, `vst1q_f32` to the fixed
     32-element `w_buf` in the GEMM, `neon` confirmed
     by the caller and by the AArch64-only dispatch.
8. `crates/rci-scheduler/src/pool.rs` — one block, in
   `pin_current_thread` (M6 Slice 3), the
   `sched_setaffinity` wrapper that pins a worker to
   its core. The block carries its safety case in a
   comment at the block; summarised here: the
   `cpu_set_t` is a stack local (valid, aligned,
   unaliased for the whole call); `core` was validated
   `< CPU_SETSIZE` by `WorkerPool::with_affinity`
   before any worker was spawned, so `CPU_SET` cannot
   write out of bounds; no optional instruction is
   involved (plain syscall); `sched_setaffinity(0,
   ...)` affects only the calling thread. The other
   `unsafe` uses in the crate are the `sched_getcpu`
   calls in the tests and in the `affinity_report`
   example, both argument-free reads of the calling
   thread's CPU.

   No other crate contains `unsafe` — rci-tensor, rci-gguf,
   rci-hardware and rci-bench are safe Rust throughout.
   Every future `unsafe` block must be added to this
   inventory with its safety case at the same time it lands.

## Scope

Unsafe code is permitted only in small, audited modules, such as:

- SIMD intrinsics and architecture-specific kernels.
- `mmap` access.
- Specialised pointer-based kernels.

It is not permitted as a shortcut for ordinary logic, parsing, or
error handling. Safe Rust is the default everywhere else.

## Required documentation for every `unsafe` block

Each `unsafe` block must document, in a comment at the block:

1. Pointer validity — why every pointer dereferenced is valid.
2. Length and bounds invariants — why every access is in bounds.
3. Alignment requirements — and how they are established.
4. Aliasing assumptions — what may and may not alias.
5. CPU feature preconditions — which feature must have been confirmed
   by runtime dispatch, and where that check happens.
6. Thread-safety assumptions — what is `Send` / `Sync` and why.

## Review and testing

- Unsafe code changes require review before merge.
- Every optimized kernel must be validated against its scalar
  reference implementation (differential tests).
- Run Miri on applicable safe abstractions and sanitizer-enabled
  tests where supported.
- Baseline-compatible binaries: specialised functions must be
  isolated behind runtime dispatch. An ineligible optimized candidate
  must never be selected, and the scalar fallback must always work.

## Forbidden

- Executing an optional instruction without confirming hardware
  presence, OS enablement, compiled availability, and runtime
  usability.
- Unsafe vector loads without proving bounds and alignment.
- Labelling a scalar fallback as SIMD, or inferring a kernel was
  used from build flags alone. Record the runtime dispatch decision.

//! NEON Q8_0 quantized GEMV (AArch64 only).
//!
//! M3 Slice 4. The optimized counterpart of the scalar
//! [`crate::gemv::quantized_gemv`] for `Q8_0`: per output
//! row, each 32-element block is dequantized straight into
//! NEON registers (F16 scale → F32, 32 int8 → 32 F32 via
//! widening) and FMA-dotted with `x`. No row-sized F32
//! scratch expansion is needed — the public
//! [`quantized_gemv_q8_0_neon`] takes no scratch buffer.
//!
//! The dequantized values are exact (only the dot order
//! changes), so the tolerance vs the scalar quantized GEMV
//! is the same 1e-4 relative bound as the F32 NEON kernels.
//!
//! The public function is a *safe* wrapper: it validates
//! its inputs exactly like the scalar kernel, then checks
//! `neon` with `is_aarch64_feature_detected!` and falls
//! back to the scalar implementation when the feature is
//! not usable. NEON is part of the AArch64 base ISA, so the
//! check always succeeds on AArch64 hardware; it is kept so
//! the structure — and the safety case — matches the AVX2 /
//! NEON F32 kernels.
//!
//! `unsafe` blocks in this module are audited in
//! `docs/M3_NEON_UNSAFE.md` (to be merged into
//! `docs/UNSAFE_POLICY.md` by the M3 coordinator); each
//! carries its 6-point safety case in a comment at the
//! block.

use std::arch::aarch64::{
    float32x4_t, int8x16_t, vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_high_s8,
    vget_high_s16, vget_low_s8, vget_low_s16, vld1q_f32, vld1q_s8, vmlaq_n_f32, vmovl_s8,
    vmovl_s16, vmulq_n_f32, vst1q_f32,
};

use half::f16;
use rci_tensor::DType;

use crate::decode::{BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES, row_bytes};
use crate::error::QuantError;

/// Whether NEON is usable on this CPU right now. NEON is
/// mandatory on AArch64, so this is always true there; the
/// check keeps the kernel wrapper structure uniform (confirm
/// the feature at runtime, fall back to scalar otherwise).
fn neon_usable() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

/// Convert one 16-lane int8 NEON vector to four f32 vectors
/// (lanes 0–3, 4–7, 8–11, 12–15), widening through i16/i32.
///
/// # Safety
///
/// This is a pure register operation: it touches no memory
/// and has no preconditions beyond the caller's NEON
/// availability (established by
/// [`quantized_gemv_q8_0_neon`]).
unsafe fn i8x16_to_f32x4(v: int8x16_t) -> [float32x4_t; 4] {
    // The intrinsics below are `unsafe fn`, so they need an
    // explicit block even inside this `unsafe fn` (an `unsafe
    // fn` body is safe by default).
    unsafe {
        let lo = vmovl_s8(vget_low_s8(v));
        let hi = vmovl_s8(vget_high_s8(v));
        [
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))),
        ]
    }
}

/// NEON Q8_0 quantized GEMV: `y = W x` where `W` is a
/// `rows x cols` weight in ggml Q8_0 layout. Same contract
/// as [`crate::gemv::quantized_gemv`] for `DType::Q8_0`:
/// `cols` must be a multiple of 32, `weight` must hold
/// exactly `rows * row_bytes(Q8_0, cols)` bytes, `x`
/// exactly `cols` elements, `y` exactly `rows` elements.
/// Zero sizes behave like the scalar kernel (every output
/// is `0.0`). No scratch buffer is needed. Falls back to
/// the scalar kernel when NEON is not usable on this
/// machine.
///
/// # Errors
///
/// [`QuantError`] exactly as the scalar `quantized_gemv`
/// reports for Q8_0.
pub fn quantized_gemv_q8_0_neon(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), QuantError> {
    if !cols.is_multiple_of(BLOCK_ELEMENTS) {
        return Err(QuantError::ColsNotMultipleOfBlock {
            dtype: DType::Q8_0,
            cols,
        });
    }
    // `row_bytes` returns `None` only on overflow
    // (quantized cols are already known to be a whole
    // number of blocks); report the saturated value rather
    // than panicking, as the scalar kernel does.
    let Some(rb) = row_bytes(DType::Q8_0, cols) else {
        return Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "weight data",
            expected: usize::MAX,
            got: weight.len(),
        });
    };
    let expected_weight = rows.saturating_mul(rb);
    if weight.len() != expected_weight {
        return Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "weight data",
            expected: expected_weight,
            got: weight.len(),
        });
    }
    if x.len() != cols {
        return Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "input vector",
            expected: cols,
            got: x.len(),
        });
    }
    if y.len() != rows {
        return Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "output vector",
            expected: rows,
            got: y.len(),
        });
    }
    if !neon_usable() {
        // Never taken on AArch64 hardware (NEON is
        // mandatory), but keeps the contract total: the
        // scalar path needs a scratch buffer, so allocate
        // one for the fallback.
        let mut scratch = vec![0.0_f32; cols];
        return crate::gemv::quantized_gemv(DType::Q8_0, weight, rows, cols, x, y, &mut scratch);
    }
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // 1. Pointer validity: `weight`, `x` and `y` are
    //    borrowed slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..rows * row_bytes(Q8_0, cols)` in `weight`,
    //    `0..cols` in `x`, `0..rows` in `y` (lengths
    //    checked above).
    // 3. Alignment: all loads inside are unaligned
    //    (`vld1q_s8`/`vld1q_f32`); `&[u8]` / `&[f32]` give
    //    1- / 4-byte alignment, which is all they need.
    // 4. Aliasing: `weight` and `x` are shared borrows and
    //    only read; `y` is a unique borrow, written once
    //    per row after its row dot product is complete.
    // 5. Feature preconditions: `neon` was just confirmed
    //    with `is_aarch64_feature_detected!` above (and by
    //    the dispatch in `quantized_gemv` running only on
    //    AArch64 builds). NEON is also part of the AArch64
    //    base ISA.
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { quantized_gemv_q8_0_neon_inner(weight, rows, cols, x, y) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU (see [`quantized_gemv_q8_0_neon`]); `weight`,
/// `x` and `y` must have the lengths the dimensions require
/// for Q8_0, and `cols` must be a multiple of 32.
unsafe fn quantized_gemv_q8_0_neon_inner(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let blocks = cols / BLOCK_ELEMENTS;
    let rb = blocks * Q8_0_BLOCK_BYTES;
    // SAFETY (NEON per-row, per-block dequantize + FMA dot):
    // 1. Pointer validity: `weight`, `x` and `y` are
    //    borrowed slices, valid for their lengths and alive
    //    for the whole call; every `vld1q_*` pointer is
    //    derived from one of those slices.
    // 2. Bounds: `j < rows` and `rows * rb` did not
    //    overflow (checked by the caller), so each row
    //    slice `j*rb..(j+1)*rb` and each 34-byte block
    //    slice inside it are in bounds; the two int8 loads
    //    read offsets 2..18 and 18..34 of the block; each
    //    `x` load reads `b*32 + g*4 .. +4` with
    //    `b < blocks`, `g < 8`, so it stays inside `x`
    //    (`< cols`); `y[j]` is written once per row with
    //    `j < rows`. With `cols == 0` there are no blocks
    //    and `y[j]` is set to `0.0`, matching the scalar
    //    kernel.
    // 3. Alignment: only unaligned loads (`vld1q_s8`,
    //    `vld1q_f32`) are used; no 16-byte alignment is
    //    assumed.
    // 4. Aliasing: `weight` and `x` are only read; `y` is
    //    a unique borrow, and each `y[j]` is written only
    //    after its row's dot product (which reads
    //    `weight`/`x` only) is complete.
    // 5. Feature preconditions: this function is only
    //    called from [`quantized_gemv_q8_0_neon`] after
    //    `neon` was confirmed with
    //    `is_aarch64_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        for j in 0..rows {
            let row = &weight[j * rb..(j + 1) * rb];
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let block = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let q0 = vld1q_s8(block.as_ptr().add(2) as *const i8);
                let q1 = vld1q_s8(block.as_ptr().add(18) as *const i8);
                // Per-block dot product over the 32 decoded
                // values: `bacc = sum_g w_g * x_g`, then the
                // block scale folds in with one vector FMA
                // into the row accumulator.
                let mut bacc = vdupq_n_f32(0.0);
                let x_base = b * BLOCK_ELEMENTS;
                for (k, w) in i8x16_to_f32x4(q0).iter().enumerate() {
                    let xv = vld1q_f32(x.as_ptr().add(x_base + k * 4));
                    bacc = vfmaq_f32(bacc, *w, xv);
                }
                for (k, w) in i8x16_to_f32x4(q1).iter().enumerate() {
                    let xv = vld1q_f32(x.as_ptr().add(x_base + 16 + k * 4));
                    bacc = vfmaq_f32(bacc, *w, xv);
                }
                acc = vmlaq_n_f32(acc, bacc, scale);
            }
            y[j] = vaddvq_f32(acc);
        }
    }
}

/// NEON Q8_0·Q8_0 dot: the dot of two Q8_0 vectors.
///
/// Same contract as [`crate::dot::quantized_dot`] for
/// `DType::Q8_0`: `a` and `b` each hold exactly `blocks`
/// Q8_0 blocks. The caller (`quantized_dot`) validated the
/// lengths and confirmed `neon` is usable before calling;
/// this is a thin safe wrapper around the inner kernel.
pub fn dot_q8_0_neon_qq(a: &[u8], b: &[u8], blocks: usize) -> f32 {
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // the slices were validated by the caller (each holds
    // exactly `blocks` Q8_0 blocks), all loads inside are
    // unaligned, inputs are only read, and `neon` was
    // confirmed by the dispatch in `quantized_dot`
    // (AArch64-only build; NEON is part of the base ISA).
    unsafe { dot_q8_0_neon_qq_inner(a, b, blocks) }
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU; `a` and `b` must each hold exactly `blocks`
/// Q8_0 blocks.
unsafe fn dot_q8_0_neon_qq_inner(a: &[u8], b: &[u8], blocks: usize) -> f32 {
    // SAFETY (NEON per-block dequantize + FMA dot): same
    // 6-point case as `quantized_gemv_q8_0_neon_inner` —
    // block slices are in bounds for `k < blocks`, all
    // loads are unaligned, inputs are only read, the
    // accumulator is a stack local, NEON was confirmed by
    // the caller.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        for k in 0..blocks {
            let ab = &a[k * Q8_0_BLOCK_BYTES..(k + 1) * Q8_0_BLOCK_BYTES];
            let bb = &b[k * Q8_0_BLOCK_BYTES..(k + 1) * Q8_0_BLOCK_BYTES];
            let sa = f16::from_bits(u16::from_le_bytes([ab[0], ab[1]])).to_f32();
            let sb = f16::from_bits(u16::from_le_bytes([bb[0], bb[1]])).to_f32();
            let qa0 = vld1q_s8(ab.as_ptr().add(2) as *const i8);
            let qa1 = vld1q_s8(ab.as_ptr().add(18) as *const i8);
            let qb0 = vld1q_s8(bb.as_ptr().add(2) as *const i8);
            let qb1 = vld1q_s8(bb.as_ptr().add(18) as *const i8);
            // Raw dot of the two blocks' int8 values, then
            // both scales fold in with one vector FMA.
            let mut bacc = vdupq_n_f32(0.0);
            for (wa, wb) in i8x16_to_f32x4(qa0).iter().zip(i8x16_to_f32x4(qb0).iter()) {
                bacc = vfmaq_f32(bacc, *wa, *wb);
            }
            for (wa, wb) in i8x16_to_f32x4(qa1).iter().zip(i8x16_to_f32x4(qb1).iter()) {
                bacc = vfmaq_f32(bacc, *wa, *wb);
            }
            acc = vmlaq_n_f32(acc, bacc, sa * sb);
        }
        vaddvq_f32(acc)
    }
}

/// NEON Q8_0·F32 dot: the dot of a Q8_0 vector with an F32
/// vector. Same contract as [`crate::dot::quantized_dot_f32`]
/// for `DType::Q8_0`: `a` holds exactly `blocks` Q8_0
/// blocks and `x` exactly `blocks * 32` elements.
pub fn dot_q8_0_neon_qf(a: &[u8], x: &[f32], blocks: usize) -> f32 {
    // SAFETY: same case as `dot_q8_0_neon_qq` — the slices
    // were validated by the caller and `neon` was confirmed
    // by the dispatch in `quantized_dot_f32`.
    unsafe { dot_q8_0_neon_qf_inner(a, x, blocks) }
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU; `a` must hold exactly `blocks` Q8_0 blocks
/// and `x` exactly `blocks * 32` elements.
unsafe fn dot_q8_0_neon_qf_inner(a: &[u8], x: &[f32], blocks: usize) -> f32 {
    // SAFETY (NEON per-block dequantize + FMA dot): same
    // 6-point case as the GEMV inner — block slices are in
    // bounds for `k < blocks`, each `x` load stays inside
    // its block, all loads are unaligned, inputs are only
    // read, NEON was confirmed by the caller.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        for k in 0..blocks {
            let block = &a[k * Q8_0_BLOCK_BYTES..(k + 1) * Q8_0_BLOCK_BYTES];
            let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let q0 = vld1q_s8(block.as_ptr().add(2) as *const i8);
            let q1 = vld1q_s8(block.as_ptr().add(18) as *const i8);
            let mut bacc = vdupq_n_f32(0.0);
            let x_base = k * BLOCK_ELEMENTS;
            for (j, w) in i8x16_to_f32x4(q0).iter().enumerate() {
                let xv = vld1q_f32(x.as_ptr().add(x_base + j * 4));
                bacc = vfmaq_f32(bacc, *w, xv);
            }
            for (j, w) in i8x16_to_f32x4(q1).iter().enumerate() {
                let xv = vld1q_f32(x.as_ptr().add(x_base + 16 + j * 4));
                bacc = vfmaq_f32(bacc, *w, xv);
            }
            acc = vmlaq_n_f32(acc, bacc, scale);
        }
        vaddvq_f32(acc)
    }
}

/// NEON Q8_0 GEMM: `C = alpha * (W_q x X) + beta * C` with a
/// Q8_0 weight matrix. Same contract as
/// [`crate::gemm::quantized_gemm`] for `DType::Q8_0`: `args`
/// passed [`crate::gemm::QuantGemmArgs`] validation (with
/// `row_bytes` its return value). The caller confirmed
/// `neon` is usable before calling.
pub fn gemm_q8_0_neon(args: &mut crate::gemm::QuantGemmArgs<'_>, row_bytes: usize) {
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // the arguments were validated by the caller, all loads
    // inside are unaligned, inputs are only read until the
    // output is written, and `neon` was confirmed by the
    // dispatch in `quantized_gemm` (AArch64-only build;
    // NEON is part of the base ISA).
    unsafe { gemm_q8_0_neon_inner(args, row_bytes) }
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU, and `args` must have passed validation (with
/// `row_bytes` its return value).
unsafe fn gemm_q8_0_neon_inner(args: &mut crate::gemm::QuantGemmArgs<'_>, row_bytes: usize) {
    // SAFETY (NEON per-row, per-block dequantize + FMA
    // GEMM): the arguments were validated (weight holds
    // exactly `rows * row_bytes` bytes, `x` exactly
    // `cols * n`, `y` exactly `rows * n`, `cols` a multiple
    // of 32); every block slice is in bounds; all loads are
    // unaligned; `weight`/`x` are only read; `y` is written
    // once per output element after its accumulation is
    // complete; NEON was confirmed by the caller. `w_buf`
    // is a stack array of exactly 32 F32.
    unsafe {
        let (rows, cols, n) = (args.rows, args.cols, args.n);
        let (alpha, beta) = (args.alpha, args.beta);
        let blocks = cols / BLOCK_ELEMENTS;
        let mut w_buf = [0.0_f32; BLOCK_ELEMENTS];
        for j in 0..rows {
            let row = &args.weight[j * row_bytes..(j + 1) * row_bytes];
            // Full 4-wide column chunks, accumulated in a
            // register; the tail (n % 4 columns) is scalar.
            let mut c = 0;
            while c + 4 <= n {
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..blocks {
                    let block = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                    let q0 = vld1q_s8(block.as_ptr().add(2) as *const i8);
                    let q1 = vld1q_s8(block.as_ptr().add(18) as *const i8);
                    for (k, w) in i8x16_to_f32x4(q0).iter().enumerate() {
                        vst1q_f32(w_buf.as_mut_ptr().add(k * 4), vmulq_n_f32(*w, scale));
                    }
                    for (k, w) in i8x16_to_f32x4(q1).iter().enumerate() {
                        vst1q_f32(w_buf.as_mut_ptr().add(16 + k * 4), vmulq_n_f32(*w, scale));
                    }
                    for (k, &w) in w_buf.iter().enumerate() {
                        let wv = vdupq_n_f32(w);
                        let xv = vld1q_f32(args.x.as_ptr().add((b * BLOCK_ELEMENTS + k) * n + c));
                        acc = vfmaq_f32(acc, wv, xv);
                    }
                }
                let y_ptr = args.y.as_mut_ptr().add(j * n + c);
                let y_old = vld1q_f32(y_ptr);
                // out = alpha * acc + beta * y_old.
                let out = vmlaq_n_f32(vmulq_n_f32(acc, alpha), y_old, beta);
                vst1q_f32(y_ptr, out);
                c += 4;
            }
            // Scalar tail for the remaining columns.
            for c in c..n {
                let mut acc = 0.0_f32;
                for b in 0..blocks {
                    let block = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                    let q0 = vld1q_s8(block.as_ptr().add(2) as *const i8);
                    let q1 = vld1q_s8(block.as_ptr().add(18) as *const i8);
                    for (k, w) in i8x16_to_f32x4(q0).iter().enumerate() {
                        vst1q_f32(w_buf.as_mut_ptr().add(k * 4), vmulq_n_f32(*w, scale));
                    }
                    for (k, w) in i8x16_to_f32x4(q1).iter().enumerate() {
                        vst1q_f32(w_buf.as_mut_ptr().add(16 + k * 4), vmulq_n_f32(*w, scale));
                    }
                    for (k, &w) in w_buf.iter().enumerate() {
                        acc += w * args.x[(b * BLOCK_ELEMENTS + k) * n + c];
                    }
                }
                let y = &mut args.y[j * n + c];
                *y = alpha * acc + beta * *y;
            }
        }
    }
}

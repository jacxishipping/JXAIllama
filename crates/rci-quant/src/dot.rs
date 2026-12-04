//! Quantized dot products: scalar reference + AVX2/NEON.
//!
//! Two operations, both with the scalar path as the
//! correctness oracle:
//!
//! * [`quantized_dot`]: the dot of two quantized vectors of
//!   the same dtype (Q8_0·Q8_0 or Q4_0·Q4_0).
//! * [`quantized_dot_f32`]: the dot of a quantized vector
//!   with an F32 vector (Q8_0·F32 or Q4_0·F32).
//!
//! The oracle is literal decode-then-dot: each element is
//! decoded to F32 (`scale * q`, or `scale * (nibble - 8)`
//! for Q4_0) and the products are accumulated sequentially
//! in F32, block by block. SIMD paths reorder accumulation
//! and fold scales differently, so they may differ from the
//! oracle within the M3 tolerance (max abs diff ≤ 1e-4
//! relative to the result's magnitude); they are
//! deterministic for a given machine.
//!
//! Dispatch mirrors [`crate::gemv::quantized_gemv`]: the
//! public functions detect the usable feature set once per
//! process, and the `*_with_features` variants take an
//! explicit [`FeatureSet`] — the testable seam. Passing
//! [`FeatureSet::empty`] forces the scalar path. Q4_0 stays
//! scalar in M4 (its SIMD nibble unpack is M5-or-later
//! work); F16/F32 vectors are not quantized dots and are
//! rejected with [`QuantError::UnsupportedDtype`] — the F32
//! dot lives in `rci-kernels`.

use std::sync::OnceLock;

use half::f16;
use rci_kernels::FeatureSet;
use rci_tensor::DType;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm_srli_si128, _mm256_add_ps, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
    _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_mul_ps,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
};

use crate::decode::{BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES};
use crate::descriptor::{ValueEncoding, descriptor, descriptor_or_error};
use crate::error::QuantError;

/// The feature set usable on this machine, detected once per
/// process (same caching rationale as `gemv`:
/// `rci_hardware::discover` reads `/proc`/`/sys`, and the
/// usable set cannot change under a running process).
fn detected_features() -> &'static FeatureSet {
    static FEATURES: OnceLock<FeatureSet> = OnceLock::new();
    FEATURES.get_or_init(FeatureSet::detect)
}

/// Whether the AVX2 Q8_0 dot kernel is the dispatched
/// backend for `features`: x86-64 only, and only when
/// `avx2` and `fma` are both usable. The function itself is
/// x86-64-only (its only call sites are cfg-gated the same
/// way); on other targets the dispatch goes straight to the
/// scalar path.
#[cfg(target_arch = "x86_64")]
fn avx2_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "x86_64") && features.has("avx2") && features.has("fma")
}

/// Whether the NEON Q8_0 dot kernel is the dispatched
/// backend for `features`: AArch64 only, and only when
/// `neon` is usable.
#[cfg(target_arch = "aarch64")]
fn neon_q8_0_selected(features: &FeatureSet) -> bool {
    cfg!(target_arch = "aarch64") && features.has("neon")
}

/// Validate the arguments of a quantized·quantized dot and
/// return the number of 32-element blocks.
///
/// Both sides must hold the same whole number of blocks of
/// `dtype`; anything else is a length or dtype error, in
/// the same order as the GEMV validation (dtype first, then
/// lengths).
fn validate_qq(dtype: DType, a: &[u8], b: &[u8]) -> Result<usize, QuantError> {
    let desc = descriptor_or_error(dtype, "quantized_dot")?;
    if !desc.is_quantized() {
        return Err(QuantError::UnsupportedDtype {
            dtype,
            operation: "quantized_dot",
        });
    }
    if !a.len().is_multiple_of(desc.block_bytes) {
        return Err(QuantError::InvalidBlockSize {
            dtype,
            what: "encoded data (first operand)",
            got: a.len(),
            block_size: desc.block_bytes,
        });
    }
    if !b.len().is_multiple_of(desc.block_bytes) {
        return Err(QuantError::InvalidBlockSize {
            dtype,
            what: "encoded data (second operand)",
            got: b.len(),
            block_size: desc.block_bytes,
        });
    }
    let blocks = a.len() / desc.block_bytes;
    if b.len() / desc.block_bytes != blocks {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "encoded data (second operand)",
            expected: a.len(),
            got: b.len(),
        });
    }
    Ok(blocks)
}

/// Validate the arguments of a quantized·F32 dot and return
/// the number of 32-element blocks. The F32 side must hold
/// exactly `blocks * 32` elements.
fn validate_qf(dtype: DType, a: &[u8], x: &[f32]) -> Result<usize, QuantError> {
    let desc = descriptor_or_error(dtype, "quantized_dot_f32")?;
    if !desc.is_quantized() {
        return Err(QuantError::UnsupportedDtype {
            dtype,
            operation: "quantized_dot_f32",
        });
    }
    if !a.len().is_multiple_of(desc.block_bytes) {
        return Err(QuantError::InvalidBlockSize {
            dtype,
            what: "encoded data",
            got: a.len(),
            block_size: desc.block_bytes,
        });
    }
    let blocks = a.len() / desc.block_bytes;
    if x.len() != blocks * BLOCK_ELEMENTS {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "F32 vector",
            expected: blocks * BLOCK_ELEMENTS,
            got: x.len(),
        });
    }
    Ok(blocks)
}

/// Read the F16 scale at the head of a quantized block.
fn block_scale(block: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32()
}

/// Scalar Q8_0·Q8_0 / Q4_0·Q4_0 dot: literal
/// decode-then-dot, sequential F32 accumulation.
fn dot_scalar_qq(dtype: DType, a: &[u8], b: &[u8], blocks: usize) -> f32 {
    let desc = descriptor(dtype).expect("validated dtype has a descriptor");
    let mut acc = 0.0_f32;
    match desc.encoding {
        ValueEncoding::Q8 => {
            for k in 0..blocks {
                let ab = &a[k * Q8_0_BLOCK_BYTES..(k + 1) * Q8_0_BLOCK_BYTES];
                let bb = &b[k * Q8_0_BLOCK_BYTES..(k + 1) * Q8_0_BLOCK_BYTES];
                let sa = block_scale(ab);
                let sb = block_scale(bb);
                for i in 0..BLOCK_ELEMENTS {
                    acc += (sa * f32::from(ab[2 + i] as i8)) * (sb * f32::from(bb[2 + i] as i8));
                }
            }
        }
        ValueEncoding::Q4 { bias } => {
            for k in 0..blocks {
                let ab = &a[k * Q4_0_BLOCK_BYTES..(k + 1) * Q4_0_BLOCK_BYTES];
                let bb = &b[k * Q4_0_BLOCK_BYTES..(k + 1) * Q4_0_BLOCK_BYTES];
                let sa = block_scale(ab);
                let sb = block_scale(bb);
                for i in 0..BLOCK_ELEMENTS {
                    let byte_a = ab[2 + i / 2];
                    let byte_b = bb[2 + i / 2];
                    let na = if i % 2 == 0 {
                        byte_a & 0x0f
                    } else {
                        byte_a >> 4
                    };
                    let nb = if i % 2 == 0 {
                        byte_b & 0x0f
                    } else {
                        byte_b >> 4
                    };
                    acc += (sa * (f32::from(na) + f32::from(bias)))
                        * (sb * (f32::from(nb) + f32::from(bias)));
                }
            }
        }
        ValueEncoding::Plain => unreachable!("validated dtype is quantized"),
    }
    acc
}

/// Scalar quantized·F32 dot: literal decode-then-dot,
/// sequential F32 accumulation.
fn dot_scalar_qf(dtype: DType, a: &[u8], x: &[f32], blocks: usize) -> f32 {
    let desc = descriptor(dtype).expect("validated dtype has a descriptor");
    let mut acc = 0.0_f32;
    match desc.encoding {
        ValueEncoding::Q8 => {
            for k in 0..blocks {
                let block = &a[k * Q8_0_BLOCK_BYTES..(k + 1) * Q8_0_BLOCK_BYTES];
                let scale = block_scale(block);
                for i in 0..BLOCK_ELEMENTS {
                    acc += (scale * f32::from(block[2 + i] as i8)) * x[k * BLOCK_ELEMENTS + i];
                }
            }
        }
        ValueEncoding::Q4 { bias } => {
            for k in 0..blocks {
                let block = &a[k * Q4_0_BLOCK_BYTES..(k + 1) * Q4_0_BLOCK_BYTES];
                let scale = block_scale(block);
                for i in 0..BLOCK_ELEMENTS {
                    let byte = block[2 + i / 2];
                    let nibble = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    acc +=
                        (scale * (f32::from(nibble) + f32::from(bias))) * x[k * BLOCK_ELEMENTS + i];
                }
            }
        }
        ValueEncoding::Plain => unreachable!("validated dtype is quantized"),
    }
    acc
}

/// Dot of two quantized vectors of the same dtype
/// (Q8_0·Q8_0 or Q4_0·Q4_0).
///
/// `a` and `b` must hold the same whole number of blocks.
/// Dispatch: Q8_0 runs the AVX2 kernel on x86-64 when
/// `avx2` and `fma` are usable, or the NEON kernel on
/// AArch64 when `neon` is usable; Q4_0 and Q8_0 without
/// usable SIMD run the scalar oracle.
pub fn quantized_dot(dtype: DType, a: &[u8], b: &[u8]) -> Result<f32, QuantError> {
    quantized_dot_with_features(dtype, a, b, detected_features())
}

/// [`quantized_dot`] with an explicit feature set: the
/// testable dispatch seam. Passing [`FeatureSet::empty`]
/// forces the scalar path.
pub fn quantized_dot_with_features(
    dtype: DType,
    a: &[u8],
    b: &[u8],
    features: &FeatureSet,
) -> Result<f32, QuantError> {
    let blocks = validate_qq(dtype, a, b)?;
    #[cfg(target_arch = "aarch64")]
    if dtype == DType::Q8_0 && neon_q8_0_selected(features) {
        return Ok(crate::neon::dot_q8_0_neon_qq(a, b, blocks));
    }
    // The AVX2 functions only exist on x86-64 (like the
    // GEMV dispatch, which keeps a non-x86_64 fallback
    // function); the branch itself is cfg-gated, not just
    // the selection check.
    #[cfg(target_arch = "x86_64")]
    if dtype == DType::Q8_0 && avx2_q8_0_selected(features) {
        return Ok(dot_q8_0_avx2_qq(a, b, blocks));
    }
    Ok(dot_scalar_qq(dtype, a, b, blocks))
}

/// Dot of a quantized vector with an F32 vector
/// (Q8_0·F32 or Q4_0·F32).
///
/// `a` must hold a whole number of blocks and `x` exactly
/// `blocks * 32` elements. Dispatch is the same as
/// [`quantized_dot`].
pub fn quantized_dot_f32(dtype: DType, a: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    quantized_dot_f32_with_features(dtype, a, x, detected_features())
}

/// [`quantized_dot_f32`] with an explicit feature set: the
/// testable dispatch seam. Passing [`FeatureSet::empty`]
/// forces the scalar path.
pub fn quantized_dot_f32_with_features(
    dtype: DType,
    a: &[u8],
    x: &[f32],
    features: &FeatureSet,
) -> Result<f32, QuantError> {
    let blocks = validate_qf(dtype, a, x)?;
    #[cfg(target_arch = "aarch64")]
    if dtype == DType::Q8_0 && neon_q8_0_selected(features) {
        return Ok(crate::neon::dot_q8_0_neon_qf(a, x, blocks));
    }
    // See `quantized_dot_with_features`: the AVX2 branch is
    // cfg-gated because the functions only exist on x86-64.
    #[cfg(target_arch = "x86_64")]
    if dtype == DType::Q8_0 && avx2_q8_0_selected(features) {
        return Ok(dot_q8_0_avx2_qf(a, x, blocks));
    }
    Ok(dot_scalar_qf(dtype, a, x, blocks))
}

// ---------------------------------------------------------------------
// AVX2 Q8_0 dots (x86-64 only)
// ---------------------------------------------------------------------

/// AVX2 Q8_0·Q8_0 dot (x86-64 only). Same contract as
/// [`quantized_dot`]: when AVX2/FMA are not usable, or the
/// dtype is not Q8_0, this runs the scalar path, so it is
/// safe to call unconditionally on x86-64.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_avx2_qq(a: &[u8], b: &[u8], blocks: usize) -> f32 {
    if avx2_fma_usable() {
        // SAFETY (call of a `#[target_feature]` function):
        // same 6-point case as `quantized_gemv_avx2` — the
        // slices were validated by the caller (`a` and `b`
        // hold exactly `blocks` Q8_0 blocks each), all loads
        // inside are unaligned, and AVX2/FMA were just
        // confirmed with `is_x86_feature_detected!`.
        unsafe { dot_q8_0_avx2_qq_inner(a, b, blocks) }
    } else {
        dot_scalar_qq(DType::Q8_0, a, b, blocks)
    }
}

/// Whether AVX2 and FMA are usable on this CPU right now
/// (x86-64 only). The second gate, mirroring the GEMV
/// kernels: the `FeatureSet` dispatch above is the first
/// gate, this check runs immediately before the
/// `#[target_feature]` call.
#[cfg(target_arch = "x86_64")]
fn avx2_fma_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma`
/// are usable on this CPU; `a` and `b` must each hold
/// exactly `blocks` Q8_0 blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_avx2_qq_inner(a: &[u8], b: &[u8], blocks: usize) -> f32 {
    // SAFETY (AVX2 per-block dequantize + FMA dot): the
    // slices are borrowed and alive for the whole call;
    // every block slice `k*34..(k+1)*34` is in bounds for
    // `k < blocks`; all loads are unaligned (`loadu`);
    // `a` and `b` are only read; the accumulators are fresh
    // stack locals; AVX2/FMA were confirmed by the caller.
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for k in 0..blocks {
            let ab = a.as_ptr().add(k * Q8_0_BLOCK_BYTES);
            let bb = b.as_ptr().add(k * Q8_0_BLOCK_BYTES);
            let sa = f16::from_bits(u16::from_le_bytes([*ab, *ab.add(1)])).to_f32();
            let sb = f16::from_bits(u16::from_le_bytes([*bb, *bb.add(1)])).to_f32();
            let sa_v = _mm256_set1_ps(sa);
            let sb_v = _mm256_set1_ps(sb);
            let qa = _mm256_loadu_si256(ab.add(2) as *const __m256i);
            let qb = _mm256_loadu_si256(bb.add(2) as *const __m256i);
            let qa_lo = _mm256_extracti128_si256::<0>(qa);
            let qa_hi = _mm256_extracti128_si256::<1>(qa);
            let qb_lo = _mm256_extracti128_si256::<0>(qb);
            let qb_hi = _mm256_extracti128_si256::<1>(qb);
            // Elements 0..8.
            acc0 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qa_lo)), sa_v),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qb_lo)), sb_v),
                acc0,
            );
            // Elements 8..16.
            acc1 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(qa_lo))),
                    sa_v,
                ),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(qb_lo))),
                    sb_v,
                ),
                acc1,
            );
            // Elements 16..24.
            acc2 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qa_hi)), sa_v),
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qb_hi)), sb_v),
                acc2,
            );
            // Elements 24..32.
            acc3 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(qa_hi))),
                    sa_v,
                ),
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(qb_hi))),
                    sb_v,
                ),
                acc3,
            );
        }
        let total = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut buf = [0.0_f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), total);
        let mut s = 0.0_f32;
        for v in buf {
            s += v;
        }
        s
    }
}

/// AVX2 Q8_0·F32 dot (x86-64 only). Same contract as
/// [`quantized_dot_f32`]: when AVX2/FMA are not usable,
/// or the dtype is not Q8_0, this runs the scalar path.
#[cfg(target_arch = "x86_64")]
pub fn dot_q8_0_avx2_qf(a: &[u8], x: &[f32], blocks: usize) -> f32 {
    if avx2_fma_usable() {
        // SAFETY: same case as `dot_q8_0_avx2_qq` — the
        // slices were validated by the caller (`a` holds
        // exactly `blocks` Q8_0 blocks, `x` exactly
        // `blocks * 32` elements), all loads are unaligned,
        // AVX2/FMA were just confirmed.
        unsafe { dot_q8_0_avx2_qf_inner(a, x, blocks) }
    } else {
        dot_scalar_qf(DType::Q8_0, a, x, blocks)
    }
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma`
/// are usable on this CPU; `a` must hold exactly `blocks`
/// Q8_0 blocks and `x` exactly `blocks * 32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_avx2_qf_inner(a: &[u8], x: &[f32], blocks: usize) -> f32 {
    // SAFETY (AVX2 per-block dequantize + FMA dot): same
    // case as the qq inner — block slices are in bounds
    // for `k < blocks`, each 8-lane `x` load stays inside
    // its block, all loads are unaligned, inputs are only
    // read, AVX2/FMA were confirmed by the caller.
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for k in 0..blocks {
            let block = a.as_ptr().add(k * Q8_0_BLOCK_BYTES);
            let scale = f16::from_bits(u16::from_le_bytes([*block, *block.add(1)])).to_f32();
            let scale_v = _mm256_set1_ps(scale);
            let q = _mm256_loadu_si256(block.add(2) as *const __m256i);
            let lo = _mm256_extracti128_si256::<0>(q);
            let hi = _mm256_extracti128_si256::<1>(q);
            let x_ptr = x.as_ptr().add(k * BLOCK_ELEMENTS);
            acc0 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale_v),
                _mm256_loadu_ps(x_ptr),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
                    scale_v,
                ),
                _mm256_loadu_ps(x_ptr.add(8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale_v),
                _mm256_loadu_ps(x_ptr.add(16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
                    scale_v,
                ),
                _mm256_loadu_ps(x_ptr.add(24)),
                acc3,
            );
        }
        let total = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut buf = [0.0_f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), total);
        let mut s = 0.0_f32;
        for v in buf {
            s += v;
        }
        s
    }
}

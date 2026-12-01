//! NEON F32 kernels (AArch64 only).
//!
//! M3 Slice 4. These are the optimized counterparts of the
//! scalar reference kernels in [`crate::reduce`],
//! [`crate::gemm`] and [`crate::rmsnorm`]: 4-wide F32 lanes,
//! FMA accumulation, scalar tail handling for lengths not
//! divisible by 4, and the same empty-input and
//! `alpha`/`beta` semantics as the scalar kernels.
//!
//! Every public function here is a *safe* wrapper: it
//! validates its inputs exactly like the scalar kernel, then
//! checks `neon` with `is_aarch64_feature_detected!` and
//! falls back to the scalar implementation when the feature
//! is not usable. NEON is part of the AArch64 base ISA, so
//! the check always succeeds on AArch64 hardware; it is
//! kept so the structure — and the safety case — matches the
//! AVX2 kernels, and so the scalar fallback stays exercised.
//! The registry dispatch in [`crate::registry`] adds a
//! second gate: it only selects the NEON backend when the
//! `FeatureSet` (built from `rci-hardware` usable features)
//! contains `neon`.
//!
//! `unsafe` blocks in this module are audited in
//! `docs/M3_NEON_UNSAFE.md` (to be merged into
//! `docs/UNSAFE_POLICY.md` by the M3 coordinator); each
//! carries its 6-point safety case in a comment at the
//! block.

use std::arch::aarch64::{
    vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32,
};

use crate::error::KernelError;
use crate::gemm::GemmDims;

/// Whether NEON is usable on this CPU right now. NEON is
/// mandatory on AArch64, so this is always true there; the
/// check keeps the AVX2 wrapper structure (confirm the
/// feature at runtime, fall back to scalar otherwise).
fn neon_usable() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

fn checked_len(a: usize, b: usize, what: &'static str) -> Result<usize, KernelError> {
    a.checked_mul(b).ok_or(KernelError::DimensionOverflow(what))
}

fn check_len(slice_len: usize, expected: usize, what: &'static str) -> Result<(), KernelError> {
    if slice_len != expected {
        return Err(KernelError::LengthMismatch {
            what,
            expected,
            got: slice_len,
        });
    }
    Ok(())
}

/// NEON dot product. Same contract as [`crate::reduce::dot`]:
/// lengths must match; an empty input returns `0.0`.
/// Falls back to the scalar kernel when NEON is not usable
/// on this machine.
pub fn dot_neon(a: &[f32], b: &[f32]) -> Result<f32, KernelError> {
    if a.len() != b.len() {
        return Err(KernelError::ShapeMismatch {
            a: "a",
            a_len: a.len(),
            b: "b",
            b_len: b.len(),
        });
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    if !neon_usable() {
        return crate::reduce::dot(a, b);
    }
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // 1. Pointer validity: `a` and `b` are borrowed slices,
    //    so their pointers are valid for their lengths.
    // 2. Bounds: the inner function only reads
    //    `0..a.len()` / `0..b.len()` (checked equal above).
    // 3. Alignment: all loads inside are unaligned
    //    (`vld1q_f32`); a `&[f32]` is 4-byte aligned,
    //    which is all `vld1q_f32` needs.
    // 4. Aliasing: `a` and `b` are shared borrows; the
    //    inner function does not write through them.
    // 5. Feature preconditions: `neon` was just confirmed
    //    with `is_aarch64_feature_detected!` above (and by
    //    the registry's `FeatureSet` check before dispatch
    //    reaches here). NEON is also part of the AArch64
    //    base ISA.
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { Ok(dot_neon_inner(a, b)) }
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU (see [`dot_neon`]); `a` and `b` must have equal
/// lengths.
unsafe fn dot_neon_inner(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let n4 = n / 4 * 4;
    let mut sum;
    // SAFETY (NEON vector loop + horizontal reduction):
    // 1. Pointer validity: `a.as_ptr()` / `b.as_ptr()` are
    //    valid for `n` elements; the slices are alive for
    //    the whole call.
    // 2. Bounds: the loop only runs while `i + 4 <= n4 <=
    //    n`, so every 4-lane load stays inside both slices.
    // 3. Alignment: only unaligned loads (`vld1q_f32`)
    //    are used; no 16-byte alignment is assumed.
    // 4. Aliasing: `a` and `b` are shared borrows and are
    //    only read.
    // 5. Feature preconditions: this function is only
    //    called from [`dot_neon`] after `neon` was
    //    confirmed with `is_aarch64_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < n4 {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            acc = vfmaq_f32(acc, va, vb);
            i += 4;
        }
        sum = vaddvq_f32(acc);
    }
    // Scalar tail: elements `n4..n` (fewer than 4).
    for i in n4..n {
        sum += a[i] * b[i];
    }
    sum
}

/// NEON RMSNorm. Same contract as [`crate::rmsnorm::rmsnorm`]:
/// `weight` must be `None` or the same length as `x`, `out`
/// must match `x`; an empty `x` is a no-op. Falls back to
/// the scalar kernel when NEON is not usable on this
/// machine.
pub fn rmsnorm_neon(
    x: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if out.len() != x.len() {
        return Err(KernelError::LengthMismatch {
            what: "out",
            expected: x.len(),
            got: out.len(),
        });
    }
    if let Some(w) = weight
        && w.len() != x.len()
    {
        return Err(KernelError::ShapeMismatch {
            a: "x",
            a_len: x.len(),
            b: "weight",
            b_len: w.len(),
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    if !neon_usable() {
        return crate::rmsnorm::rmsnorm(x, weight, eps, out);
    }
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // 1. Pointer validity: `x`, `weight` and `out` are
    //    borrowed slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..x.len()` in each slice (lengths checked equal
    //    above; `out` may alias `x` — see point 4).
    // 3. Alignment: all loads/stores inside are unaligned
    //    (`vld1q_f32`/`vst1q_f32`); `&[f32]` / `&mut [f32]`
    //    give 4-byte alignment, which is all they need.
    // 4. Aliasing: `x` and `weight` are shared borrows and
    //    only read. `out` is a unique borrow; if it aliases
    //    `x` (in-place use), the sum-of-squares pass reads
    //    all of `x` before any store, and the scale pass
    //    reads each lane before storing it, so no element
    //    is read after being overwritten.
    // 5. Feature preconditions: `neon` was just confirmed
    //    with `is_aarch64_feature_detected!` above (and by
    //    the registry's `FeatureSet` check before dispatch).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { rmsnorm_neon_inner(x, weight, eps, out) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU (see [`rmsnorm_neon`]); `weight`, when present,
/// and `out` must have the same length as `x`.
unsafe fn rmsnorm_neon_inner(x: &[f32], weight: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    let n4 = n / 4 * 4;
    // SAFETY (NEON sum-of-squares + scale passes):
    // 1. Pointer validity: `x`, `weight` and `out` are
    //    borrowed slices, valid for their lengths and alive
    //    for the whole call.
    // 2. Bounds: both vector loops only run while `i + 4
    //    <= n4 <= n`, so every 4-lane load/store stays
    //    inside its slice.
    // 3. Alignment: only unaligned loads/stores
    //    (`vld1q_f32`/`vst1q_f32`) are used; no 16-byte
    //    alignment is assumed.
    // 4. Aliasing: `x` and `weight` are only read. `out`
    //    is written lane-wise after the corresponding `x`
    //    lane was loaded, and the sum-of-squares pass
    //    completes before any store, so in-place (`out`
    //    aliasing `x`) use is safe.
    // 5. Feature preconditions: this function is only
    //    called from [`rmsnorm_neon`] after `neon` was
    //    confirmed with `is_aarch64_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        // Pass 1: sum of squares.
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < n4 {
            let v = vld1q_f32(x.as_ptr().add(i));
            acc = vfmaq_f32(acc, v, v);
            i += 4;
        }
        let mut sum_sq = vaddvq_f32(acc);
        // Scalar tail for the sum.
        for &v in &x[n4..] {
            sum_sq += v * v;
        }
        let inv = 1.0 / (sum_sq / n as f32 + eps).sqrt();
        // Pass 2: scale (and weight) — same element order
        // as the scalar kernel: `(x * inv) * w`.
        let inv_v = vdupq_n_f32(inv);
        i = 0;
        while i < n4 {
            let mut v = vmulq_f32(vld1q_f32(x.as_ptr().add(i)), inv_v);
            if let Some(w) = weight {
                v = vmulq_f32(v, vld1q_f32(w.as_ptr().add(i)));
            }
            vst1q_f32(out.as_mut_ptr().add(i), v);
            i += 4;
        }
        // Scalar tail for the scale.
        for i in n4..n {
            let w = weight.map_or(1.0, |w| w[i]);
            out[i] = x[i] * inv * w;
        }
    }
}

/// NEON GEMV. Same contract as [`crate::gemm::gemv`]:
/// `y = alpha * A * x + beta * y`, `A` `[m, n]` row-major.
/// Zero sizes are handled like the scalar kernel (`beta`
/// applied to existing `y`). Falls back to the scalar kernel
/// when NEON is not usable on this machine.
pub fn gemv_neon(
    m: usize,
    n: usize,
    a: &[f32],
    x: &[f32],
    y: &mut [f32],
    alpha: f32,
    beta: f32,
) -> Result<(), KernelError> {
    check_len(a.len(), checked_len(m, n, "a")?, "a")?;
    check_len(x.len(), n, "x")?;
    check_len(y.len(), m, "y")?;
    if m == 0 || n == 0 {
        if beta != 1.0 {
            for v in y.iter_mut() {
                *v *= beta;
            }
        }
        return Ok(());
    }
    if !neon_usable() {
        return crate::gemm::gemv(m, n, a, x, y, alpha, beta);
    }
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // 1. Pointer validity: `a`, `x` and `y` are borrowed
    //    slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..m*n` in `a`, `0..n` in `x`, `0..m` in `y`
    //    (lengths checked above).
    // 3. Alignment: all loads inside are unaligned
    //    (`vld1q_f32`); `&[f32]` gives 4-byte alignment,
    //    which is all `vld1q_f32` needs.
    // 4. Aliasing: `a` and `x` are shared borrows and only
    //    read; `y` is a unique borrow, written once per row
    //    after its row dot product is complete.
    // 5. Feature preconditions: `neon` was just confirmed
    //    with `is_aarch64_feature_detected!` above (and by
    //    the registry's `FeatureSet` check before dispatch
    //    reaches here).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { gemv_neon_inner(m, n, a, x, y, alpha, beta) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU (see [`gemv_neon`]); `a`, `x` and `y` must have
/// the lengths the dimensions require, and `m` and `n` must
/// both be non-zero.
unsafe fn gemv_neon_inner(
    m: usize,
    n: usize,
    a: &[f32],
    x: &[f32],
    y: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let n4 = n / 4 * 4;
    // SAFETY (NEON per-row dot products):
    // 1. Pointer validity: `a`, `x` and `y` are borrowed
    //    slices, valid for their lengths and alive for the
    //    whole call.
    // 2. Bounds: for row `i`, the vector loop only runs
    //    while `j + 4 <= n4 <= n`, so loads stay inside
    //    row `i` (`i*n + j + 3 < (i+1)*n <= m*n`) and
    //    inside `x`; `y[i]` is written once per row with
    //    `i < m`.
    // 3. Alignment: only unaligned loads (`vld1q_f32`)
    //    are used; no 16-byte alignment is assumed.
    // 4. Aliasing: `a` and `x` are only read; `y` is a
    //    unique borrow, and each `y[i]` is written only
    //    after its row's dot product (which reads `a`/`x`
    //    only) is complete.
    // 5. Feature preconditions: this function is only
    //    called from [`gemv_neon`] after `neon` was
    //    confirmed with `is_aarch64_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        for i in 0..m {
            let mut acc = vdupq_n_f32(0.0);
            let mut j = 0;
            while j < n4 {
                let va = vld1q_f32(a.as_ptr().add(i * n + j));
                let vx = vld1q_f32(x.as_ptr().add(j));
                acc = vfmaq_f32(acc, va, vx);
                j += 4;
            }
            let mut s = vaddvq_f32(acc);
            for j in n4..n {
                s += a[i * n + j] * x[j];
            }
            y[i] = alpha * s + beta * y[i];
        }
    }
}

/// NEON GEMM. Same contract as [`crate::gemm::gemm`]:
/// `C = alpha * A * B + beta * C`, all row-major, `A`
/// `[m, k]`, `B` `[k, n]`, `C` `[m, n]`. The inner loop
/// processes 4 columns of `C` at a time, broadcasting each
/// `A[i, p]` and FMA-accumulating the corresponding row of
/// `B`; remaining columns use the scalar loop. Zero sizes
/// are handled like the scalar kernel (`beta` applied to
/// existing `C`). Falls back to the scalar kernel when
/// NEON is not usable on this machine.
pub fn gemm_neon(
    dims: GemmDims,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    alpha: f32,
    beta: f32,
) -> Result<(), KernelError> {
    let GemmDims { m, n, k } = dims;
    check_len(a.len(), checked_len(m, k, "a")?, "a")?;
    check_len(b.len(), checked_len(k, n, "b")?, "b")?;
    check_len(c.len(), checked_len(m, n, "c")?, "c")?;
    if m == 0 || n == 0 || k == 0 {
        if beta != 1.0 {
            for v in c.iter_mut() {
                *v *= beta;
            }
        }
        return Ok(());
    }
    if !neon_usable() {
        return crate::gemm::gemm(dims, a, b, c, alpha, beta);
    }
    // SAFETY (call of an `unsafe fn` using NEON intrinsics):
    // 1. Pointer validity: `a`, `b` and `c` are borrowed
    //    slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..m*k` in `a`, `0..k*n` in `b`, `0..m*n` in `c`
    //    (lengths checked above).
    // 3. Alignment: all loads/stores inside are unaligned
    //    (`vld1q_f32`/`vst1q_f32`); `&[f32]` / `&mut [f32]`
    //    give 4-byte alignment, which is all they need.
    // 4. Aliasing: `a` and `b` are shared borrows and only
    //    read; `c` is a unique borrow, written once per
    //    `(i, j)` tile after its accumulation (which reads
    //    `a`/`b` only) is complete.
    // 5. Feature preconditions: `neon` was just confirmed
    //    with `is_aarch64_feature_detected!` above (and by
    //    the registry's `FeatureSet` check before dispatch
    //    reaches here).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { gemm_neon_inner(dims, a, b, c, alpha, beta) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `neon` is usable on
/// this CPU (see [`gemm_neon`]); `a`, `b` and `c` must have
/// the lengths the dimensions require, and `m`, `n` and `k`
/// must all be non-zero.
unsafe fn gemm_neon_inner(
    dims: GemmDims,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let GemmDims { m, n, k } = dims;
    let n4 = n / 4 * 4;
    // SAFETY (NEON tiled GEMM):
    // 1. Pointer validity: `a`, `b` and `c` are borrowed
    //    slices, valid for their lengths and alive for the
    //    whole call.
    // 2. Bounds: the vector tile loop only runs while `j +
    //    4 <= n4 <= n`, so each 4-lane `B` load stays
    //    inside row `p` (`p*n + j + 3 < (p+1)*n <= k*n`)
    //    and each `C` load/store stays inside row `i`
    //    (`i*n + j + 3 < (i+1)*n <= m*n`); `a[i*k + p]`
    //    is in bounds for `i < m`, `p < k`; the scalar
    //    tail columns `n4..n` use the same indexing as
    //    the scalar kernel.
    // 3. Alignment: only unaligned loads/stores
    //    (`vld1q_f32`/`vst1q_f32`) are used; no 16-byte
    //    alignment is assumed.
    // 4. Aliasing: `a` and `b` are only read; `c` is a
    //    unique borrow, and each 4-wide `C` tile is written
    //    only after its accumulation over `k` (which reads
    //    `a`/`b` only) is complete.
    // 5. Feature preconditions: this function is only
    //    called from [`gemm_neon`] after `neon` was
    //    confirmed with `is_aarch64_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        let alpha_v = vdupq_n_f32(alpha);
        let beta_v = vdupq_n_f32(beta);
        for i in 0..m {
            let mut j = 0;
            while j < n4 {
                let mut acc = vdupq_n_f32(0.0);
                for p in 0..k {
                    let a_ip = vdupq_n_f32(a[i * k + p]);
                    let b_row = vld1q_f32(b.as_ptr().add(p * n + j));
                    acc = vfmaq_f32(acc, a_ip, b_row);
                }
                let c_ptr = c.as_mut_ptr().add(i * n + j);
                let c_old = vld1q_f32(c_ptr);
                let out = vaddq_f32(vmulq_f32(alpha_v, acc), vmulq_f32(beta_v, c_old));
                vst1q_f32(c_ptr, out);
                j += 4;
            }
            // Scalar tail columns.
            for j in n4..n {
                let mut s = 0.0_f32;
                for p in 0..k {
                    s += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = alpha * s + beta * c[i * n + j];
            }
        }
    }
}

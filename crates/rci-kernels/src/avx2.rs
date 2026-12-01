//! AVX2 F32 kernels (x86-64 only).
//!
//! M3 Slice 2. These are the optimized counterparts of the
//! scalar reference kernels in [`crate::reduce`],
//! [`crate::gemm`] and [`crate::rmsnorm`]: 8-wide F32 lanes,
//! FMA accumulation, scalar tail handling for lengths not
//! divisible by 8, and the same empty-input and
//! `alpha`/`beta` semantics as the scalar kernels.
//!
//! Every public function here is a *safe* wrapper: it
//! validates its inputs exactly like the scalar kernel, then
//! checks `avx2` (+ `fma`, where used) with
//! `is_x86_feature_detected!` and falls back to the scalar
//! implementation when the features are not usable. The
//! `#[target_feature]` inner functions are therefore only
//! ever called after the features were confirmed at runtime
//! — never from build flags alone. The registry dispatch in
//! [`crate::registry`] adds a second gate: it only selects
//! the AVX2 backend when the `FeatureSet` (built from
//! `rci-hardware` usable features) contains the required
//! features.
//!
//! RMSNorm uses AVX2 only (no FMA), matching its registry
//! descriptor (`requires: &["avx2"]`); dot, GEMV and GEMM
//! use FMA (`requires: &["avx2", "fma"]`).
//!
//! `unsafe` blocks in this module are audited in
//! `docs/UNSAFE_POLICY.md`; each carries its 6-point safety
//! case in a comment at the block.

use std::arch::x86_64::{
    _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_storeu_ps,
};

use crate::error::KernelError;
use crate::gemm::GemmDims;

/// Whether AVX2 and FMA are usable on this CPU right now.
fn avx2_fma_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Whether AVX2 is usable on this CPU right now.
fn avx2_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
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

/// AVX2 dot product. Same contract as [`crate::reduce::dot`]:
/// lengths must match; an empty input returns `0.0`.
/// Falls back to the scalar kernel when AVX2/FMA are not
/// usable on this machine.
pub fn dot_avx2(a: &[f32], b: &[f32]) -> Result<f32, KernelError> {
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
    if !avx2_fma_usable() {
        return crate::reduce::dot(a, b);
    }
    // SAFETY (call of a `#[target_feature]` function):
    // 1. Pointer validity: `a` and `b` are borrowed slices,
    //    so their pointers are valid for their lengths.
    // 2. Bounds: the inner function only reads
    //    `0..a.len()` / `0..b.len()` (checked equal above).
    // 3. Alignment: all loads inside are unaligned
    //    (`_mm256_loadu_ps`); a `&[f32]` is 4-byte aligned,
    //    which is all `loadu` needs.
    // 4. Aliasing: `a` and `b` are shared borrows; the
    //    inner function does not write through them.
    // 5. Feature preconditions: `avx2` and `fma` were just
    //    confirmed with `is_x86_feature_detected!` above
    //    (and by the registry's `FeatureSet` check before
    //    dispatch reaches here).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { Ok(dot_avx2_inner(a, b)) }
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma` are
/// usable on this CPU (see [`dot_avx2`]); `a` and `b` must
/// have equal lengths.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_inner(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let n8 = n / 8 * 8;
    let mut sum;
    // SAFETY (AVX2 vector loop + horizontal reduction):
    // 1. Pointer validity: `a.as_ptr()` / `b.as_ptr()` are
    //    valid for `n` elements; the slices are alive for
    //    the whole call.
    // 2. Bounds: the loop only runs while `i + 8 <= n8 <=
    //    n`, so every 8-lane load stays inside both slices;
    //    `buf` is a stack array of exactly 8 `f32`.
    // 3. Alignment: only unaligned loads/stores
    //    (`loadu`/`storeu`) are used; no 32-byte alignment
    //    is assumed.
    // 4. Aliasing: `a` and `b` are shared borrows and are
    //    only read; `buf` is a fresh local.
    // 5. Feature preconditions: this function is only
    //    called from [`dot_avx2`] after `avx2` and `fma`
    //    were confirmed with `is_x86_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < n8 {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
            i += 8;
        }
        let mut buf = [0.0_f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        sum = 0.0_f32;
        for v in buf {
            sum += v;
        }
    }
    // Scalar tail: elements `n8..n` (fewer than 8).
    for i in n8..n {
        sum += a[i] * b[i];
    }
    sum
}

/// AVX2 RMSNorm. Same contract as [`crate::rmsnorm::rmsnorm`]:
/// `weight` must be `None` or the same length as `x`, `out`
/// must match `x`; an empty `x` is a no-op. Uses AVX2 only
/// (no FMA). Falls back to the scalar kernel when AVX2 is
/// not usable on this machine.
pub fn rmsnorm_avx2(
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
    if !avx2_usable() {
        return crate::rmsnorm::rmsnorm(x, weight, eps, out);
    }
    // SAFETY (call of a `#[target_feature]` function):
    // 1. Pointer validity: `x`, `weight` and `out` are
    //    borrowed slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..x.len()` in each slice (lengths checked equal
    //    above; `out` may alias `x` — see point 4).
    // 3. Alignment: all loads/stores inside are unaligned
    //    (`loadu`/`storeu`); `&[f32]` / `&mut [f32]` give
    //    4-byte alignment, which is all `loadu` needs.
    // 4. Aliasing: `x` and `weight` are shared borrows and
    //    only read. `out` is a unique borrow; if it aliases
    //    `x` (in-place use), the sum-of-squares pass reads
    //    all of `x` before any store, and the scale pass
    //    reads each lane before storing it, so no element
    //    is read after being overwritten.
    // 5. Feature preconditions: `avx2` was just confirmed
    //    with `is_x86_feature_detected!` above (and by the
    //    registry's `FeatureSet` check before dispatch).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { rmsnorm_avx2_inner(x, weight, eps, out) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `avx2` is usable on
/// this CPU (see [`rmsnorm_avx2`]); `weight`, when present,
/// and `out` must have the same length as `x`.
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_avx2_inner(x: &[f32], weight: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    let n8 = n / 8 * 8;
    // SAFETY (AVX2 sum-of-squares + scale passes):
    // 1. Pointer validity: `x`, `weight` and `out` are
    //    borrowed slices, valid for their lengths and alive
    //    for the whole call.
    // 2. Bounds: both vector loops only run while `i + 8
    //    <= n8 <= n`, so every 8-lane load/store stays
    //    inside its slice; `buf` is a stack array of
    //    exactly 8 `f32`.
    // 3. Alignment: only unaligned loads/stores
    //    (`loadu`/`storeu`) are used; no 32-byte alignment
    //    is assumed.
    // 4. Aliasing: `x` and `weight` are only read. `out`
    //    is written lane-wise after the corresponding `x`
    //    lane was loaded, and the sum-of-squares pass
    //    completes before any store, so in-place (`out`
    //    aliasing `x`) use is safe.
    // 5. Feature preconditions: this function is only
    //    called from [`rmsnorm_avx2`] after `avx2` was
    //    confirmed with `is_x86_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        // Pass 1: sum of squares.
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < n8 {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
            i += 8;
        }
        let mut buf = [0.0_f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum_sq = 0.0_f32;
        for v in buf {
            sum_sq += v;
        }
        // Scalar tail for the sum.
        for &v in &x[n8..] {
            sum_sq += v * v;
        }
        let inv = 1.0 / (sum_sq / n as f32 + eps).sqrt();
        // Pass 2: scale (and weight) — same element order
        // as the scalar kernel: `(x * inv) * w`.
        let inv_v = _mm256_set1_ps(inv);
        i = 0;
        while i < n8 {
            let mut v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(i)), inv_v);
            if let Some(w) = weight {
                v = _mm256_mul_ps(v, _mm256_loadu_ps(w.as_ptr().add(i)));
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(i), v);
            i += 8;
        }
        // Scalar tail for the scale.
        for i in n8..n {
            let w = weight.map_or(1.0, |w| w[i]);
            out[i] = x[i] * inv * w;
        }
    }
}

/// AVX2 GEMV. Same contract as [`crate::gemm::gemv`]:
/// `y = alpha * A * x + beta * y`, `A` `[m, n]` row-major.
/// Zero sizes are handled like the scalar kernel (`beta`
/// applied to existing `y`). Falls back to the scalar kernel
/// when AVX2/FMA are not usable on this machine.
pub fn gemv_avx2(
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
    if !avx2_fma_usable() {
        return crate::gemm::gemv(m, n, a, x, y, alpha, beta);
    }
    // SAFETY (call of a `#[target_feature]` function):
    // 1. Pointer validity: `a`, `x` and `y` are borrowed
    //    slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..m*n` in `a`, `0..n` in `x`, `0..m` in `y`
    //    (lengths checked above).
    // 3. Alignment: all loads inside are unaligned
    //    (`_mm256_loadu_ps`); `&[f32]` gives 4-byte
    //    alignment, which is all `loadu` needs.
    // 4. Aliasing: `a` and `x` are shared borrows and only
    //    read; `y` is a unique borrow, written once per row
    //    after its row dot product is complete.
    // 5. Feature preconditions: `avx2` and `fma` were just
    //    confirmed with `is_x86_feature_detected!` above
    //    (and by the registry's `FeatureSet` check before
    //    dispatch reaches here).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { gemv_avx2_inner(m, n, a, x, y, alpha, beta) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma` are
/// usable on this CPU (see [`gemv_avx2`]); `a`, `x` and `y`
/// must have the lengths the dimensions require, and `m` and
/// `n` must both be non-zero.
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_avx2_inner(
    m: usize,
    n: usize,
    a: &[f32],
    x: &[f32],
    y: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let n8 = n / 8 * 8;
    // SAFETY (AVX2 per-row dot products):
    // 1. Pointer validity: `a`, `x` and `y` are borrowed
    //    slices, valid for their lengths and alive for the
    //    whole call.
    // 2. Bounds: for row `i`, the vector loop only runs
    //    while `j + 8 <= n8 <= n`, so loads stay inside
    //    row `i` (`i*n + j + 7 < (i+1)*n <= m*n`) and
    //    inside `x`; `buf` is a stack array of exactly 8
    //    `f32`; `y[i]` is written once per row with
    //    `i < m`.
    // 3. Alignment: only unaligned loads/stores
    //    (`loadu`/`storeu`) are used; no 32-byte alignment
    //    is assumed.
    // 4. Aliasing: `a` and `x` are only read; `y` is a
    //    unique borrow, and each `y[i]` is written only
    //    after its row's dot product (which reads `a`/`x`
    //    only) is complete.
    // 5. Feature preconditions: this function is only
    //    called from [`gemv_avx2`] after `avx2` and `fma`
    //    were confirmed with `is_x86_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        for i in 0..m {
            let mut acc = _mm256_setzero_ps();
            let mut j = 0;
            while j < n8 {
                let va = _mm256_loadu_ps(a.as_ptr().add(i * n + j));
                let vx = _mm256_loadu_ps(x.as_ptr().add(j));
                acc = _mm256_fmadd_ps(va, vx, acc);
                j += 8;
            }
            let mut buf = [0.0_f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), acc);
            let mut s = 0.0_f32;
            for v in buf {
                s += v;
            }
            for j in n8..n {
                s += a[i * n + j] * x[j];
            }
            y[i] = alpha * s + beta * y[i];
        }
    }
}

/// AVX2 GEMM. Same contract as [`crate::gemm::gemm`]:
/// `C = alpha * A * B + beta * C`, all row-major, `A`
/// `[m, k]`, `B` `[k, n]`, `C` `[m, n]`. The inner loop
/// processes 8 columns of `C` at a time, broadcasting each
/// `A[i, p]` and FMA-accumulating the corresponding row of
/// `B`; remaining columns use the scalar loop. Zero sizes
/// are handled like the scalar kernel (`beta` applied to
/// existing `C`). Falls back to the scalar kernel when
/// AVX2/FMA are not usable on this machine.
pub fn gemm_avx2(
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
    if !avx2_fma_usable() {
        return crate::gemm::gemm(dims, a, b, c, alpha, beta);
    }
    // SAFETY (call of a `#[target_feature]` function):
    // 1. Pointer validity: `a`, `b` and `c` are borrowed
    //    slices, valid for their lengths.
    // 2. Bounds: the inner function only touches
    //    `0..m*k` in `a`, `0..k*n` in `b`, `0..m*n` in `c`
    //    (lengths checked above).
    // 3. Alignment: all loads/stores inside are unaligned
    //    (`loadu`/`storeu`); `&[f32]` / `&mut [f32]` give
    //    4-byte alignment, which is all `loadu` needs.
    // 4. Aliasing: `a` and `b` are shared borrows and only
    //    read; `c` is a unique borrow, written once per
    //    `(i, j)` tile after its accumulation (which reads
    //    `a`/`b` only) is complete.
    // 5. Feature preconditions: `avx2` and `fma` were just
    //    confirmed with `is_x86_feature_detected!` above
    //    (and by the registry's `FeatureSet` check before
    //    dispatch reaches here).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { gemm_avx2_inner(dims, a, b, c, alpha, beta) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `avx2` and `fma` are
/// usable on this CPU (see [`gemm_avx2`]); `a`, `b` and `c`
/// must have the lengths the dimensions require, and `m`,
/// `n` and `k` must all be non-zero.
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_avx2_inner(
    dims: GemmDims,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let GemmDims { m, n, k } = dims;
    let n8 = n / 8 * 8;
    // SAFETY (AVX2 tiled GEMM):
    // 1. Pointer validity: `a`, `b` and `c` are borrowed
    //    slices, valid for their lengths and alive for the
    //    whole call.
    // 2. Bounds: the vector tile loop only runs while `j +
    //    8 <= n8 <= n`, so each 8-lane `B` load stays
    //    inside row `p` (`p*n + j + 7 < (p+1)*n <= k*n`)
    //    and each `C` load/store stays inside row `i`
    //    (`i*n + j + 7 < (i+1)*n <= m*n`); `a[i*k + p]`
    //    is in bounds for `i < m`, `p < k`; the scalar
    //    tail columns `n8..n` use the same indexing as
    //    the scalar kernel.
    // 3. Alignment: only unaligned loads/stores
    //    (`loadu`/`storeu`) are used; no 32-byte alignment
    //    is assumed.
    // 4. Aliasing: `a` and `b` are only read; `c` is a
    //    unique borrow, and each 8-wide `C` tile is written
    //    only after its accumulation over `k` (which reads
    //    `a`/`b` only) is complete.
    // 5. Feature preconditions: this function is only
    //    called from [`gemm_avx2`] after `avx2` and `fma`
    //    were confirmed with `is_x86_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        let alpha_v = _mm256_set1_ps(alpha);
        let beta_v = _mm256_set1_ps(beta);
        for i in 0..m {
            let mut j = 0;
            while j < n8 {
                let mut acc = _mm256_setzero_ps();
                for p in 0..k {
                    let a_ip = _mm256_set1_ps(a[i * k + p]);
                    let b_row = _mm256_loadu_ps(b.as_ptr().add(p * n + j));
                    acc = _mm256_fmadd_ps(a_ip, b_row, acc);
                }
                let c_ptr = c.as_mut_ptr().add(i * n + j);
                let c_old = _mm256_loadu_ps(c_ptr);
                let out = _mm256_add_ps(_mm256_mul_ps(alpha_v, acc), _mm256_mul_ps(beta_v, c_old));
                _mm256_storeu_ps(c_ptr, out);
                j += 8;
            }
            // Scalar tail columns.
            for j in n8..n {
                let mut s = 0.0_f32;
                for p in 0..k {
                    s += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = alpha * s + beta * c[i * n + j];
            }
        }
    }
}

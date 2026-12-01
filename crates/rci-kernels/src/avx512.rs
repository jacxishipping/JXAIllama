//! AVX-512 F32 GEMM (x86-64 only).
//!
//! M3 Slice 2 (AVX-512 variant). This is the optimized
//! counterpart of the scalar reference kernel in
//! [`crate::gemm`]: 16-wide F32 lanes, FMA accumulation,
//! scalar tail handling for column counts not divisible
//! by 16, and the same empty-input and `alpha`/`beta`
//! semantics as the scalar kernel. A simple blocked inner
//! loop is enough here; no M5-grade packing is attempted.
//!
//! The public function here is a *safe* wrapper: it
//! validates its inputs exactly like the scalar kernel,
//! then checks `avx512f` (+ `avx512bw`, `avx512vl` and
//! `fma`) with `is_x86_feature_detected!` and falls back
//! to the scalar implementation when the features are not
//! usable. The `#[target_feature]` inner function is
//! therefore only ever called after the features were
//! confirmed at runtime — never from build flags alone.
//! The registry dispatch in [`crate::registry`] adds a
//! second gate: it only selects the AVX-512 backend when
//! the `FeatureSet` (built from `rci-hardware` usable
//! features) contains the required features.
//!
//! `unsafe` blocks in this module are audited in
//! `docs/M3_AVX512_UNSAFE.md` (to be merged into
//! `docs/UNSAFE_POLICY.md` by the M3 coordinator); each
//! carries its 6-point safety case in a comment at the
//! block.
//!
//! MSRV note: the `_mm512_*` intrinsics used here were
//! stabilized in Rust 1.89, after the workspace
//! `rust-version = "1.85"`. The inner function below
//! carries `#[clippy::msrv = "1.89"]` so Clippy does not
//! flag them; the coordinator should consider bumping the
//! workspace MSRV to 1.89 when this module lands (the
//! current toolchain is 1.100.1, so this builds fine).

use std::arch::x86_64::{
    _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
    _mm512_setzero_ps, _mm512_storeu_ps,
};

use crate::error::KernelError;
use crate::gemm::GemmDims;

/// Whether AVX-512 (F/BW/VL) and FMA are usable on this CPU
/// right now.
fn avx512_fma_usable() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("fma")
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

/// AVX-512 GEMM. Same contract as [`crate::gemm::gemm`]:
/// `C = alpha * A * B + beta * C`, all row-major, `A`
/// `[m, k]`, `B` `[k, n]`, `C` `[m, n]`. The inner loop
/// processes 16 columns of `C` at a time, broadcasting each
/// `A[i, p]` and FMA-accumulating the corresponding row of
/// `B`; remaining columns use the scalar loop. Zero sizes
/// are handled like the scalar kernel (`beta` applied to
/// existing `C`). Falls back to the scalar kernel when
/// AVX-512/FMA are not usable on this machine.
pub fn gemm_avx512(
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
    if !avx512_fma_usable() {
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
    // 5. Feature preconditions: `avx512f`, `avx512bw`,
    //    `avx512vl` and `fma` were just confirmed with
    //    `is_x86_feature_detected!` above (and by the
    //    registry's `FeatureSet` check before dispatch
    //    reaches here).
    // 6. Thread-safety: pure function over caller-owned
    //    slices; no shared mutable state.
    unsafe { gemm_avx512_inner(dims, a, b, c, alpha, beta) }
    Ok(())
}

/// # Safety
///
/// The caller must have confirmed that `avx512f`,
/// `avx512bw`, `avx512vl` and `fma` are usable on this CPU
/// (see [`gemm_avx512`]); `a`, `b` and `c` must have the
/// lengths the dimensions require, and `m`, `n` and `k`
/// must all be non-zero.
//
// The `_mm512_*` intrinsics below stabilized in Rust
// 1.89; see the MSRV note in the module docs.
#[clippy::msrv = "1.89"]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn gemm_avx512_inner(
    dims: GemmDims,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let GemmDims { m, n, k } = dims;
    let n16 = n / 16 * 16;
    // SAFETY (AVX-512 tiled GEMM):
    // 1. Pointer validity: `a`, `b` and `c` are borrowed
    //    slices, valid for their lengths and alive for the
    //    whole call.
    // 2. Bounds: the vector tile loop only runs while `j +
    //    16 <= n16 <= n`, so each 16-lane `B` load stays
    //    inside row `p` (`p*n + j + 15 < (p+1)*n <= k*n`)
    //    and each `C` load/store stays inside row `i`
    //    (`i*n + j + 15 < (i+1)*n <= m*n`); `a[i*k + p]`
    //    is in bounds for `i < m`, `p < k`; the scalar
    //    tail columns `n16..n` use the same indexing as
    //    the scalar kernel.
    // 3. Alignment: only unaligned loads/stores
    //    (`loadu`/`storeu`) are used; no 64-byte alignment
    //    is assumed.
    // 4. Aliasing: `a` and `b` are only read; `c` is a
    //    unique borrow, and each 16-wide `C` tile is written
    //    only after its accumulation over `k` (which reads
    //    `a`/`b` only) is complete.
    // 5. Feature preconditions: this function is only
    //    called from [`gemm_avx512`] after `avx512f`,
    //    `avx512bw`, `avx512vl` and `fma` were confirmed
    //    with `is_x86_feature_detected!`.
    // 6. Thread-safety: operates only on its arguments and
    //    stack locals; no shared mutable state.
    unsafe {
        let alpha_v = _mm512_set1_ps(alpha);
        let beta_v = _mm512_set1_ps(beta);
        for i in 0..m {
            let mut j = 0;
            while j < n16 {
                let mut acc = _mm512_setzero_ps();
                for p in 0..k {
                    let a_ip = _mm512_set1_ps(a[i * k + p]);
                    let b_row = _mm512_loadu_ps(b.as_ptr().add(p * n + j));
                    acc = _mm512_fmadd_ps(a_ip, b_row, acc);
                }
                let c_ptr = c.as_mut_ptr().add(i * n + j);
                let c_old = _mm512_loadu_ps(c_ptr);
                let out = _mm512_add_ps(_mm512_mul_ps(alpha_v, acc), _mm512_mul_ps(beta_v, c_old));
                _mm512_storeu_ps(c_ptr, out);
                j += 16;
            }
            // Scalar tail columns.
            for j in n16..n {
                let mut s = 0.0_f32;
                for p in 0..k {
                    s += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = alpha * s + beta * c[i * n + j];
            }
        }
    }
}

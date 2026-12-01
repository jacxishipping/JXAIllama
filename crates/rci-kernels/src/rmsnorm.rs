//! RMSNorm reference kernel.
//!
//! `y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`
//! with `w` optional (all ones when absent). This is the Llama
//! RMSNorm used before Q/K/V projections and before the
//! feed-forward network, and as the final normalization.
//!
//! The mean is computed in f32, sequentially, in index order.

use crate::error::KernelError;

/// RMSNorm over one row. `weight` must be `None` or the same
/// length as `x`; `out` must match `x` in length. An empty `x`
/// is a no-op returning `Ok`.
pub fn rmsnorm(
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
    if let Some(w) = weight {
        if w.len() != x.len() {
            return Err(KernelError::ShapeMismatch {
                a: "x",
                a_len: x.len(),
                b: "weight",
                b_len: w.len(),
            });
        }
    }
    if x.is_empty() {
        return Ok(());
    }
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let rms = (sum_sq / x.len() as f32 + eps).sqrt();
    let inv = 1.0 / rms;
    for i in 0..x.len() {
        let w = weight.map_or(1.0, |w| w[i]);
        out[i] = x[i] * inv * w;
    }
    Ok(())
}

/// RMSNorm over each row of a `[rows, cols]` row-major matrix,
/// with an optional per-column `weight` of length `cols`.
pub fn rmsnorm_rows(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(KernelError::DimensionOverflow("x"))?;
    if x.len() != expected {
        return Err(KernelError::LengthMismatch {
            what: "x",
            expected,
            got: x.len(),
        });
    }
    if out.len() != expected {
        return Err(KernelError::LengthMismatch {
            what: "out",
            expected,
            got: out.len(),
        });
    }
    for r in 0..rows {
        rmsnorm(
            &x[r * cols..(r + 1) * cols],
            weight,
            eps,
            &mut out[r * cols..(r + 1) * cols],
        )?;
    }
    Ok(())
}

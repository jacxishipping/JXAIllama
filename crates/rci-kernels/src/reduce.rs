//! FP32 reduction scalar kernels.
//!
//! Accumulation is sequential, in index order, so results are
//! deterministic. SIMD kernels may accumulate in a different
//! order; the test plan's tolerances, not bitwise equality,
//! govern those comparisons.

use crate::error::KernelError;

/// Dot product `sum(a[i] * b[i])`, accumulated in index order.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, KernelError> {
    if a.len() != b.len() {
        return Err(KernelError::ShapeMismatch {
            a: "a",
            a_len: a.len(),
            b: "b",
            b_len: b.len(),
        });
    }
    let mut acc = 0.0_f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    Ok(acc)
}

/// Sum of all elements. An empty slice sums to 0.
#[must_use]
pub fn sum(a: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for &v in a {
        acc += v;
    }
    acc
}

/// Mean of all elements, or `None` for an empty slice.
#[must_use]
pub fn mean(a: &[f32]) -> Option<f32> {
    if a.is_empty() {
        return None;
    }
    Some(sum(a) / a.len() as f32)
}

//! FP32 elementwise scalar kernels.
//!
//! These are the reference implementations. Every optimized
//! kernel added later is validated against these, element for
//! element, within the tolerances the test plan defines.

use crate::error::KernelError;

fn check_same_length(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    if a.len() != b.len() {
        return Err(KernelError::ShapeMismatch {
            a: "a",
            a_len: a.len(),
            b: "b",
            b_len: b.len(),
        });
    }
    if out.len() != a.len() {
        return Err(KernelError::LengthMismatch {
            what: "out",
            expected: a.len(),
            got: out.len(),
        });
    }
    Ok(())
}

/// `out[i] = a[i] + b[i]`.
pub fn add(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    check_same_length(a, b, out)?;
    for i in 0..a.len() {
        out[i] = a[i] + b[i];
    }
    Ok(())
}

/// `out[i] = a[i] * b[i]`.
pub fn mul(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    check_same_length(a, b, out)?;
    for i in 0..a.len() {
        out[i] = a[i] * b[i];
    }
    Ok(())
}

/// `out[i] = a[i] * scale`.
pub fn scale(a: &[f32], scale: f32, out: &mut [f32]) -> Result<(), KernelError> {
    if out.len() != a.len() {
        return Err(KernelError::LengthMismatch {
            what: "out",
            expected: a.len(),
            got: out.len(),
        });
    }
    for i in 0..a.len() {
        out[i] = a[i] * scale;
    }
    Ok(())
}

/// `a[i] += b[i]`, in place.
pub fn add_in_place(a: &mut [f32], b: &[f32]) -> Result<(), KernelError> {
    if a.len() != b.len() {
        return Err(KernelError::ShapeMismatch {
            a: "a",
            a_len: a.len(),
            b: "b",
            b_len: b.len(),
        });
    }
    for i in 0..a.len() {
        a[i] += b[i];
    }
    Ok(())
}

/// `out[i] = 1 / (1 + exp(-x[i]))` (sigmoid), the scalar reference.
pub fn sigmoid(x: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    if out.len() != x.len() {
        return Err(KernelError::LengthMismatch {
            what: "out",
            expected: x.len(),
            got: out.len(),
        });
    }
    for i in 0..x.len() {
        out[i] = 1.0 / (1.0 + (-x[i]).exp());
    }
    Ok(())
}

/// `out[i] = x[i] * sigmoid(x[i])` (SiLU), the scalar reference
/// used by SwiGLU feed-forward networks.
pub fn silu(x: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    if out.len() != x.len() {
        return Err(KernelError::LengthMismatch {
            what: "out",
            expected: x.len(),
            got: out.len(),
        });
    }
    for i in 0..x.len() {
        out[i] = x[i] / (1.0 + (-x[i]).exp());
    }
    Ok(())
}

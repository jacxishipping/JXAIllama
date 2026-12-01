//! Scalar FP32 GEMM / GEMV reference kernels.
//!
//! All matrices are row-major. Accumulation is sequential over
//! `k`, in order, so results are deterministic.
//!
//! Zero-size handling: if any of `m`, `n`, `k` is 0, the kernel
//! is a no-op that still validates the slice lengths implied by
//! the dimensions (which are 0 for the empty dimension). A
//! `beta` term is applied to `c` only where `c` has elements.
//!
//! `C = alpha * A * B + beta * C`, with `A` `[m, k]`,
//! `B` `[k, n]`, `C` `[m, n]`.
//! `y = alpha * A * x + beta * y`, with `A` `[m, n]`,
//! `x` `[n]`, `y` `[m]`.

use rci_tensor::{DType, TensorView, TensorViewMut};

use crate::error::KernelError;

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

/// Dimensions of a GEMM: `A` is `[m, k]`, `B` is `[k, n]`,
/// `C` is `[m, n]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmDims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// Scalar GEMM. See the module docs for the layout and the
/// zero-size rule.
pub fn gemm(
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
        // No products to accumulate; apply beta to existing c.
        if beta != 1.0 {
            for v in c.iter_mut() {
                *v *= beta;
            }
        }
        return Ok(());
    }
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = alpha * acc + beta * c[i * n + j];
        }
    }
    Ok(())
}

/// Scalar GEMV. See the module docs for the layout and the
/// zero-size rule.
pub fn gemv(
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
    for i in 0..m {
        let mut acc = 0.0_f32;
        for j in 0..n {
            acc += a[i * n + j] * x[j];
        }
        y[i] = alpha * acc + beta * y[i];
    }
    Ok(())
}

fn check_f32_2d(
    view: &TensorView<'_>,
    what: &'static str,
    rows: usize,
    cols: usize,
) -> Result<(), KernelError> {
    if view.desc().dtype != DType::F32 || !view.desc().is_contiguous() {
        return Err(KernelError::TensorArgument { what });
    }
    if view.desc().shape.dims() != [rows, cols] {
        return Err(KernelError::TensorShape {
            what,
            actual: view.desc().shape.dims().to_vec(),
            expected: vec![rows, cols],
        });
    }
    Ok(())
}

/// GEMM over tensor views: `C = A * B` with `alpha = 1, beta = 0`,
/// `A` `[m, k]`, `B` `[k, n]`, `C` `[m, n]`, all contiguous F32.
pub fn gemm_tensors(
    a: &TensorView<'_>,
    b: &TensorView<'_>,
    c: &mut TensorViewMut<'_>,
) -> Result<(), KernelError> {
    let a_dims = a.desc().shape.dims();
    let b_dims = b.desc().shape.dims();
    let c_dims = c.desc().shape.dims();
    if a_dims.len() != 2 || b_dims.len() != 2 || c_dims.len() != 2 {
        return Err(KernelError::TensorArgument {
            what: "gemm operand",
        });
    }
    let (m, k) = (a_dims[0], a_dims[1]);
    let (k2, n) = (b_dims[0], b_dims[1]);
    if k != k2 || c_dims != [m, n] {
        return Err(KernelError::TensorShape {
            what: "c",
            actual: c_dims.to_vec(),
            expected: vec![m, n],
        });
    }
    check_f32_2d(a, "a", m, k)?;
    check_f32_2d(b, "b", k, n)?;
    let c_slice = c
        .as_f32_mut_slice()
        .ok_or(KernelError::TensorArgument { what: "c" })?;
    let a_slice = a
        .as_f32_slice()
        .ok_or(KernelError::TensorArgument { what: "a" })?;
    let b_slice = b
        .as_f32_slice()
        .ok_or(KernelError::TensorArgument { what: "b" })?;
    gemm(GemmDims { m, n, k }, a_slice, b_slice, c_slice, 1.0, 0.0)
}

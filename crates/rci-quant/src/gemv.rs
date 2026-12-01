//! Quantized GEMV: `y = W x` for a weight stored in ggml layout.
//!
//! The weight has `ne = [cols, rows]` and is contiguous over the
//! input (`cols`) dimension, so output row `j` occupies the `j`-th
//! contiguous chunk of [`row_bytes`](crate::row_bytes) bytes. Each
//! output row is dequantized one at a time into the caller-provided
//! `scratch` buffer (at least `cols` long) and then dotted with `x`
//! using plain sequential F32 accumulation — the same order as
//! `rci_kernels::gemv`, so the F32 path matches it exactly and the
//! quantized paths match a whole-tensor dequantize-then-`gemv`
//! reference up to float rounding (in practice bitwise, since the
//! accumulation order is identical).
//!
//! The full weight is never expanded to F32: only one row lives in
//! `scratch` at a time. This is what keeps a 1.1B-parameter model
//! (a full F32 expansion would be ~4.4 GB) usable on this machine.

use rci_tensor::DType;

use crate::decode::{dequantize, row_bytes};
use crate::error::QuantError;

/// Compute `y = W x` where `W` is a `rows x cols` weight stored in
/// ggml layout with the given dtype.
///
/// Supported dtypes are Q8_0, Q4_0 and F32. For the quantized
/// dtypes `cols` must be a multiple of 32 (the block size).
/// `weight` must hold exactly `rows * row_bytes(dtype, cols)` bytes,
/// `x` exactly `cols` elements, `y` exactly `rows` elements, and
/// `scratch` at least `cols` elements. Lengths are validated with
/// checked arithmetic; any mismatch is a [`QuantError`], never a
/// panic.
pub fn quantized_gemv(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), QuantError> {
    match dtype {
        DType::Q8_0 | DType::Q4_0 | DType::F32 => {}
        other => {
            return Err(QuantError::UnsupportedDtype {
                dtype: other,
                operation: "quantized_gemv",
            });
        }
    }
    if dtype.is_quantized() && cols % crate::decode::BLOCK_ELEMENTS != 0 {
        return Err(QuantError::ColsNotMultipleOfBlock { dtype, cols });
    }
    // `row_bytes` returns `None` only on overflow (quantized cols
    // are already known to be a whole number of blocks); report the
    // saturated value rather than panicking.
    let Some(row) = row_bytes(dtype, cols) else {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "weight data",
            expected: usize::MAX,
            got: weight.len(),
        });
    };
    let expected_weight = rows.saturating_mul(row);
    if weight.len() != expected_weight {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "weight data",
            expected: expected_weight,
            got: weight.len(),
        });
    }
    if x.len() != cols {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "input vector",
            expected: cols,
            got: x.len(),
        });
    }
    if y.len() != rows {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "output vector",
            expected: rows,
            got: y.len(),
        });
    }
    if scratch.len() < cols {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "scratch",
            expected: cols,
            got: scratch.len(),
        });
    }

    for j in 0..rows {
        // `j < rows` and `rows * row` did not overflow, so `j * row`
        // and `j * row + row` cannot overflow either, and the slice
        // is in bounds because `weight.len() == rows * row`.
        let row_data = &weight[j * row..(j + 1) * row];
        dequantize(dtype, row_data, &mut scratch[..cols])?;
        let mut acc = 0.0_f32;
        for (w, &xv) in scratch[..cols].iter().zip(x.iter()) {
            acc += *w * xv;
        }
        y[j] = acc;
    }
    Ok(())
}

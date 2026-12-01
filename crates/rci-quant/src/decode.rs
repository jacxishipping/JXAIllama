//! Scalar decoders for Q8_0, Q4_0, F16 and F32.
//!
//! Block layouts are the ggml / GGUF layouts (see
//! `rci_tensor::DType::quant_block`):
//!
//! * `Q8_0`: 32 elements per block, 34 bytes per block — a 2-byte
//!   little-endian F16 scale followed by 32 signed int8 values.
//!   Element `i` decodes to `scale * q[i]`.
//! * `Q4_0`: 32 elements per block, 18 bytes per block — a 2-byte
//!   little-endian F16 scale followed by 16 bytes of packed 4-bit
//!   values, low nibble first. Element `i` decodes to
//!   `scale * (nibble[i] - 8)`.
//! * `F16`: 2 bytes per element, little-endian IEEE half precision.
//! * `F32`: 4 bytes per element, little-endian IEEE single precision.
//!
//! All decoders are scalar and validate lengths with checked
//! arithmetic. Truncated or misaligned input is rejected with a
//! [`QuantError`]; the decoders never panic on bad lengths.

use half::f16;
use rci_tensor::DType;

use crate::error::QuantError;

/// Elements per block for the ggml quantized types (Q8_0, Q4_0).
pub const BLOCK_ELEMENTS: usize = 32;

/// Encoded bytes per Q8_0 block (2-byte F16 scale + 32 int8).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Encoded bytes per Q4_0 block (2-byte F16 scale + 16 packed nibble bytes).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Encoded byte count for `num_elements` elements of `dtype`.
///
/// Returns `None` when the dtype has no decoder here (anything other
/// than F32, F16, Q8_0, Q4_0), when a quantized element count is not
/// a whole number of 32-element blocks, or when the byte count would
/// overflow `usize`.
#[must_use]
pub fn encoded_bytes(dtype: DType, num_elements: usize) -> Option<usize> {
    match dtype {
        DType::F32 => num_elements.checked_mul(4),
        DType::F16 => num_elements.checked_mul(2),
        DType::Q8_0 | DType::Q4_0 => {
            if !num_elements.is_multiple_of(BLOCK_ELEMENTS) {
                return None;
            }
            let block_bytes = match dtype {
                DType::Q8_0 => Q8_0_BLOCK_BYTES,
                _ => Q4_0_BLOCK_BYTES,
            };
            num_elements
                .checked_div(BLOCK_ELEMENTS)
                .and_then(|blocks| blocks.checked_mul(block_bytes))
        }
        _ => None,
    }
}

/// Encoded byte count for one row of `cols` elements of `dtype`.
///
/// This is `encoded_bytes(dtype, cols)`; it returns `None` under the
/// same conditions, notably when `cols` is not a multiple of 32 for a
/// quantized dtype.
#[must_use]
pub fn row_bytes(dtype: DType, cols: usize) -> Option<usize> {
    encoded_bytes(dtype, cols)
}

/// Validate the lengths for decoding one quantized dtype.
///
/// Returns the number of whole blocks. `data` must be a whole number
/// of blocks and exactly the bytes for `out_len` elements; `out_len`
/// must itself be a whole number of blocks.
fn check_quant_lengths(
    dtype: DType,
    block_bytes: usize,
    data: &[u8],
    out_len: usize,
) -> Result<usize, QuantError> {
    if !out_len.is_multiple_of(BLOCK_ELEMENTS) {
        return Err(QuantError::InvalidBlockSize {
            dtype,
            what: "output elements",
            got: out_len,
            block_size: BLOCK_ELEMENTS,
        });
    }
    if !data.len().is_multiple_of(block_bytes) {
        return Err(QuantError::InvalidBlockSize {
            dtype,
            what: "encoded data",
            got: data.len(),
            block_size: block_bytes,
        });
    }
    let blocks = out_len / BLOCK_ELEMENTS;
    // `blocks * block_bytes` cannot overflow in practice (both are
    // bounded by the caller's slices), but never panic on it:
    // saturate and let the length check below report the mismatch.
    let expected = blocks.saturating_mul(block_bytes);
    if data.len() != expected {
        return Err(QuantError::LengthMismatch {
            dtype,
            what: "encoded data",
            expected,
            got: data.len(),
        });
    }
    Ok(blocks)
}

/// Read the F16 scale at the head of a quantized block.
fn block_scale(block: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32()
}

/// Decode Q8_0 data into F32.
///
/// `data` holds whole 34-byte blocks (2-byte F16 scale + 32 int8);
/// `out` must hold a whole number of 32-element blocks and exactly
/// match `data` in block count.
pub fn dequantize_q8_0(data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    check_quant_lengths(DType::Q8_0, Q8_0_BLOCK_BYTES, data, out.len())?;
    for (out_block, block) in out
        .chunks_mut(BLOCK_ELEMENTS)
        .zip(data.as_chunks::<Q8_0_BLOCK_BYTES>().0)
    {
        let scale = block_scale(block);
        for (dst, &q) in out_block.iter_mut().zip(&block[2..]) {
            *dst = scale * f32::from(q as i8);
        }
    }
    Ok(())
}

/// Decode Q4_0 data into F32.
///
/// `data` holds whole 18-byte blocks (2-byte F16 scale + 16 bytes of
/// packed nibbles, low nibble first); `out` must hold a whole number
/// of 32-element blocks and exactly match `data` in block count.
/// Element `i` decodes to `scale * (nibble[i] - 8)`.
pub fn dequantize_q4_0(data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    check_quant_lengths(DType::Q4_0, Q4_0_BLOCK_BYTES, data, out.len())?;
    for (out_block, block) in out
        .chunks_mut(BLOCK_ELEMENTS)
        .zip(data.as_chunks::<Q4_0_BLOCK_BYTES>().0)
    {
        let scale = block_scale(block);
        // Each packed byte holds two elements: low nibble first.
        for (pair, &byte) in out_block.chunks_mut(2).zip(&block[2..]) {
            pair[0] = scale * (f32::from(byte & 0x0f) - 8.0);
            pair[1] = scale * (f32::from(byte >> 4) - 8.0);
        }
    }
    Ok(())
}

/// Decode F16 data into F32.
///
/// `data` must hold exactly `2 * out.len()` bytes, little-endian.
pub fn dequantize_f16(data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let expected = out.len().saturating_mul(2);
    if data.len() != expected {
        return Err(QuantError::LengthMismatch {
            dtype: DType::F16,
            what: "encoded data",
            expected,
            got: data.len(),
        });
    }
    for (dst, pair) in out.iter_mut().zip(data.as_chunks::<2>().0) {
        *dst = f16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
    }
    Ok(())
}

/// Decode little-endian F32 data into F32.
///
/// `data` must hold exactly `4 * out.len()` bytes. This is a copy
/// with an endianness guarantee, kept as a decoder so the dispatcher
/// and the quantized GEMV share one code path.
pub fn dequantize_f32(data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let expected = out.len().saturating_mul(4);
    if data.len() != expected {
        return Err(QuantError::LengthMismatch {
            dtype: DType::F32,
            what: "encoded data",
            expected,
            got: data.len(),
        });
    }
    for (dst, quad) in out.iter_mut().zip(data.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
    }
    Ok(())
}

/// Decode `data` of the given dtype into F32.
///
/// Supported dtypes are Q8_0, Q4_0, F16 and F32. Any other dtype is
/// [`QuantError::UnsupportedDtype`]; length rules are those of the
/// per-type decoder.
pub fn dequantize(dtype: DType, data: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    match dtype {
        DType::Q8_0 => dequantize_q8_0(data, out),
        DType::Q4_0 => dequantize_q4_0(data, out),
        DType::F16 => dequantize_f16(data, out),
        DType::F32 => dequantize_f32(data, out),
        other => Err(QuantError::UnsupportedDtype {
            dtype: other,
            operation: "dequantize",
        }),
    }
}

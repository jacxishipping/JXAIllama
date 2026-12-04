//! Explicit quantization block descriptors.
//!
//! One descriptor per dtype that `rci-quant` can decode or
//! compute with: Q8_0, Q4_0, F16 and F32. The descriptor is
//! the single source of truth for a dtype's block layout —
//! elements per block, encoded bytes per block, and how the
//! values in a block are encoded — and every decoder and
//! quantized kernel in this crate reads it instead of
//! scattering magic numbers.
//!
//! Layouts (ggml / GGUF, see `rci_tensor::DType::quant_block`
//! and the GGUF type table in `rci-gguf`):
//!
//! * `Q8_0`: 32 elements per block, 34 bytes per block — a
//!   2-byte little-endian F16 scale, then 32 signed int8
//!   values. Element `i` decodes to `scale * q[i]`.
//! * `Q4_0`: 32 elements per block, 18 bytes per block — a
//!   2-byte little-endian F16 scale, then 16 bytes of packed
//!   4-bit values, low nibble first. Element `i` decodes to
//!   `scale * (nibble[i] - 8)`.
//! * `F16`: 1 element per block, 2 bytes per element,
//!   little-endian IEEE half precision, no scale.
//! * `F32`: 1 element per block, 4 bytes per element,
//!   little-endian IEEE single precision, no scale.
//!
//! Every other dtype — Q4_1, Q5_0, Q5_1, Q2K/Q3K/Q4K/Q5K/
//! Q6K/Q8K, the IQ variants, BF16, and the integer types —
//! has no descriptor here and is rejected explicitly by the
//! decoders and kernels with [`QuantError::UnsupportedDtype`].
//! The descriptor table is cross-checked against the GGUF
//! parser's ggml type table in `rci-model`'s tests, so the
//! two tables cannot drift apart silently.

use rci_tensor::DType;

use crate::error::QuantError;

/// Elements per block for the ggml quantized types (Q8_0, Q4_0).
pub const BLOCK_ELEMENTS: usize = 32;

/// Encoded bytes per Q8_0 block (2-byte F16 scale + 32 int8).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Encoded bytes per Q4_0 block (2-byte F16 scale + 16 packed nibble bytes).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// How the values in one block are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueEncoding {
    /// A 2-byte little-endian F16 scale at the head of the
    /// block, then one signed int8 per element.
    /// Element `i` decodes to `scale * q[i]`.
    Q8,
    /// A 2-byte little-endian F16 scale at the head of the
    /// block, then packed 4-bit values, low nibble first,
    /// one bias per element. Element `i` decodes to
    /// `scale * (nibble[i] + bias)`, where `bias` is -8 for
    /// Q4_0.
    Q4 {
        /// Added to each nibble value before scaling (-8
        /// for Q4_0).
        bias: i8,
    },
    /// Plain little-endian values, no scale, no packing:
    /// one F16 or F32 per element.
    Plain,
}

/// The block layout of one dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantDescriptor {
    /// The dtype this descriptor describes.
    pub dtype: DType,
    /// Elements per block (32 for quantized types, 1 for
    /// plain types).
    pub block_elements: usize,
    /// Encoded bytes per block (34 for Q8_0, 18 for Q4_0,
    /// 2 for F16, 4 for F32).
    pub block_bytes: usize,
    /// How the values in a block are encoded.
    pub encoding: ValueEncoding,
}

impl QuantDescriptor {
    /// Byte offset of the F16 scale within a block, for
    /// scaled encodings; `None` for plain types.
    #[must_use]
    pub fn scale_offset(self) -> Option<usize> {
        match self.encoding {
            ValueEncoding::Q8 | ValueEncoding::Q4 { .. } => Some(0),
            ValueEncoding::Plain => None,
        }
    }

    /// Whether this dtype stores elements in packed blocks
    /// (as opposed to one plain value per element).
    #[must_use]
    pub fn is_quantized(self) -> bool {
        !matches!(self.encoding, ValueEncoding::Plain)
    }
}

/// The descriptor for Q8_0: 32 elements, 34 bytes per block.
pub const Q8_0_DESCRIPTOR: QuantDescriptor = QuantDescriptor {
    dtype: DType::Q8_0,
    block_elements: BLOCK_ELEMENTS,
    block_bytes: Q8_0_BLOCK_BYTES,
    encoding: ValueEncoding::Q8,
};

/// The descriptor for Q4_0: 32 elements, 18 bytes per block.
pub const Q4_0_DESCRIPTOR: QuantDescriptor = QuantDescriptor {
    dtype: DType::Q4_0,
    block_elements: BLOCK_ELEMENTS,
    block_bytes: Q4_0_BLOCK_BYTES,
    encoding: ValueEncoding::Q4 { bias: -8 },
};

/// The descriptor for F16: 1 element, 2 bytes per block.
pub const F16_DESCRIPTOR: QuantDescriptor = QuantDescriptor {
    dtype: DType::F16,
    block_elements: 1,
    block_bytes: 2,
    encoding: ValueEncoding::Plain,
};

/// The descriptor for F32: 1 element, 4 bytes per block.
pub const F32_DESCRIPTOR: QuantDescriptor = QuantDescriptor {
    dtype: DType::F32,
    block_elements: 1,
    block_bytes: 4,
    encoding: ValueEncoding::Plain,
};

/// The descriptor for `dtype`, or `None` when the dtype has
/// no decoder or quantized compute path in this crate.
///
/// Supported: Q8_0, Q4_0, F16, F32. Everything else
/// (Q4_1, Q5_0, Q5_1, K-quants, IQ variants, BF16,
/// integer types) returns `None` and is rejected
/// explicitly by callers with
/// [`QuantError::UnsupportedDtype`].
#[must_use]
pub fn descriptor(dtype: DType) -> Option<&'static QuantDescriptor> {
    match dtype {
        DType::Q8_0 => Some(&Q8_0_DESCRIPTOR),
        DType::Q4_0 => Some(&Q4_0_DESCRIPTOR),
        DType::F16 => Some(&F16_DESCRIPTOR),
        DType::F32 => Some(&F32_DESCRIPTOR),
        _ => None,
    }
}

/// The descriptor for `dtype`, or an explicit
/// [`QuantError::UnsupportedDtype`] for `operation`.
pub fn descriptor_or_error(
    dtype: DType,
    operation: &'static str,
) -> Result<&'static QuantDescriptor, QuantError> {
    descriptor(dtype).ok_or(QuantError::UnsupportedDtype { dtype, operation })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rci_tensor::DType;

    #[test]
    fn supported_descriptors_match_the_documented_layouts() {
        let q8 = descriptor(DType::Q8_0).expect("Q8_0 descriptor");
        assert_eq!(q8.block_elements, 32);
        assert_eq!(q8.block_bytes, 34);
        assert_eq!(q8.scale_offset(), Some(0));
        assert!(q8.is_quantized());

        let q4 = descriptor(DType::Q4_0).expect("Q4_0 descriptor");
        assert_eq!(q4.block_elements, 32);
        assert_eq!(q4.block_bytes, 18);
        assert_eq!(q4.scale_offset(), Some(0));
        assert!(q4.is_quantized());

        let f16 = descriptor(DType::F16).expect("F16 descriptor");
        assert_eq!((f16.block_elements, f16.block_bytes), (1, 2));
        assert_eq!(f16.scale_offset(), None);
        assert!(!f16.is_quantized());

        let f32 = descriptor(DType::F32).expect("F32 descriptor");
        assert_eq!((f32.block_elements, f32.block_bytes), (1, 4));
        assert_eq!(f32.scale_offset(), None);
        assert!(!f32.is_quantized());
    }

    #[test]
    fn unsupported_dtypes_have_no_descriptor() {
        // Every dtype rci-quant must reject explicitly.
        for dtype in [
            DType::F64,
            DType::Bf16,
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::U32,
        ] {
            assert_eq!(descriptor(dtype), None, "{dtype:?} must have no descriptor");
            assert_eq!(
                descriptor_or_error(dtype, "dequantize"),
                Err(QuantError::UnsupportedDtype {
                    dtype,
                    operation: "dequantize",
                }),
                "{dtype:?} must be rejected explicitly"
            );
        }
    }
}

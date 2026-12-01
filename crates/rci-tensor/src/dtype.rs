//! Data types for `rci-tensor`.
//!
//! Quantized block layouts are the GGUF / ggml layouts that the
//! quantisation work (M4) will decode against reference fixtures:
//!
//! * `Q4_0`: 32 elements per block, 18 bytes per block
//!   (2-byte FP16 scale + 16 bytes of packed 4-bit values).
//! * `Q8_0`: 32 elements per block, 34 bytes per block
//!   (2-byte FP16 scale + 32 bytes of 8-bit values).
//!
//! Day 3 provides the metadata and validation only — no decoding.
//! Packed quantized blocks are never represented as ordinary
//! F32/F16 slices.

use serde::{Deserialize, Serialize};

/// Quantization block descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantBlock {
    /// Elements per block.
    pub elements_per_block: usize,
    /// Encoded bytes per block, including scale/minimum metadata.
    pub bytes_per_block: usize,
}

/// Element data type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    F32,
    F64,
    F16,
    Bf16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U32,
    Q4_0,
    Q8_0,
}

impl DType {
    /// Bytes per element for plain (non-quantized) types.
    /// Returns `None` for quantized types, whose element size is
    /// fractional — use [`DType::quant_block`] instead.
    #[must_use]
    pub fn element_size_bytes(self) -> Option<usize> {
        match self {
            Self::F32 | Self::I32 | Self::U32 => Some(4),
            Self::F64 | Self::I64 => Some(8),
            Self::F16 | Self::Bf16 | Self::I16 => Some(2),
            Self::I8 | Self::U8 => Some(1),
            Self::Q4_0 | Self::Q8_0 => None,
        }
    }

    /// Whether this dtype stores elements in packed blocks.
    #[must_use]
    pub fn is_quantized(self) -> bool {
        matches!(self, Self::Q4_0 | Self::Q8_0)
    }

    /// Block descriptor for quantized types, `None` otherwise.
    #[must_use]
    pub fn quant_block(self) -> Option<QuantBlock> {
        match self {
            Self::Q4_0 => Some(QuantBlock {
                elements_per_block: 32,
                bytes_per_block: 18,
            }),
            Self::Q8_0 => Some(QuantBlock {
                elements_per_block: 32,
                bytes_per_block: 34,
            }),
            _ => None,
        }
    }
}

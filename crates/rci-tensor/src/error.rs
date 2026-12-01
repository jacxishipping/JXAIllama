//! Tensor errors for `rci-tensor`.
//!
//! Errors carry actionable context (what was invalid, and why)
//! without leaking memory addresses or unsafe details.

use thiserror::Error;

/// Errors from tensor metadata validation and view creation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TensorError {
    /// Shape rank exceeds the supported maximum (8).
    #[error("invalid shape: rank {rank} exceeds maximum of 8")]
    RankTooLarge { rank: usize },

    /// Shape product overflows `usize`.
    #[error("invalid shape: element count overflows usize for shape {shape:?}")]
    ShapeOverflow { shape: Vec<usize> },

    /// Stride count does not match shape rank.
    #[error("invalid strides: expected {expected} strides for rank, got {got}")]
    StrideRankMismatch { expected: usize, got: usize },

    /// Stride arithmetic (max offset or byte length) overflows.
    #[error("invalid strides: offset or byte-length arithmetic overflows")]
    StrideOverflow,

    /// Quantized tensor element count is not a whole number of blocks.
    #[error(
        "invalid quantized shape: {elements} elements is not a whole number of {block}-element blocks for {dtype:?}"
    )]
    QuantizedShapeMismatch {
        elements: usize,
        block: usize,
        dtype: crate::dtype::DType,
    },

    /// Quantized tensors must be contiguous in this foundation
    /// implementation; strided quantized layouts are rejected.
    #[error(
        "invalid layout: quantized dtype {0:?} must be contiguous, strided layouts are unsupported"
    )]
    QuantizedMustBeContiguous(crate::dtype::DType),

    /// Byte length does not match the descriptor's required length.
    #[error("byte length mismatch: expected {expected} bytes, got {got}")]
    ByteLengthMismatch { expected: usize, got: usize },

    /// Byte length cannot be computed (overflow or invalid shape).
    #[error("byte length cannot be computed for this descriptor")]
    ByteLengthUncomputable,

    /// Data pointer does not meet the required alignment.
    #[error(
        "misaligned data: required alignment {required}, pointer alignment is not a multiple of it"
    )]
    Misaligned { required: usize },

    /// Alignment is not a power of two, is zero, or exceeds 4096.
    #[error("invalid alignment: {0} must be a power of two between 1 and 4096")]
    InvalidAlignment(usize),

    /// Index is out of bounds for its dimension.
    #[error("index out of bounds: dimension {dim} has size {size}, index {index}")]
    IndexOutOfBounds {
        dim: usize,
        size: usize,
        index: usize,
    },

    /// Wrong number of indices for the shape rank.
    #[error("wrong index count: expected {expected} indices, got {got}")]
    IndexCountMismatch { expected: usize, got: usize },

    /// Dtype does not match the requested typed access.
    #[error("dtype mismatch: tensor is {actual:?}, requested {requested:?}")]
    DTypeMismatch {
        actual: crate::dtype::DType,
        requested: crate::dtype::DType,
    },

    /// Typed access requires a contiguous tensor.
    #[error("typed slice access requires a contiguous tensor")]
    NotContiguous,
}

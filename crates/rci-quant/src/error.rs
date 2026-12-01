//! Error type for `rci-quant`.

use rci_tensor::DType;
use thiserror::Error;

/// Errors from quantization decoding and quantized GEMV.
///
/// Every variant names the dtype involved and, where applicable, the
/// expected and observed sizes, so a caller can report an actionable
/// message instead of a bare failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum QuantError {
    /// A byte or element count did not match the expected count.
    #[error("length mismatch for {dtype:?} {what}: expected {expected}, got {got}")]
    LengthMismatch {
        /// Dtype the operation was attempted with.
        dtype: DType,
        /// Which buffer or value mismatched.
        what: &'static str,
        /// Expected byte or element count.
        expected: usize,
        /// Observed byte or element count.
        got: usize,
    },

    /// The dtype has no decoder or GEMV path in this crate.
    #[error("unsupported dtype {dtype:?} for {operation}")]
    UnsupportedDtype {
        /// Dtype that was requested.
        dtype: DType,
        /// Operation that does not support it (`"dequantize"`,
        /// `"quantized_gemv"`).
        operation: &'static str,
    },

    /// A length that must be a whole number of blocks is not one
    /// (a truncated final block, or an output that cannot hold a
    /// whole number of blocks).
    #[error(
        "invalid block size for {dtype:?}: {what} is {got}, expected a multiple of {block_size}"
    )]
    InvalidBlockSize {
        /// Dtype the operation was attempted with.
        dtype: DType,
        /// Which length is not a whole number of blocks.
        what: &'static str,
        /// Observed length (bytes for encoded data, elements for output).
        got: usize,
        /// Block size the length must be a multiple of (bytes per
        /// block for encoded data, elements per block for output).
        block_size: usize,
    },

    /// A quantized operation needs `cols` to be a multiple of the
    /// 32-element block size.
    #[error("cols {cols} is not a multiple of 32 for quantized dtype {dtype:?}")]
    ColsNotMultipleOfBlock {
        /// Quantized dtype that was requested.
        dtype: DType,
        /// Column count that is not a multiple of 32.
        cols: usize,
    },
}

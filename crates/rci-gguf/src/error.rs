//! GGUF errors for `rci-gguf`.
//!
//! Every error is a safe rejection of untrusted input: no file
//! content is echoed into the message beyond a type id, a key
//! name, or a count.

use thiserror::Error;

/// Errors from GGUF parsing and validation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum GgufError {
    /// File is shorter than the 24-byte header.
    #[error("file is too short for a GGUF header: {0} bytes")]
    TooShort(usize),

    /// Magic bytes are not `GGUF`.
    #[error("bad magic: expected GGUF")]
    BadMagic,

    /// GGUF version is not supported (only 2 and 3 are supported;
    /// version 1 used 32-bit counts and is extinct).
    #[error("unsupported GGUF version: {0}")]
    UnsupportedVersion(u32),

    /// A count in the header exceeds the parser's limit.
    #[error("count exceeds limit: {what} count {count} exceeds {limit}")]
    CountExceedsLimit {
        what: &'static str,
        count: u64,
        limit: u64,
    },

    /// The reader ran past the end of the supplied bytes.
    #[error("truncated file: needed {needed} more bytes at offset {offset}")]
    Truncated { offset: usize, needed: usize },

    /// A string length exceeds the parser's limit.
    #[error("string length {0} exceeds limit {1}")]
    StringTooLong(u64, u64),

    /// A string is not valid UTF-8.
    #[error("string is not valid UTF-8")]
    InvalidUtf8,

    /// A metadata key is not valid ASCII, not hierarchical, or
    /// longer than 65,535 bytes (per the GGUF specification).
    #[error("invalid metadata key: {0:?}")]
    InvalidKey(String),

    /// A metadata key appears twice.
    #[error("duplicate metadata key: {0}")]
    DuplicateKey(String),

    /// A metadata value type tag is unknown.
    #[error("unknown metadata value type: {0}")]
    UnknownValueType(u32),

    /// A BOOL value byte is not 0 or 1.
    #[error("invalid bool value: {0}")]
    InvalidBool(u8),

    /// An array element type is ARRAY itself, which GGUF forbids
    /// (arrays are one-dimensional).
    #[error("array of arrays is not allowed in GGUF")]
    ArrayOfArrays,

    /// An array length exceeds the parser's limit.
    #[error("array length {0} exceeds limit {1}")]
    ArrayTooLong(u64, u64),

    /// A tensor name appears twice.
    #[error("duplicate tensor name: {0}")]
    DuplicateTensor(String),

    /// A tensor has zero dimensions or a zero-sized dimension.
    #[error("invalid tensor dimensions for {0:?}")]
    InvalidDimensions(String),

    /// A tensor has more dimensions than the supported maximum (8).
    #[error("tensor {0} has {1} dimensions, exceeding the maximum of 8")]
    TooManyDimensions(String, u32),

    /// A ggml type id is unknown or was removed from ggml.
    #[error("unsupported tensor type id: {0}")]
    UnsupportedTensorType(u32),

    /// A tensor's element count is not a whole number of blocks
    /// for its quantized type.
    #[error("tensor {0} has {1} elements, not a whole number of blocks for its type")]
    QuantizedShapeMismatch(String, u64),

    /// Tensor dimensions overflow u64 when multiplied.
    #[error("tensor {0} dimensions overflow")]
    DimensionOverflow(String),

    /// Tensor byte length overflows u64.
    #[error("tensor {0} byte length overflows")]
    ByteLengthOverflow(String),

    /// A tensor offset is not a multiple of the file alignment.
    #[error("tensor {0} offset {1} is not a multiple of alignment {2}")]
    UnalignedTensorOffset(String, u64, u64),

    /// A tensor's data range runs past the end of the file.
    #[error("tensor {0} data ends at {1}, past the end of the file ({2} bytes)")]
    TensorOutOfBounds(String, u64, u64),

    /// `general.alignment` is present but invalid.
    #[error("invalid general.alignment value: {0}")]
    InvalidAlignment(u64),

    /// The data section start cannot be computed.
    #[error("data section start overflows")]
    DataStartOverflow,

    /// Reading the file from disk failed (I/O, not a parse error).
    #[error("could not read file: {0}")]
    Io(String),
}

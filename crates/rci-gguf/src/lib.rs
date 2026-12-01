//! `rci-gguf`: GGUF parser and validated tensor directory.
//!
//! Sprint 01, Day 5. Parses the GGUF v2/v3 header, metadata
//! block and tensor directory from bytes, validates every
//! offset, length and alignment against the file length, and
//! rejects malformed or unsupported input explicitly. Tensor
//! data itself is not copied or decoded here.
//!
//! Model files are untrusted input: all counts, lengths and
//! arithmetic are bounded and checked. No `unsafe` code in
//! this crate.
//!
//! # Example
//!
//! ```
//! let mut bytes = b"GGUF".to_vec();
//! bytes.extend_from_slice(&3u32.to_le_bytes());
//! bytes.extend_from_slice(&0u64.to_le_bytes());
//! bytes.extend_from_slice(&0u64.to_le_bytes());
//! let file = rci_gguf::parse(&bytes).unwrap();
//! assert_eq!(file.version, 3);
//! ```

pub mod error;
pub mod parser;
pub mod reader;
pub mod types;

pub use error::GgufError;
pub use parser::parse;
pub use types::{GgufFile, GgufType, MetadataKv, MetadataValue, TensorInfo};

/// Parse a GGUF file from disk. The whole file is read into
/// memory — this is the Day 5 inspection path, not the mmap
/// loader (Day 6).
///
/// # Errors
///
/// [`GgufError::Io`] when the file cannot be read, or any
/// parse/validation error from [`parse`].
pub fn parse_file(path: &std::path::Path) -> Result<GgufFile, GgufError> {
    let bytes = std::fs::read(path).map_err(|e| GgufError::Io(e.to_string()))?;
    parse(&bytes)
}

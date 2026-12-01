//! GGUF types for `rci-gguf`.
//!
//! Format facts (GGUF v3, little-endian; verified against the
//! GGUF specification and ggml's type tables, 2026-12-01):
//!
//! * Header: magic `GGUF`, version u32, tensor_count u64,
//!   metadata_kv_count u64 — 24 bytes.
//! * A string is a u64 length followed by UTF-8 bytes, no NUL.
//! * `general.alignment` is a multiple of 8; 32 when absent.
//! * Tensor offsets are relative to the start of the tensor
//!   data area (after alignment padding).
//!
//! Supported versions are 2 and 3 only. Version 1 used 32-bit
//! counts and is extinct; big-endian v3 files have no flag and
//! are not supported (readers assume little-endian).

use serde::{Deserialize, Serialize};

use crate::error::GgufError;

/// GGUF magic bytes `GGUF`.
pub const GGUF_MAGIC: [u8; 4] = [0x47, 0x47, 0x55, 0x46];

/// Supported GGUF versions.
pub const SUPPORTED_VERSIONS: [u32; 2] = [2, 3];

/// Default tensor-data alignment when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Parser limits. These bound what a file can force us to
/// allocate or iterate; real models are far below them.
pub const MAX_METADATA_KV_COUNT: u64 = 100_000;
pub const MAX_TENSOR_COUNT: u64 = 100_000;
pub const MAX_KEY_LENGTH: u64 = 65_535;
pub const MAX_STRING_LENGTH: u64 = 1_048_576;
pub const MAX_ARRAY_LENGTH: u64 = 1_000_000;
pub const MAX_DIMENSIONS: u32 = 8;
pub const MAX_ALIGNMENT: u64 = 4096;

/// A ggml tensor type, by its GGUF type id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
}

impl GgufType {
    /// Map a ggml type id to a type. Unknown ids and ids for
    /// types removed from ggml (Q4_2, Q4_3) are rejected.
    ///
    /// # Errors
    ///
    /// [`GgufError::UnsupportedTensorType`] for unknown/removed ids.
    pub fn from_u32(id: u32) -> Result<Self, GgufError> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            _ => return Err(GgufError::UnsupportedTensorType(id)),
        })
    }

    /// ggml type id for this type.
    #[must_use]
    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
        }
    }

    /// `(elements_per_block, bytes_per_block)` for this type.
    /// Plain types have 1 element per block.
    #[must_use]
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 50),
            Self::Iq1S => (256, 50),
            Self::Iq4Nl => (32, 18),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 => (1, 8),
            Self::F64 => (1, 8),
            Self::Iq1M => (256, 56),
        }
    }

    /// Whether this type stores elements in packed blocks.
    #[must_use]
    pub fn is_quantized(self) -> bool {
        self.block().0 > 1
    }
}

/// One metadata value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    /// As a string, if this value is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// As a u32, if this value is a u32.
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            _ => None,
        }
    }

    /// As a u64, if this value is a u64.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }
}

/// One metadata key–value pair, in file order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetadataKv {
    pub key: String,
    pub value: MetadataValue,
}

/// One tensor's directory entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGUF order (as stored in the file).
    pub dimensions: Vec<u64>,
    pub dtype: GgufType,
    /// Offset relative to the start of the tensor data area.
    pub offset: u64,
    /// Byte length of the tensor data, computed from dimensions
    /// and type. Always present for a validated file.
    pub byte_length: u64,
}

impl TensorInfo {
    /// Total number of elements, or `None` on overflow.
    #[must_use]
    pub fn num_elements(&self) -> Option<u64> {
        self.dimensions
            .iter()
            .try_fold(1_u64, |acc, &d| acc.checked_mul(d))
    }
}

/// A parsed and validated GGUF file (header, metadata and tensor
/// directory only — tensor data itself is not copied).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: Vec<MetadataKv>,
    pub tensors: Vec<TensorInfo>,
    /// Alignment of the tensor data area (from
    /// `general.alignment`, or 32).
    pub alignment: u64,
    /// Absolute file offset where tensor data starts.
    pub data_start: u64,
    /// Length of the file that was parsed.
    pub file_length: u64,
}

impl GgufFile {
    /// Look up a metadata value by key.
    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata
            .iter()
            .find(|kv| kv.key == key)
            .map(|kv| &kv.value)
    }

    /// Look up a tensor by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Architecture string from `general.architecture`, if present.
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.metadata("general.architecture")
            .and_then(|v| v.as_str())
    }

    /// Absolute byte range of a tensor's data in the file.
    #[must_use]
    pub fn tensor_range(&self, tensor: &TensorInfo) -> (u64, u64) {
        let start = self.data_start + tensor.offset;
        (start, start + tensor.byte_length)
    }

    /// Bytes after the last tensor's data (trailing bytes belong
    /// to no tensor; a well-formed model file has none, but the
    /// format does not forbid them — report, do not silently
    /// ignore).
    #[must_use]
    pub fn trailing_bytes(&self) -> u64 {
        let end = self
            .tensors
            .iter()
            .map(|t| self.tensor_range(t).1)
            .max()
            .unwrap_or(self.data_start);
        self.file_length.saturating_sub(end)
    }
}

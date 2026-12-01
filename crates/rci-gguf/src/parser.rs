//! GGUF parser for `rci-gguf`.
//!
//! Parses the header, metadata block and tensor directory from a
//! byte slice, then validates offsets, dimensions, alignment and
//! data ranges against the file length. Tensor data itself is
//! not copied or decoded here.

use std::collections::BTreeSet;

use crate::error::GgufError;
use crate::reader::Reader;
use crate::types::{
    DEFAULT_ALIGNMENT, GGUF_MAGIC, GgufFile, GgufType, MAX_ALIGNMENT, MAX_ARRAY_LENGTH,
    MAX_DIMENSIONS, MAX_KEY_LENGTH, MAX_METADATA_KV_COUNT, MAX_STRING_LENGTH, MAX_TENSOR_COUNT,
    MetadataKv, MetadataValue, SUPPORTED_VERSIONS, TensorInfo,
};

/// Parse and validate a GGUF file from its bytes.
///
/// # Errors
///
/// Any [`GgufError`] — bad magic, unsupported version,
/// truncation, invalid metadata, unknown tensor type, or a
/// tensor range outside the file.
pub fn parse(bytes: &[u8]) -> Result<GgufFile, GgufError> {
    if bytes.len() < 24 {
        return Err(GgufError::TooShort(bytes.len()));
    }
    let mut reader = Reader::new(bytes);
    let magic = [reader.u8()?, reader.u8()?, reader.u8()?, reader.u8()?];
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic);
    }
    let version = reader.u32()?;
    if !SUPPORTED_VERSIONS.contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = reader.u64()?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(GgufError::CountExceedsLimit {
            what: "tensor",
            count: tensor_count,
            limit: MAX_TENSOR_COUNT,
        });
    }
    let metadata_kv_count = reader.u64()?;
    if metadata_kv_count > MAX_METADATA_KV_COUNT {
        return Err(GgufError::CountExceedsLimit {
            what: "metadata",
            count: metadata_kv_count,
            limit: MAX_METADATA_KV_COUNT,
        });
    }

    let metadata = parse_metadata(&mut reader, metadata_kv_count)?;
    let alignment = alignment_from(&metadata)?;
    let tensors = parse_tensors(&mut reader, tensor_count)?;

    let data_start =
        align_up(reader.pos() as u64, alignment).ok_or(GgufError::DataStartOverflow)?;
    validate_tensors(&tensors, data_start, bytes.len() as u64, alignment)?;

    Ok(GgufFile {
        version,
        metadata,
        tensors,
        alignment,
        data_start,
        file_length: bytes.len() as u64,
    })
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 {
        return Some(value);
    }
    let remainder = value % alignment;
    if remainder == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - remainder)
    }
}

fn parse_metadata(reader: &mut Reader<'_>, count: u64) -> Result<Vec<MetadataKv>, GgufError> {
    let mut out = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for _ in 0..count {
        let key = reader.string(MAX_KEY_LENGTH)?;
        if !valid_key(&key) {
            return Err(GgufError::InvalidKey(key));
        }
        if !seen.insert(key.clone()) {
            return Err(GgufError::DuplicateKey(key));
        }
        let value = parse_value(reader)?;
        out.push(MetadataKv { key, value });
    }
    Ok(out)
}

/// A metadata key must be ASCII, hierarchical
/// (`lower_snake_case` segments separated by `.`), and at most
/// 65,535 bytes (already enforced by the string limit).
fn valid_key(key: &str) -> bool {
    if key.is_empty() || !key.is_ascii() {
        return false;
    }
    key.split('.').all(|segment| {
        !segment.is_empty()
            && segment
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    })
}

fn parse_value(reader: &mut Reader<'_>) -> Result<MetadataValue, GgufError> {
    let tag = reader.u32()?;
    parse_value_typed(reader, tag)
}

fn parse_value_typed(reader: &mut Reader<'_>, tag: u32) -> Result<MetadataValue, GgufError> {
    Ok(match tag {
        0 => MetadataValue::U8(reader.u8()?),
        1 => MetadataValue::I8(reader.i8()?),
        2 => MetadataValue::U16(reader.u16()?),
        3 => MetadataValue::I16(reader.i16()?),
        4 => MetadataValue::U32(reader.u32()?),
        5 => MetadataValue::I32(reader.i32()?),
        6 => MetadataValue::F32(reader.f32()?),
        7 => {
            let b = reader.u8()?;
            match b {
                0 => MetadataValue::Bool(false),
                1 => MetadataValue::Bool(true),
                _ => return Err(GgufError::InvalidBool(b)),
            }
        }
        8 => MetadataValue::String(reader.string(MAX_STRING_LENGTH)?),
        9 => {
            let elem_tag = reader.u32()?;
            if elem_tag == 9 {
                return Err(GgufError::ArrayOfArrays);
            }
            if !matches!(elem_tag, 0..=12) {
                return Err(GgufError::UnknownValueType(elem_tag));
            }
            let len = reader.u64()?;
            if len > MAX_ARRAY_LENGTH {
                return Err(GgufError::ArrayTooLong(len, MAX_ARRAY_LENGTH));
            }
            let mut items = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
            for _ in 0..len {
                items.push(parse_value_typed(reader, elem_tag)?);
            }
            MetadataValue::Array(items)
        }
        10 => MetadataValue::U64(reader.u64()?),
        11 => MetadataValue::I64(reader.i64()?),
        12 => MetadataValue::F64(reader.f64()?),
        _ => return Err(GgufError::UnknownValueType(tag)),
    })
}

fn alignment_from(metadata: &[MetadataKv]) -> Result<u64, GgufError> {
    let Some(kv) = metadata.iter().find(|kv| kv.key == "general.alignment") else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let Some(value) = kv.value.as_u32() else {
        return Err(GgufError::InvalidAlignment(0));
    };
    let alignment = u64::from(value);
    if alignment == 0 || alignment % 8 != 0 || alignment > MAX_ALIGNMENT {
        return Err(GgufError::InvalidAlignment(alignment));
    }
    Ok(alignment)
}

fn parse_tensors(reader: &mut Reader<'_>, count: u64) -> Result<Vec<TensorInfo>, GgufError> {
    let mut out = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for _ in 0..count {
        let name = reader.string(MAX_STRING_LENGTH)?;
        if !seen.insert(name.clone()) {
            return Err(GgufError::DuplicateTensor(name));
        }
        let n_dims = reader.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMENSIONS {
            if n_dims == 0 {
                return Err(GgufError::InvalidDimensions(name));
            }
            return Err(GgufError::TooManyDimensions(name, n_dims));
        }
        let mut dimensions = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dimensions.push(reader.u64()?);
        }
        if dimensions.contains(&0) {
            return Err(GgufError::InvalidDimensions(name));
        }
        let dtype = GgufType::from_u32(reader.u32()?)?;
        let offset = reader.u64()?;
        let byte_length = tensor_byte_length(&name, &dimensions, dtype)?;
        out.push(TensorInfo {
            name,
            dimensions,
            dtype,
            offset,
            byte_length,
        });
    }
    Ok(out)
}

fn tensor_byte_length(name: &str, dimensions: &[u64], dtype: GgufType) -> Result<u64, GgufError> {
    let mut elements: u64 = 1;
    for &d in dimensions {
        elements = elements
            .checked_mul(d)
            .ok_or_else(|| GgufError::DimensionOverflow(name.to_string()))?;
    }
    let (block_elements, block_bytes) = dtype.block();
    if !elements.is_multiple_of(block_elements) {
        return Err(GgufError::QuantizedShapeMismatch(
            name.to_string(),
            elements,
        ));
    }
    let blocks = elements / block_elements;
    blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| GgufError::ByteLengthOverflow(name.to_string()))
}

fn validate_tensors(
    tensors: &[TensorInfo],
    data_start: u64,
    file_length: u64,
    alignment: u64,
) -> Result<(), GgufError> {
    for tensor in tensors {
        if tensor.offset % alignment != 0 {
            return Err(GgufError::UnalignedTensorOffset(
                tensor.name.clone(),
                tensor.offset,
                alignment,
            ));
        }
        let start = data_start.checked_add(tensor.offset).ok_or_else(|| {
            GgufError::TensorOutOfBounds(tensor.name.clone(), u64::MAX, file_length)
        })?;
        let end = start.checked_add(tensor.byte_length).ok_or_else(|| {
            GgufError::TensorOutOfBounds(tensor.name.clone(), u64::MAX, file_length)
        })?;
        if end > file_length {
            return Err(GgufError::TensorOutOfBounds(
                tensor.name.clone(),
                end,
                file_length,
            ));
        }
    }
    Ok(())
}

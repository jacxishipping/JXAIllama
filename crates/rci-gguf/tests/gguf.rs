use rci_gguf::{GgufError, GgufType, MetadataValue, parse};

// --- Fixture builder -------------------------------------------------------

fn gguf_string(s: &str) -> Vec<u8> {
    let mut out = (s.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(s.as_bytes());
    out
}

fn kv_string(key: &str, value: &str) -> Vec<u8> {
    let mut out = gguf_string(key);
    out.extend_from_slice(&8_u32.to_le_bytes());
    out.extend_from_slice(&gguf_string(value));
    out
}

fn kv_u32(key: &str, value: u32) -> Vec<u8> {
    let mut out = gguf_string(key);
    out.extend_from_slice(&4_u32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out
}

fn kv_array_string(key: &str, items: &[&str]) -> Vec<u8> {
    let mut out = gguf_string(key);
    out.extend_from_slice(&9_u32.to_le_bytes());
    out.extend_from_slice(&8_u32.to_le_bytes()); // element type STRING
    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for item in items {
        out.extend_from_slice(&gguf_string(item));
    }
    out
}

fn tensor_info(name: &str, dims: &[u64], type_id: u32, offset: u64) -> Vec<u8> {
    let mut out = gguf_string(name);
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&type_id.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// A valid minimal GGUF v3 file: two tensors, 40 bytes of data.
fn valid_file() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&2_u64.to_le_bytes()); // tensor count
    out.extend_from_slice(&5_u64.to_le_bytes()); // metadata kv count
    out.extend_from_slice(&kv_string("general.architecture", "llama"));
    out.extend_from_slice(&kv_u32("general.alignment", 32));
    out.extend_from_slice(&kv_u32("llama.context_length", 4096));
    out.extend_from_slice(&kv_string("general.name", "test"));
    out.extend_from_slice(&kv_array_string("tokenizer.ggml.tokens", &["a", "b"]));
    out.extend_from_slice(&tensor_info("token_embd.weight", &[4, 2], 0, 0));
    out.extend_from_slice(&tensor_info("blk.0.attn_norm.weight", &[4], 1, 32));
    let data_start = align_up(out.len(), 32);
    out.resize(data_start, 0);
    out.extend_from_slice(&[0_u8; 40]); // 32 bytes F32 + 8 bytes F16
    out
}

fn header_with(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out
}

// --- Valid fixtures --------------------------------------------------------

#[test]
fn valid_file_parses() {
    let bytes = valid_file();
    let file = parse(&bytes).unwrap();
    assert_eq!(file.version, 3);
    assert_eq!(file.alignment, 32);
    assert_eq!(file.architecture(), Some("llama"));
    assert_eq!(file.metadata.len(), 5);
    assert_eq!(
        file.metadata("llama.context_length"),
        Some(&MetadataValue::U32(4096))
    );
    assert_eq!(
        file.metadata("tokenizer.ggml.tokens"),
        Some(&MetadataValue::Array(vec![
            MetadataValue::String("a".to_string()),
            MetadataValue::String("b".to_string()),
        ]))
    );
    assert_eq!(file.tensors.len(), 2);
    let embd = file.tensor("token_embd.weight").unwrap();
    assert_eq!(embd.dtype, GgufType::F32);
    assert_eq!(embd.dimensions, vec![4, 2]);
    assert_eq!(embd.byte_length, 32);
    let norm = file.tensor("blk.0.attn_norm.weight").unwrap();
    assert_eq!(norm.dtype, GgufType::F16);
    assert_eq!(norm.byte_length, 8);
    assert_eq!(file.data_start % 32, 0);
    assert_eq!(file.trailing_bytes(), 0);
    assert_eq!(
        file.tensor_range(embd),
        (file.data_start, file.data_start + 32)
    );
}

#[test]
fn type_block_sizes_match_ggml() {
    // Spot-checks against ggml's type tables.
    assert_eq!(GgufType::Q4_0.block(), (32, 18));
    assert_eq!(GgufType::Q8_0.block(), (32, 34));
    assert_eq!(GgufType::Q4K.block(), (256, 144));
    assert_eq!(GgufType::Q6K.block(), (256, 210));
    assert_eq!(GgufType::Iq4Xs.block(), (256, 136));
    assert_eq!(GgufType::from_u32(0).unwrap(), GgufType::F32);
    assert_eq!(GgufType::from_u32(30).unwrap(), GgufType::Bf16);
    assert!(matches!(
        GgufType::from_u32(4),
        Err(GgufError::UnsupportedTensorType(4))
    ));
    assert!(matches!(
        GgufType::from_u32(99),
        Err(GgufError::UnsupportedTensorType(99))
    ));
}

#[test]
fn alignment_from_metadata_is_honoured() {
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&kv_u32("general.alignment", 64));
    let file = parse(&bytes).unwrap();
    assert_eq!(file.alignment, 64);
    assert_eq!(file.data_start % 64, 0);
}

// --- Malformed fixtures ----------------------------------------------------

#[test]
fn empty_and_short_files_fail() {
    assert!(matches!(parse(&[]), Err(GgufError::TooShort(0))));
    assert!(matches!(parse(b"GGU"), Err(GgufError::TooShort(3))));
}

#[test]
fn bad_magic_and_version_fail() {
    let mut bytes = valid_file();
    bytes[0] = b'X';
    assert!(matches!(parse(&bytes), Err(GgufError::BadMagic)));
    assert!(matches!(
        parse(&header_with(1, 0, 0)),
        Err(GgufError::UnsupportedVersion(1))
    ));
    assert!(matches!(
        parse(&header_with(99, 0, 0)),
        Err(GgufError::UnsupportedVersion(99))
    ));
}

#[test]
fn truncated_files_fail_safely() {
    let full = valid_file();
    // Truncate at several points: header, metadata, tensor info, data.
    for cut in [10, 24, 40, 80, full.len() - 20, full.len() - 1] {
        let result = parse(&full[..cut]);
        assert!(
            result.is_err(),
            "cut at {cut} parsed successfully: {result:?}"
        );
    }
}

#[test]
fn huge_counts_and_lengths_fail_without_allocating() {
    // Tensor count far above the limit: rejected from the header.
    assert!(matches!(
        parse(&header_with(3, u64::MAX, 0)),
        Err(GgufError::CountExceedsLimit { .. })
    ));
    // Metadata count far above the limit.
    assert!(matches!(
        parse(&header_with(3, 0, u64::MAX)),
        Err(GgufError::CountExceedsLimit { .. })
    ));
    // A string length that claims 2^64-1 bytes: rejected, not allocated.
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // key length
    assert!(matches!(parse(&bytes), Err(GgufError::StringTooLong(_, _))));
    // An array length far above the limit.
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&gguf_string("general.name"));
    bytes.extend_from_slice(&9_u32.to_le_bytes()); // ARRAY
    bytes.extend_from_slice(&4_u32.to_le_bytes()); // element U32
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(parse(&bytes), Err(GgufError::ArrayTooLong(_, _))));
}

#[test]
fn bad_metadata_values_fail() {
    // Unknown value type tag.
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&gguf_string("general.name"));
    bytes.extend_from_slice(&99_u32.to_le_bytes());
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::UnknownValueType(99))
    ));
    // Bool byte that is neither 0 nor 1.
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&gguf_string("general.name"));
    bytes.extend_from_slice(&7_u32.to_le_bytes());
    bytes.push(2);
    assert!(matches!(parse(&bytes), Err(GgufError::InvalidBool(2))));
    // Array of arrays.
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&gguf_string("general.name"));
    bytes.extend_from_slice(&9_u32.to_le_bytes());
    bytes.extend_from_slice(&9_u32.to_le_bytes());
    assert!(matches!(parse(&bytes), Err(GgufError::ArrayOfArrays)));
    // Invalid key: uppercase and a space.
    let mut bytes = header_with(3, 0, 1);
    bytes.extend_from_slice(&gguf_string("Bad Key"));
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    assert!(matches!(parse(&bytes), Err(GgufError::InvalidKey(_))));
    // Duplicate metadata key.
    let mut bytes = header_with(3, 0, 2);
    bytes.extend_from_slice(&kv_u32("general.name", 1));
    bytes.extend_from_slice(&kv_u32("general.name", 2));
    assert!(matches!(parse(&bytes), Err(GgufError::DuplicateKey(_))));
}

#[test]
fn bad_tensor_entries_fail() {
    // Unknown tensor type.
    let mut bytes = header_with(3, 1, 0);
    bytes.extend_from_slice(&tensor_info("w", &[4], 99, 0));
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::UnsupportedTensorType(99))
    ));
    // Zero dimension.
    let mut bytes = header_with(3, 1, 0);
    bytes.extend_from_slice(&tensor_info("w", &[0], 0, 0));
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::InvalidDimensions(_))
    ));
    // Q4_0 with 10 elements: not a whole number of blocks.
    let mut bytes = header_with(3, 1, 0);
    bytes.extend_from_slice(&tensor_info("w", &[10], 2, 0));
    bytes.resize(align_up(bytes.len(), 32) + 18, 0);
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::QuantizedShapeMismatch(_, _))
    ));
    // Duplicate tensor name.
    let mut bytes = header_with(3, 2, 0);
    bytes.extend_from_slice(&tensor_info("w", &[4], 0, 0));
    bytes.extend_from_slice(&tensor_info("w", &[4], 0, 16));
    assert!(matches!(parse(&bytes), Err(GgufError::DuplicateTensor(_))));
    // Unaligned tensor offset.
    let mut bytes = header_with(3, 1, 0);
    bytes.extend_from_slice(&tensor_info("w", &[4], 0, 1));
    bytes.resize(align_up(bytes.len(), 32) + 16, 0);
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::UnalignedTensorOffset(_, _, _))
    ));
    // Tensor data runs past the end of the file.
    let mut bytes = header_with(3, 1, 0);
    bytes.extend_from_slice(&tensor_info("w", &[4], 0, 0));
    // No data appended at all: data_start is past the file end.
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::TensorOutOfBounds(_, _, _))
    ));
}

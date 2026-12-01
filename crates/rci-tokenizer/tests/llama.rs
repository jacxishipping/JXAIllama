//! Tests for `LlamaTokenizer`: the real Llama (SentencePiece
//! BPE) tokenizer built from a GGUF file's tokenizer
//! metadata.
//!
//! The synthetic fixtures use a small hand-built vocabulary
//! whose merge chains are fully worked out in the comments,
//! so every expected id is derived from the fixture itself
//! (never from memory). A second set of tests runs against
//! the real TinyLlama file when it is present under
//! `models/` (skipped otherwise — the file is never
//! committed); the expected ids there were read off the
//! file's own vocabulary with the inspection probe and
//! cross-checked against an independent Python reference
//! implementation of the same algorithm.

use rci_core::{EngineError, InferenceError};
use rci_gguf::{GgufFile, MetadataKv, MetadataValue};
use rci_tokenizer::{LlamaTokenizer, Tokenizer};

// --- Fixture builders --------------------------------------------------------

// Token-type ids (ggml): 1 normal, 2 unknown, 3 control, 6 byte.
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const BYTE: i32 = 6;

/// The fixture vocabulary. Merge chains, with scores:
///
/// * `Hello`: `H`+`e` (1.0) -> `He`, +`l` (2.0) -> `Hel`,
///   +`l` (3.0) -> `Hell`, +`o` (4.0) -> `Hello`.
/// * `▁Hello`: the same chain, but the score-ordered merge
///   picks `He` (1.0) before `▁H` (0.5), then `▁He` (1.5),
///   `▁Hel` (2.5), `▁Hell` (3.5), `▁Hello` (4.5).
/// * `▁world`: `▁w` (0.6) -> `▁wo` (1.6) -> `▁wor` (2.6)
///   -> `▁worl` (3.6) -> `▁world` (4.6).
/// * `abc` discriminates merge order: `ab` scores 1.0,
///   `bc` scores 2.0, `abc` is not a token, so score order
///   gives `[a, bc]` while leftmost-first (all-zero scores)
///   gives `[ab, c]`.
/// * Byte tokens exist for `!` (0x21), the bytes of `€`
///   (0xE2 0x82 0xAC), and newline (0x0A). `,` is a normal
///   token; every other punctuation falls back to bytes.
const TOKENS: [&str; 37] = [
    "<unk>", "<s>", "</s>", // 0..=2
    "H", "e", "l", "o", // 3..=6
    "He", "Hel", "Hell", "Hello", // 7..=10
    "▁", "▁H", "▁He", "▁Hel", "▁Hell", "▁Hello", // 11..=16
    "w", "r", "d", // 17..=19
    "▁w", "▁wo", "▁wor", "▁worl", "▁world", // 20..=24
    "a", "b", "c", // 25..=27
    "ab", "bc", // 28..=29
    "<0x21>", "<0xE2>", "<0x82>", "<0xAC>", // 30..=33
    "é", "<0x0A>", ",", // 34..=36
];

const SCORES: [f32; 37] = [
    0.0, 0.0, 0.0, // 0..=2
    0.0, 0.0, 0.0, 0.0, // 3..=6
    1.0, 2.0, 3.0, 4.0, // 7..=10
    0.0, 0.5, 1.5, 2.5, 3.5, 4.5, // 11..=16
    0.0, 0.0, 0.0, // 17..=19
    0.6, 1.6, 2.6, 3.6, 4.6, // 20..=24
    0.0, 0.0, 0.0, // 25..=27
    1.0, 2.0, // 28..=29
    0.0, 0.0, 0.0, 0.0, // 30..=33
    0.0, 0.0, 0.0, // 34..=36
];

const TYPES: [i32; 37] = [
    UNKNOWN, CONTROL, CONTROL, // 0..=2
    NORMAL, NORMAL, NORMAL, NORMAL, // 3..=6
    NORMAL, NORMAL, NORMAL, NORMAL, // 7..=10
    NORMAL, NORMAL, NORMAL, NORMAL, NORMAL, NORMAL, // 11..=16
    NORMAL, NORMAL, NORMAL, // 17..=19
    NORMAL, NORMAL, NORMAL, NORMAL, NORMAL, // 20..=24
    NORMAL, NORMAL, NORMAL, // 25..=27
    NORMAL, NORMAL, // 28..=29
    BYTE, BYTE, BYTE, BYTE, // 30..=33
    NORMAL, BYTE, NORMAL, // 34..=36
];

fn kv_str(key: &str, value: &str) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::String(value.to_string()),
    }
}

fn kv_u32(key: &str, value: u32) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::U32(value),
    }
}

fn kv_bool(key: &str, value: bool) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::Bool(value),
    }
}

fn kv_string_array(key: &str, items: &[&str]) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::Array(
            items
                .iter()
                .map(|s| MetadataValue::String((*s).to_string()))
                .collect(),
        ),
    }
}

fn kv_f32_array(key: &str, items: &[f32]) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::Array(items.iter().map(|v| MetadataValue::F32(*v)).collect()),
    }
}

fn kv_i32_array(key: &str, items: &[i32]) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::Array(items.iter().map(|v| MetadataValue::I32(*v)).collect()),
    }
}

/// The complete synthetic Llama tokenizer file: model
/// `"llama"`, the fixture vocabulary, scores and token
/// types, BOS 1, EOS 2. `add_bos_token` / `add_eos_token`
/// are absent, so the llama.cpp defaults apply
/// (BOS added, EOS not added).
fn llama_file() -> GgufFile {
    GgufFile {
        version: 3,
        metadata: vec![
            kv_str("tokenizer.ggml.model", "llama"),
            kv_string_array("tokenizer.ggml.tokens", &TOKENS),
            kv_f32_array("tokenizer.ggml.scores", &SCORES),
            kv_i32_array("tokenizer.ggml.token_type", &TYPES),
            kv_u32("tokenizer.ggml.bos_token_id", 1),
            kv_u32("tokenizer.ggml.eos_token_id", 2),
        ],
        tensors: vec![],
        alignment: 32,
        data_start: 0,
        file_length: 0,
    }
}

fn tokenizer() -> LlamaTokenizer {
    LlamaTokenizer::from_gguf(&llama_file()).expect("fixture tokenizer builds")
}

/// `llama_file` with one metadata entry replaced (or
/// removed when `replacement` is `None`).
fn with_metadata(key: &str, replacement: Option<MetadataKv>) -> GgufFile {
    let mut file = llama_file();
    file.metadata.retain(|kv| kv.key != key);
    if let Some(kv) = replacement {
        file.metadata.push(kv);
    }
    file
}

// --- Construction ------------------------------------------------------------

#[test]
fn info_from_fixture() {
    let tok = tokenizer();
    let info = tok.info();
    assert_eq!(info.name, "llama");
    assert_eq!(info.vocab_size, 37);
    assert_eq!(info.bos_token_id, Some(1));
    assert_eq!(info.eos_token_id, Some(2));
    // llama.cpp defaults: add_bos true, add_eos false.
    assert!(tok.add_bos_token());
    assert!(!tok.add_eos_token());
    assert!(!tok.add_space_prefix());
    assert_eq!(tok.token_text(10), Some("Hello"));
    assert_eq!(tok.token_text(37), None);
}

#[test]
fn missing_tokens_is_invalid_config() {
    let file = with_metadata("tokenizer.ggml.tokens", None);
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("tokenizer.ggml.tokens"));
}

#[test]
fn missing_model_is_invalid_config() {
    let file = with_metadata("tokenizer.ggml.model", None);
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("tokenizer.ggml.model"));
}

#[test]
fn wrong_model_is_unsupported_architecture() {
    for model in ["gpt2", "bert", "LLAMA", ""] {
        let file = with_metadata(
            "tokenizer.ggml.model",
            Some(kv_str("tokenizer.ggml.model", model)),
        );
        let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
        assert!(
            matches!(
                err,
                EngineError::UnsupportedArchitecture { ref architecture, .. }
                if architecture == model
            ),
            "model {model:?} should be UnsupportedArchitecture, got {err}"
        );
    }
}

#[test]
fn empty_vocab_is_invalid_config() {
    let file = with_metadata(
        "tokenizer.ggml.tokens",
        Some(kv_string_array("tokenizer.ggml.tokens", &[])),
    );
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
}

#[test]
fn scores_length_mismatch_is_invalid_config() {
    let short: Vec<f32> = SCORES[..10].to_vec();
    let file = with_metadata(
        "tokenizer.ggml.scores",
        Some(kv_f32_array("tokenizer.ggml.scores", &short)),
    );
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("tokenizer.ggml.scores"));
}

#[test]
fn token_type_length_mismatch_is_invalid_config() {
    let short: Vec<i32> = TYPES[..5].to_vec();
    let file = with_metadata(
        "tokenizer.ggml.token_type",
        Some(kv_i32_array("tokenizer.ggml.token_type", &short)),
    );
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("tokenizer.ggml.token_type"));
}

#[test]
fn scores_absent_means_all_zero() {
    // Without a scores array the merges fall back to
    // leftmost-first: "abc" becomes [ab, c], not [a, bc].
    let file = with_metadata("tokenizer.ggml.scores", None);
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    assert_eq!(tok.encode("abc").unwrap(), vec![1, 28, 27]);
}

#[test]
fn token_type_absent_is_inferred_from_text() {
    let file = with_metadata("tokenizer.ggml.token_type", None);
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    // `<0x21>` is still a byte token by its spelling.
    assert_eq!(tok.encode("!").unwrap(), vec![1, 30]);
    assert_eq!(tok.decode(&[30]).unwrap(), "!");
    // `<s>` has no '▁', so it decodes verbatim either way.
    assert_eq!(tok.decode(&[1]).unwrap(), "<s>");
}

#[test]
fn bos_eos_ids_out_of_range_are_invalid_config() {
    for (key, id) in [
        ("tokenizer.ggml.bos_token_id", 37),
        ("tokenizer.ggml.eos_token_id", 100),
    ] {
        let file = with_metadata(key, Some(kv_u32(key, id)));
        let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
        assert!(matches!(err, EngineError::InvalidConfig { .. }));
        assert!(err.to_string().contains(key), "{err}");
    }
}

#[test]
fn bos_requested_without_bos_id_is_invalid_config() {
    // add_bos defaults to true, so a missing BOS id fails.
    let file = with_metadata("tokenizer.ggml.bos_token_id", None);
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("bos_token_id"));
    // add_eos true without an EOS id fails the same way.
    let mut file = with_metadata("tokenizer.ggml.eos_token_id", None);
    file.metadata
        .push(kv_bool("tokenizer.ggml.add_eos_token", true));
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("eos_token_id"));
}

#[test]
fn duplicate_tokens_are_invalid_config() {
    let mut dup = TOKENS.to_vec();
    dup[20] = "Hello";
    let file = with_metadata(
        "tokenizer.ggml.tokens",
        Some(kv_string_array("tokenizer.ggml.tokens", &dup)),
    );
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("Hello"));
}

#[test]
fn nan_score_is_invalid_config() {
    let mut scores = SCORES.to_vec();
    scores[10] = f32::NAN;
    let file = with_metadata(
        "tokenizer.ggml.scores",
        Some(kv_f32_array("tokenizer.ggml.scores", &scores)),
    );
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
    assert!(err.to_string().contains("NaN"));
}

#[test]
fn non_string_token_is_invalid_config() {
    let mut file = llama_file();
    file.metadata.retain(|kv| kv.key != "tokenizer.ggml.tokens");
    file.metadata.push(MetadataKv {
        key: "tokenizer.ggml.tokens".to_string(),
        value: MetadataValue::Array(vec![
            MetadataValue::String("a".to_string()),
            MetadataValue::U32(3),
        ]),
    });
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
}

#[test]
fn merges_referencing_unknown_pieces_are_tolerated() {
    // Decision (documented in src/llama.rs): the SPM
    // algorithm merges by score and never consults the
    // merges list, so a merge naming unknown pieces does
    // not make the file unusable. Construction succeeds
    // and encoding is unaffected.
    let file = with_metadata(
        "tokenizer.ggml.merges",
        Some(kv_string_array(
            "tokenizer.ggml.merges",
            &["Hello xyzzy", "▁ not_a_piece", "plugh"],
        )),
    );
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    assert_eq!(tok.encode("Hello").unwrap(), vec![1, 10]);
    // A merges array of the wrong type is still rejected.
    let mut file = llama_file();
    file.metadata.push(MetadataKv {
        key: "tokenizer.ggml.merges".to_string(),
        value: MetadataValue::U32(7),
    });
    let err = LlamaTokenizer::from_gguf(&file).unwrap_err();
    assert!(matches!(err, EngineError::InvalidConfig { .. }));
}

// --- Encode ------------------------------------------------------------------

#[test]
fn encode_single_piece_strings() {
    let tok = tokenizer();
    // Each of these is exactly one vocabulary piece (plus
    // the BOS the file defaults to adding).
    assert_eq!(tok.encode("Hello").unwrap(), vec![1, 10]);
    assert_eq!(tok.encode(" Hello").unwrap(), vec![1, 16]);
    assert_eq!(tok.encode(" world").unwrap(), vec![1, 24]);
    assert_eq!(tok.encode("a").unwrap(), vec![1, 25]);
    assert_eq!(tok.encode("é").unwrap(), vec![1, 34]);
    assert_eq!(tok.encode(" ").unwrap(), vec![1, 11]);
}

#[test]
fn encode_merges_by_score_not_by_position() {
    let tok = tokenizer();
    // "ab" scores 1.0, "bc" scores 2.0: the higher-scoring
    // pair merges first even though it starts later.
    assert_eq!(tok.encode("abc").unwrap(), vec![1, 25, 29]);
    assert_eq!(tok.encode("Hello world").unwrap(), vec![1, 10, 24]);
    assert_eq!(
        tok.encode("Hello, world!").unwrap(),
        vec![1, 10, 36, 24, 30]
    );
    assert_eq!(tok.encode("HelloHello").unwrap(), vec![1, 10, 10]);
}

#[test]
fn encode_all_zero_scores_merges_leftmost_first() {
    let file = with_metadata(
        "tokenizer.ggml.scores",
        Some(kv_f32_array(
            "tokenizer.ggml.scores",
            &vec![0.0; TOKENS.len()],
        )),
    );
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    // Ties break towards the leftmost pair (llama.cpp's
    // bigram comparator): "abc" becomes [ab, c].
    assert_eq!(tok.encode("abc").unwrap(), vec![1, 28, 27]);
    // "Hello" still forms as one piece via leftmost merges.
    assert_eq!(tok.encode("Hello").unwrap(), vec![1, 10]);
    assert_eq!(tok.encode(" Hello").unwrap(), vec![1, 16]);
}

#[test]
fn encode_empty_is_just_bos() {
    let tok = tokenizer();
    assert_eq!(tok.encode("").unwrap(), vec![1]);
}

#[test]
fn encode_byte_fallback() {
    let tok = tokenizer();
    // '!' is not a piece: one byte token for 0x21.
    assert_eq!(tok.encode("!").unwrap(), vec![1, 30]);
    // '€' (U+20AC) is not a piece: three byte tokens.
    assert_eq!(tok.encode("€").unwrap(), vec![1, 31, 32, 33]);
    // Newline is not a piece: the <0x0A> byte token.
    assert_eq!(tok.encode("a\nb").unwrap(), vec![1, 25, 35, 26]);
    // A character whose byte token is missing cannot be
    // encoded: '~' (0x7E) has no byte token in the fixture.
    let err = tok.encode("~").unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(err.to_string().contains("0x7E"));
}

#[test]
fn encode_bos_eos_flags() {
    // No BOS.
    let mut file = with_metadata(
        "tokenizer.ggml.add_bos_token",
        Some(kv_bool("tokenizer.ggml.add_bos_token", false)),
    );
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    assert!(!tok.add_bos_token());
    assert_eq!(tok.encode("Hello").unwrap(), vec![10]);
    assert_eq!(tok.encode("").unwrap(), Vec::<u32>::new());

    // EOS appended.
    file = with_metadata(
        "tokenizer.ggml.add_eos_token",
        Some(kv_bool("tokenizer.ggml.add_eos_token", true)),
    );
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    assert!(tok.add_eos_token());
    assert_eq!(tok.encode("Hello").unwrap(), vec![1, 10, 2]);

    // Neither BOS nor EOS.
    file = with_metadata(
        "tokenizer.ggml.add_bos_token",
        Some(kv_bool("tokenizer.ggml.add_bos_token", false)),
    );
    file.metadata
        .push(kv_bool("tokenizer.ggml.add_eos_token", true));
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    assert_eq!(tok.encode("Hello").unwrap(), vec![10, 2]);
}

#[test]
fn encode_space_prefix() {
    // With add_space_prefix, "Hello" is tokenized as if it
    // started with a space: "▁Hello" is one piece.
    let file = with_metadata(
        "tokenizer.ggml.add_space_prefix",
        Some(kv_bool("tokenizer.ggml.add_space_prefix", true)),
    );
    let tok = LlamaTokenizer::from_gguf(&file).unwrap();
    assert!(tok.add_space_prefix());
    assert_eq!(tok.encode("Hello").unwrap(), vec![1, 16]);
}

// --- Decode ------------------------------------------------------------------

#[test]
fn decode_single_tokens() {
    let tok = tokenizer();
    assert_eq!(tok.decode(&[10]).unwrap(), "Hello");
    assert_eq!(tok.decode(&[16]).unwrap(), " Hello");
    assert_eq!(tok.decode(&[24]).unwrap(), " world");
    assert_eq!(tok.decode(&[11]).unwrap(), " ");
    // Special tokens decode verbatim, including BOS/EOS.
    assert_eq!(tok.decode(&[1]).unwrap(), "<s>");
    assert_eq!(tok.decode(&[2]).unwrap(), "</s>");
    assert_eq!(tok.decode(&[0]).unwrap(), "<unk>");
    assert_eq!(tok.decode(&[]).unwrap(), "");
    assert_eq!(tok.decode(&[1, 10, 24]).unwrap(), "<s>Hello world");
}

#[test]
fn decode_byte_tokens() {
    let tok = tokenizer();
    assert_eq!(tok.decode(&[30]).unwrap(), "!");
    assert_eq!(tok.decode(&[31, 32, 33]).unwrap(), "€");
    assert_eq!(tok.decode(&[25, 35, 26]).unwrap(), "a\nb");
}

#[test]
fn decode_rejects_out_of_range_tokens() {
    let tok = tokenizer();
    tok.validate_token(0).unwrap();
    tok.validate_token(36).unwrap();
    let err = tok.validate_token(37).unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(err.to_string().contains("37"));
    let err = tok.decode(&[10, 37]).unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(err.to_string().contains("37"));
    assert!(tok.decode(&[u32::MAX]).is_err());
}

#[test]
fn decode_rejects_invalid_utf8() {
    let tok = tokenizer();
    // 0xE2 on its own is never valid UTF-8.
    let err = tok.decode(&[31]).unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(err.to_string().contains("UTF-8"));
}

// --- Round-trips ---------------------------------------------------------------

#[test]
fn round_trip_fixture_strings() {
    let tok = tokenizer();
    for text in [
        "",
        "Hello",
        " Hello",
        "Hello world",
        "Hello, world!",
        "HelloHello",
        "abc",
        "aéb",
        "€!",
        "a\nb",
        " ",
        "  ",
        "Hello world Hello world",
    ] {
        let ids = tok.encode(text).unwrap();
        // The first id is BOS (1); the rest decode to the text.
        assert_eq!(ids[0], 1, "BOS for {text:?}");
        assert_eq!(tok.decode(&ids[1..]).unwrap(), text, "round-trip {text:?}");
        assert_eq!(tok.decode(&ids).unwrap(), format!("<s>{text}"));
    }
}

// --- Real TinyLlama file -------------------------------------------------------
//
// Skipped when the model file is absent (it is never
// committed). Expected ids were read off the file's own
// vocabulary and cross-checked with an independent Python
// reference implementation of the same algorithm.

fn real_file_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf")
}

fn real_tokenizer() -> Option<LlamaTokenizer> {
    let path = real_file_path();
    if !path.exists() {
        return None;
    }
    let file = rci_gguf::parse_file(&path).expect("real model file parses");
    Some(LlamaTokenizer::from_gguf(&file).expect("real tokenizer builds"))
}

#[test]
fn real_file_info() {
    let Some(tok) = real_tokenizer() else {
        return;
    };
    let info = tok.info();
    assert_eq!(info.name, "llama");
    assert_eq!(info.vocab_size, 32000);
    assert_eq!(info.bos_token_id, Some(1));
    assert_eq!(info.eos_token_id, Some(2));
    // The file carries no add_bos/add_eos keys: llama.cpp
    // defaults (BOS added, EOS not added).
    assert!(tok.add_bos_token());
    assert!(!tok.add_eos_token());
    assert!(!tok.add_space_prefix());
}

#[test]
fn real_file_single_piece_encodings() {
    let Some(tok) = real_tokenizer() else {
        return;
    };
    // Each string is exactly one vocabulary piece (plus BOS).
    // Ids read off the file's own tokenizer.ggml.tokens.
    assert_eq!(tok.encode("Hello").unwrap(), vec![1, 10994]);
    assert_eq!(tok.encode(" Hello").unwrap(), vec![1, 15043]);
    assert_eq!(tok.encode("The").unwrap(), vec![1, 1576]);
    assert_eq!(tok.encode(" the").unwrap(), vec![1, 278]);
    assert_eq!(tok.encode("Hello world").unwrap(), vec![1, 10994, 3186]);
    assert_eq!(
        tok.encode("Hello, world!").unwrap(),
        vec![1, 10994, 29892, 3186, 29991]
    );
    assert_eq!(
        tok.encode("What is the capital of France?").unwrap(),
        vec![1, 5618, 338, 278, 7483, 310, 3444, 29973]
    );
    assert_eq!(
        tok.encode("12345").unwrap(),
        vec![1, 29896, 29906, 29941, 29946, 29945]
    );
    assert_eq!(tok.encode("").unwrap(), vec![1]);
}

#[test]
fn real_file_round_trips() {
    let Some(tok) = real_tokenizer() else {
        return;
    };
    for text in [
        "Hello",
        "Hello, world!",
        "What is the capital of France?",
        "héllo → wörld ✓",
        "Hello\nworld",
        "Hello\n\nworld",
        "1234567890",
        "The quick brown fox jumps over the lazy dog.",
        "   leading and trailing   ",
        "café",
        "tab\there",
        "2 + 2 = 4",
        "https://example.com/path?q=1",
        "!!!",
        "...",
    ] {
        let ids = tok.encode(text).unwrap();
        assert_eq!(ids[0], 1, "BOS for {text:?}");
        assert_eq!(tok.decode(&ids[1..]).unwrap(), text, "round-trip {text:?}");
        for &id in &ids {
            tok.validate_token(id).unwrap();
        }
    }
}

#[test]
fn real_file_chat_prompt_round_trip() {
    let Some(tok) = real_tokenizer() else {
        return;
    };
    // A chat-style prompt as the model's chat template
    // builds it: '<|user|>\n' + content + eos_token.
    // '<|user|>' is not a vocabulary token, so it encodes
    // as ordinary pieces; '</s>' likewise.
    let prompt = "<|user|>\nWhat is the capital of France?</s>";
    let ids = tok.encode(prompt).unwrap();
    assert_eq!(ids[0], 1, "BOS");
    assert_eq!(tok.decode(&ids[1..]).unwrap(), prompt);
    let prompt = "<|user|>\nHello</s>";
    let ids = tok.encode(prompt).unwrap();
    assert_eq!(tok.decode(&ids[1..]).unwrap(), prompt);
}

#[test]
fn real_file_decode_special_tokens() {
    let Some(tok) = real_tokenizer() else {
        return;
    };
    assert_eq!(tok.decode(&[0]).unwrap(), "<unk>");
    assert_eq!(tok.decode(&[1]).unwrap(), "<s>");
    assert_eq!(tok.decode(&[2]).unwrap(), "</s>");
    // Newline is the <0x0A> byte token (id 13).
    assert_eq!(tok.decode(&[13]).unwrap(), "\n");
    assert!(tok.decode(&[32000]).is_err());
    assert!(tok.validate_token(32000).is_err());
    assert!(tok.validate_token(31999).is_ok());
}

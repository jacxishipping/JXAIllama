//! Tests for `rci-tokenizer`: the `NullTokenizer` test
//! implementation and token-id bounds checking.

use rci_core::{EngineError, InferenceError};
use rci_tokenizer::{NullTokenizer, Tokenizer, TokenizerInfo};

#[test]
fn null_tokenizer_info() {
    let tok = NullTokenizer::new();
    let info = tok.info();
    assert_eq!(info.name, "null");
    assert_eq!(info.vocab_size, 256);
    assert_eq!(info.bos_token_id, Some(0));
    assert_eq!(info.eos_token_id, Some(1));
    assert_eq!(NullTokenizer::default().info(), info);
}

#[test]
fn encode_decode_round_trip_ascii() {
    let tok = NullTokenizer::new();
    for text in [
        "",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
    ] {
        let tokens = tok.encode(text).unwrap();
        assert_eq!(tokens.len(), text.len(), "one token per byte");
        assert_eq!(tok.decode(&tokens).unwrap(), text);
    }
}

#[test]
fn encode_maps_each_byte_to_its_value() {
    let tok = NullTokenizer::new();
    assert_eq!(tok.encode("ABC").unwrap(), vec![65, 66, 67]);
    assert_eq!(tok.encode("a").unwrap(), vec![97]);
    assert!(tok.encode("").unwrap().is_empty());
}

#[test]
fn encode_decode_round_trip_non_ascii_utf8() {
    let tok = NullTokenizer::new();
    let text = "héllo → wörld ✓";
    let tokens = tok.encode(text).unwrap();
    assert_eq!(tokens.len(), text.len());
    assert_eq!(tok.decode(&tokens).unwrap(), text);
}

#[test]
fn token_bounds_at_vocab_size_256() {
    let tok = NullTokenizer::new();
    // 255 is the last valid id; 256 is the first invalid one.
    tok.validate_token(0).unwrap();
    tok.validate_token(255).unwrap();
    let err = tok.validate_token(256).unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(
        err.to_string().contains("256"),
        "message names the bad id: {err}"
    );
    assert!(tok.validate_token(10_000).is_err());
}

#[test]
fn decode_rejects_out_of_range_tokens() {
    let tok = NullTokenizer::new();
    assert_eq!(tok.decode(&[72, 105]).unwrap(), "Hi");
    assert_eq!(tok.decode(&[]).unwrap(), "");
    let err = tok.decode(&[72, 256]).unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(err.to_string().contains("256"));
    assert!(tok.decode(&[u32::MAX]).is_err());
}

#[test]
fn decode_rejects_bytes_that_are_not_valid_utf8() {
    let tok = NullTokenizer::new();
    // 0xFF on its own is never valid UTF-8.
    let err = tok.decode(&[0xFF]).unwrap_err();
    assert!(matches!(err, InferenceError::InvalidInput { .. }));
    assert!(err.to_string().contains("UTF-8"));
}

#[test]
fn tokenizer_info_validation() {
    let ok = TokenizerInfo::new("test", 1000, Some(0), Some(1)).unwrap();
    assert_eq!(ok.vocab_size, 1000);
    assert_eq!(ok.bos_token_id, Some(0));

    assert!(matches!(
        TokenizerInfo::new("test", 0, None, None).unwrap_err(),
        EngineError::InvalidConfig { .. }
    ));
    assert!(matches!(
        TokenizerInfo::new("", 100, None, None).unwrap_err(),
        EngineError::InvalidConfig { .. }
    ));
    let err = TokenizerInfo::new("test", 256, Some(256), None).unwrap_err();
    assert!(err.to_string().contains("bos_token_id"));
    let err = TokenizerInfo::new("test", 256, None, Some(300)).unwrap_err();
    assert!(err.to_string().contains("eos_token_id"));
    // No special tokens is fine.
    TokenizerInfo::new("test", 256, None, None).unwrap();
}

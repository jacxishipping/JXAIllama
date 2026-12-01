//! Tokenizer interface: metadata, the [`Tokenizer`] trait,
//! and a test-only implementation.
//!
//! M1, slice 4. No real tokenizer format is chosen yet —
//! that is M2/M7 work. This crate therefore defines only the
//! interface a real tokenizer will implement, plus
//! [`NullTokenizer`], a deterministic test implementation.
//!
//! # Error-type choice
//!
//! Construction failures (bad vocab size, a special-token id
//! outside the vocabulary) are [`EngineError`] — they are
//! configuration errors, found when the tokenizer is built.
//! `encode` / `decode` / `validate_token` failures are
//! [`InferenceError`]: those are inference-time operations
//! (bad token ids, undecodable bytes), and slice 5's session
//! API returns `InferenceError`, so a tokenizer used inside a
//! session reports the same error type as the session itself.
//! Out-of-range token ids are `InferenceError::InvalidInput`,
//! not `EngineError::InvalidConfig`: the id is caller-supplied
//! inference input, not engine configuration.

use rci_core::{EngineError, InferenceError};

/// Metadata describing a tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerInfo {
    /// Tokenizer name (e.g. `"null"` for the test tokenizer,
    /// or a model name for a real one).
    pub name: String,
    /// Number of tokens in the vocabulary. Token ids are valid
    /// in `0..vocab_size`.
    pub vocab_size: u32,
    /// Beginning-of-sequence token id, if the tokenizer has one.
    pub bos_token_id: Option<u32>,
    /// End-of-sequence token id, if the tokenizer has one.
    pub eos_token_id: Option<u32>,
}

impl TokenizerInfo {
    /// Build a [`TokenizerInfo`], validating it.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidConfig`] when the name is empty,
    /// `vocab_size` is zero, or a special-token id is outside
    /// `0..vocab_size`.
    pub fn new(
        name: impl Into<String>,
        vocab_size: u32,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
    ) -> Result<Self, EngineError> {
        let name = name.into();
        if name.is_empty() {
            return Err(EngineError::InvalidConfig {
                reason: "tokenizer name must not be empty".to_string(),
            });
        }
        if vocab_size == 0 {
            return Err(EngineError::InvalidConfig {
                reason: "tokenizer vocab_size must be greater than 0: \
                    a vocabulary with no tokens cannot encode or decode anything"
                    .to_string(),
            });
        }
        for (label, id) in [
            ("bos_token_id", bos_token_id),
            ("eos_token_id", eos_token_id),
        ] {
            if let Some(id) = id {
                if id >= vocab_size {
                    return Err(EngineError::InvalidConfig {
                        reason: format!(
                            "{label} is {id}, but it must be less than vocab_size {vocab_size}: \
                            use a special-token id inside the vocabulary"
                        ),
                    });
                }
            }
        }
        Ok(Self {
            name,
            vocab_size,
            bos_token_id,
            eos_token_id,
        })
    }
}

/// A tokenizer: text in, token ids out, and back.
///
/// Implementors must reject token ids outside
/// `0..info().vocab_size` from `decode` and `validate_token`
/// with [`InferenceError::InvalidInput`]. `encode` must reject
/// nothing for valid UTF-8 input beyond that bound — every
/// token it emits must itself pass `validate_token`.
pub trait Tokenizer {
    /// Metadata for this tokenizer.
    fn info(&self) -> &TokenizerInfo;

    /// Encode text into token ids.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] when the text cannot be
    /// represented (an implementation that cannot encode some
    /// input reports it here rather than emitting invalid ids).
    fn encode(&self, text: &str) -> Result<Vec<u32>, InferenceError>;

    /// Decode token ids back into text.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] when any token id is
    /// outside `0..vocab_size`, or the ids do not decode to
    /// valid text.
    fn decode(&self, tokens: &[u32]) -> Result<String, InferenceError>;

    /// Check one token id against the vocabulary.
    ///
    /// The default implementation checks `id < vocab_size`;
    /// implementors with extra constraints (reserved ids, for
    /// example) may override it, but must still reject ids
    /// outside the vocabulary.
    ///
    /// # Errors
    ///
    /// [`InferenceError::InvalidInput`] when `id` is outside
    /// `0..vocab_size`.
    fn validate_token(&self, id: u32) -> Result<(), InferenceError> {
        let vocab_size = self.info().vocab_size;
        if id >= vocab_size {
            return Err(InferenceError::InvalidInput {
                reason: format!(
                    "token id {id} is out of range for a vocabulary of {vocab_size} tokens \
                    (valid ids are 0..{vocab_size})"
                ),
            });
        }
        Ok(())
    }
}

/// A test-only tokenizer: each byte is one token.
///
/// `NullTokenizer` maps each UTF-8 byte of the input to the
/// token id with the same value, and decodes by mapping token
/// ids back to bytes. It is deterministic and exactly reversible
/// for any text whose bytes round-trip through UTF-8 (which is
/// all valid UTF-8 text). It understands no vocabulary, no
/// merge rules, and no real tokenizer format — it exists so
/// sessions and pipelines can be exercised end to end before
/// a real tokenizer is chosen (M2/M7). Do not use it as a real
/// tokenizer: it would treat every byte as a token and knows
/// nothing about the model's actual vocabulary.
///
/// Metadata: name `"null"`, `vocab_size` 256 (one token per byte
/// value), `bos_token_id` 0, `eos_token_id` 1.
#[derive(Clone, Debug)]
pub struct NullTokenizer {
    info: TokenizerInfo,
}

impl NullTokenizer {
    /// Build the test tokenizer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            info: TokenizerInfo {
                name: "null".to_string(),
                vocab_size: 256,
                bos_token_id: Some(0),
                eos_token_id: Some(1),
            },
        }
    }
}

impl Default for NullTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer for NullTokenizer {
    fn info(&self) -> &TokenizerInfo {
        &self.info
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, InferenceError> {
        Ok(text.bytes().map(u32::from).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, InferenceError> {
        let mut bytes = Vec::with_capacity(tokens.len());
        for &id in tokens {
            self.validate_token(id)?;
            bytes.push(u8::try_from(id).map_err(|_| InferenceError::InvalidInput {
                reason: format!(
                    "token id {id} is out of range for a vocabulary of {} tokens \
                    (valid ids are 0..{})",
                    self.info.vocab_size, self.info.vocab_size
                ),
            })?);
        }
        String::from_utf8(bytes).map_err(|_| InferenceError::InvalidInput {
            reason: "decoded tokens are not valid UTF-8: \
                the token sequence does not form a valid UTF-8 string"
                .to_string(),
        })
    }
}

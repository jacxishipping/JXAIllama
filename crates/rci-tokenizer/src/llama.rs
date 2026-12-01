//! A real Llama (SentencePiece BPE) tokenizer, built from a
//! GGUF file's own `tokenizer.ggml.*` metadata.
//!
//! M2, slice 4. This is the first real tokenizer in the
//! workspace: it implements the llama.cpp SentencePiece BPE
//! algorithm, score-based merging with a leftmost tie-break,
//! over the vocabulary the model file itself carries.
//!
//! # Algorithm (llama.cpp `llm_tokenizer_spm_session`)
//!
//! Encode:
//!
//! 1. If `tokenizer.ggml.add_space_prefix` is set, a space is
//!    prepended to the input (the "dummy prefix"; absent in the
//!    TinyLlama file, so off by default).
//! 2. Every `' '` is replaced with `'▁'` (U+2581,
//!    `llama_escape_whitespace`).
//! 3. The escaped text is split into UTF-8 characters, one
//!    symbol each.
//! 4. Adjacent symbol pairs whose concatenation is a vocabulary
//!    token are merged, highest merged-token score first; ties
//!    break towards the leftmost pair (llama.cpp's bigram
//!    comparator is `(l.score < r.score) || (l.score == r.score
//!    && l.left > r.left)`). Merging repeats until no adjacent
//!    pair forms a vocabulary token.
//! 5. A symbol that is not itself a vocabulary token falls back
//!    to one `<0xXX>` byte token per UTF-8 byte (llama.cpp's
//!    `resegment` byte fallback).
//! 6. BOS is prepended iff `add_bos_token` is true; EOS is
//!    appended iff `add_eos_token` is true.
//!
//! Decode is the inverse at the piece level
//! (`llama_vocab::token_to_piece` for SPM): byte tokens
//! (`<0xXX>`) emit their byte, normal tokens have `'▁'`
//! replaced with `' '`, and special/unknown/user-defined
//! tokens are copied verbatim (`<s>` decodes to the literal
//! string `"<s>"`). The concatenated bytes must be valid
//! UTF-8, otherwise decoding fails.
//!
//! # Facts read from the TinyLlama file, not assumed
//!
//! The reference model
//! (`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, GGUF v3) has
//! 32000 tokens, 32000 scores, and 61249 merges. **Every
//! score in the file is exactly `0.0`** (verified by
//! inspection), so in practice step 4 above is a
//! leftmost-first greedy merge for this model; the
//! score-ordered merge is still implemented in full, so a
//! file with real scores merges by score. The file carries no
//! `tokenizer.ggml.add_bos_token` / `add_eos_token` keys, so
//! the llama.cpp defaults apply: BOS is added, EOS is not.
//!
//! # What the merges list is (not) used for
//!
//! llama.cpp's SPM tokenizer never consults
//! `tokenizer.ggml.merges` at runtime — merges are driven by
//! the per-token scores. This implementation follows that:
//! the merges array is type-checked when present (it must be
//! an array of strings) but its entries are **not** used, and
//! a merge referencing an unknown piece is tolerated rather
//! than rejected, because the file is still perfectly usable
//! for SPM tokenization without it. The merges are not
//! retained in memory.
//!
//! # What is not implemented
//!
//! `encode` treats its input as raw text only: it does not
//! parse special-token spellings inside the input (llama.cpp's
//! `parse_special` behaviour). A literal `"<s>"` in the input
//! is tokenized as ordinary characters, and BOS/EOS are added
//! only via the `add_bos_token` / `add_eos_token` flags. The
//! `tokenizer.ggml.unknown_token_id` is not used: unknown
//! characters fall back to byte tokens, never to `<unk>`,
//! exactly as in llama.cpp's SPM `resegment`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use rci_core::{EngineError, InferenceError};
use rci_gguf::{GgufFile, MetadataValue};

use crate::tokenizer::{Tokenizer, TokenizerInfo};

/// U+2581 LOWER ONE EIGHTH BLOCK, SentencePiece's written
/// form of a space.
const SPACE_MARKER: char = '\u{2581}';

/// The kind of one vocabulary token, from
/// `tokenizer.ggml.token_type` when the file carries it
/// (ggml token-type ids: 0 undefined, 1 normal, 2 unknown,
/// 3 control, 4 user-defined, 5 unused, 6 byte). When the
/// file has no token-type array, a token is classified from
/// its text: `<0xXX>` is a byte token, anything else is
/// normal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokenKind {
    Undefined,
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenKind {
    /// Map a ggml token-type id to a kind. Ids outside
    /// 0..=6 are treated as undefined, matching llama.cpp
    /// (which defaults unknown type ids to
    /// `LLAMA_TOKEN_ATTR_UNDEFINED`).
    fn from_i32(value: i32) -> Self {
        match value {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Undefined,
        }
    }
}

/// Parse a `<0xHH>` byte-token spelling into its byte.
/// Returns `None` when the text is not exactly a byte token.
fn parse_byte_token(text: &str) -> Option<u8> {
    let bytes = text.as_bytes();
    if bytes.len() != 6
        || bytes[0] != b'<'
        || bytes[1] != b'0'
        || bytes[2] != b'x'
        || bytes[5] != b'>'
    {
        return None;
    }
    u8::from_str_radix(&text[3..5], 16).ok()
}

/// One merge candidate in the work queue.
///
/// Ordered so the highest score pops first, with ties broken
/// towards the smallest `left` index — llama.cpp's
/// `llm_bigram_spm::comparator`.
#[derive(Clone, Copy, Debug)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    /// Byte length of the merged text, recorded when the
    /// bigram was queued; a queued bigram is stale when the
    /// symbols no longer have this combined length.
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}

impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Scores are never NaN: `from_gguf` rejects NaN
        // scores, so `partial_cmp` always returns `Some`.
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

/// One symbol in the merge chain: a span of the escaped
/// input text, linked to its neighbours. A symbol whose
/// `len` is 0 has been merged away.
#[derive(Clone, Copy, Debug)]
struct Symbol {
    prev: i32,
    next: i32,
    start: usize,
    len: usize,
}

/// A real Llama (SentencePiece BPE) tokenizer.
///
/// Built from a GGUF file's tokenizer metadata with
/// [`LlamaTokenizer::from_gguf`]. See the module
/// documentation for the algorithm and for the facts read
/// from the TinyLlama file.
#[derive(Clone, Debug)]
pub struct LlamaTokenizer {
    info: TokenizerInfo,
    /// Token strings by id.
    tokens: Vec<String>,
    /// Score of each token, from `tokenizer.ggml.scores`
    /// (all `0.0` when the file has no scores array).
    scores: Vec<f32>,
    /// Kind of each token.
    kinds: Vec<TokenKind>,
    /// Token id by token string.
    token_to_id: HashMap<String, u32>,
    /// Token id of byte value `b`, from the `<0xXX>` byte
    /// tokens, when the vocabulary defines one.
    byte_to_id: [Option<u32>; 256],
    add_bos_token: bool,
    add_eos_token: bool,
    add_space_prefix: bool,
}

/// Name of a [`MetadataValue`] variant, for error messages.
fn value_type_name(value: &MetadataValue) -> &'static str {
    match value {
        MetadataValue::U8(_) => "u8",
        MetadataValue::I8(_) => "i8",
        MetadataValue::U16(_) => "u16",
        MetadataValue::I16(_) => "i16",
        MetadataValue::U32(_) => "u32",
        MetadataValue::I32(_) => "i32",
        MetadataValue::F32(_) => "f32",
        MetadataValue::Bool(_) => "bool",
        MetadataValue::String(_) => "string",
        MetadataValue::Array(_) => "array",
        MetadataValue::U64(_) => "u64",
        MetadataValue::I64(_) => "i64",
        MetadataValue::F64(_) => "f64",
    }
}

fn invalid_config(reason: String) -> EngineError {
    EngineError::InvalidConfig { reason }
}

/// Read a required metadata key. Missing keys are
/// [`EngineError::InvalidConfig`]: the file is malformed for
/// a Llama tokenizer without them.
fn required_metadata<'a>(file: &'a GgufFile, key: &str) -> Result<&'a MetadataValue, EngineError> {
    file.metadata(key).ok_or_else(|| {
        invalid_config(format!(
            "missing required metadata key '{key}': a Llama tokenizer needs this key; \
            re-export the model with a complete tokenizer"
        ))
    })
}

/// Extract an array of strings from a metadata value.
fn string_array(value: &MetadataValue, key: &str) -> Result<Vec<String>, EngineError> {
    match value {
        MetadataValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item {
                    MetadataValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(invalid_config(format!(
                            "'{key}' element {i} must be a string, got {}: \
                            the tokenizer arrays must contain only strings",
                            value_type_name(other)
                        )));
                    }
                }
            }
            Ok(out)
        }
        other => Err(invalid_config(format!(
            "'{key}' must be an array of strings, got {}",
            value_type_name(other)
        ))),
    }
}

/// Extract an array of f32 from a metadata value.
fn f32_array(value: &MetadataValue, key: &str) -> Result<Vec<f32>, EngineError> {
    match value {
        MetadataValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item {
                    MetadataValue::F32(v) => out.push(*v),
                    other => {
                        return Err(invalid_config(format!(
                            "'{key}' element {i} must be f32, got {}: \
                            the tokenizer scores must contain only f32 values",
                            value_type_name(other)
                        )));
                    }
                }
            }
            Ok(out)
        }
        other => Err(invalid_config(format!(
            "'{key}' must be an array of f32, got {}",
            value_type_name(other)
        ))),
    }
}

/// Extract an array of i32 from a metadata value.
fn i32_array(value: &MetadataValue, key: &str) -> Result<Vec<i32>, EngineError> {
    match value {
        MetadataValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item {
                    MetadataValue::I32(v) => out.push(*v),
                    other => {
                        return Err(invalid_config(format!(
                            "'{key}' element {i} must be i32, got {}: \
                            the tokenizer token types must contain only i32 values",
                            value_type_name(other)
                        )));
                    }
                }
            }
            Ok(out)
        }
        other => Err(invalid_config(format!(
            "'{key}' must be an array of i32, got {}",
            value_type_name(other)
        ))),
    }
}

/// Extract a u32 from a metadata value.
fn as_u32(value: &MetadataValue, key: &str) -> Result<u32, EngineError> {
    match value {
        MetadataValue::U32(v) => Ok(*v),
        other => Err(invalid_config(format!(
            "'{key}' must be a u32, got {}",
            value_type_name(other)
        ))),
    }
}

/// Extract a bool from a metadata value.
fn as_bool(value: &MetadataValue, key: &str) -> Result<bool, EngineError> {
    match value {
        MetadataValue::Bool(v) => Ok(*v),
        other => Err(invalid_config(format!(
            "'{key}' must be a bool, got {}",
            value_type_name(other)
        ))),
    }
}

impl LlamaTokenizer {
    /// Build a tokenizer from a parsed GGUF file's tokenizer
    /// metadata.
    ///
    /// Reads `tokenizer.ggml.model` (must be exactly
    /// `"llama"`), `tokenizer.ggml.tokens` (array of strings),
    /// `tokenizer.ggml.scores` (array of f32, same length as
    /// the tokens; absent means all scores are `0.0`),
    /// `tokenizer.ggml.token_type` (array of i32, same length
    /// as the tokens; absent means kinds are inferred from
    /// the token text), `tokenizer.ggml.merges` (array of
    /// strings when present; type-checked only, see the
    /// module documentation),
    /// `tokenizer.ggml.bos_token_id` /
    /// `tokenizer.ggml.eos_token_id` (u32), and
    /// `tokenizer.ggml.add_bos_token` /
    /// `tokenizer.ggml.add_eos_token` /
    /// `tokenizer.ggml.add_space_prefix` (bool, defaulting to
    /// `true` / `false` / `false`, the llama.cpp defaults).
    ///
    /// # Errors
    ///
    /// [`EngineError::UnsupportedArchitecture`] when
    /// `tokenizer.ggml.model` is present but is not
    /// `"llama"`. [`EngineError::InvalidConfig`] when a
    /// required key is missing or has the wrong type, the
    /// vocabulary is empty, tokens and scores (or token
    /// types) have different lengths, a token string is empty
    /// or duplicated, a score is NaN, a byte token is
    /// malformed or duplicated, or a special-token id is out
    /// of range — or when BOS/EOS is requested but its id is
    /// missing.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, EngineError> {
        // Tokenizer model: exactly "llama".
        let model = match required_metadata(file, "tokenizer.ggml.model")? {
            MetadataValue::String(s) => s,
            other => {
                return Err(invalid_config(format!(
                    "'tokenizer.ggml.model' must be a string, got {}",
                    value_type_name(other)
                )));
            }
        };
        if model != "llama" {
            return Err(EngineError::UnsupportedArchitecture {
                architecture: model.clone(),
                detail: "only the 'llama' (SentencePiece BPE) tokenizer is supported by \
                    LlamaTokenizer: use a model whose tokenizer.ggml.model is \"llama\""
                    .to_string(),
            });
        }

        // Vocabulary: non-empty, unique, non-empty strings.
        let tokens = string_array(
            required_metadata(file, "tokenizer.ggml.tokens")?,
            "tokenizer.ggml.tokens",
        )?;
        if tokens.is_empty() {
            return Err(invalid_config(
                "'tokenizer.ggml.tokens' is empty: a vocabulary with no tokens \
                cannot encode or decode anything"
                    .to_string(),
            ));
        }
        let vocab_size = u32::try_from(tokens.len()).map_err(|_| {
            invalid_config(format!(
                "'tokenizer.ggml.tokens' has {} entries, which does not fit in a u32 \
                vocabulary size",
                tokens.len()
            ))
        })?;
        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            if token.is_empty() {
                return Err(invalid_config(format!(
                    "'tokenizer.ggml.tokens' element {id} is an empty string: \
                    empty tokens cannot be produced by encoding"
                )));
            }
            if let Some(&first) = token_to_id.get(token) {
                return Err(invalid_config(format!(
                    "'tokenizer.ggml.tokens' contains the duplicate token {token:?} \
                    at ids {first} and {id}: token strings must be unique so a \
                    piece maps to exactly one id"
                )));
            }
            token_to_id.insert(token.clone(), id as u32);
        }

        // Scores: same length as the tokens, no NaN. Absent
        // means all 0.0, as in llama.cpp (`scores ? scores[i]
        // : 0.0f`).
        let scores = match file.metadata("tokenizer.ggml.scores") {
            None => vec![0.0_f32; tokens.len()],
            Some(value) => {
                let scores = f32_array(value, "tokenizer.ggml.scores")?;
                if scores.len() != tokens.len() {
                    return Err(invalid_config(format!(
                        "'tokenizer.ggml.scores' has {} entries but \
                        'tokenizer.ggml.tokens' has {}: the two arrays must have \
                        the same length",
                        scores.len(),
                        tokens.len()
                    )));
                }
                if let Some((id, _)) = scores.iter().enumerate().find(|(_, s)| s.is_nan()) {
                    return Err(invalid_config(format!(
                        "'tokenizer.ggml.scores' element {id} is NaN: scores order \
                        the merges, and NaN has no order"
                    )));
                }
                scores
            }
        };

        // Token kinds: same length as the tokens when present;
        // inferred from the text when absent.
        let kinds: Vec<TokenKind> = match file.metadata("tokenizer.ggml.token_type") {
            None => tokens
                .iter()
                .map(|t| {
                    if parse_byte_token(t).is_some() {
                        TokenKind::Byte
                    } else {
                        TokenKind::Normal
                    }
                })
                .collect(),
            Some(value) => {
                let types = i32_array(value, "tokenizer.ggml.token_type")?;
                if types.len() != tokens.len() {
                    return Err(invalid_config(format!(
                        "'tokenizer.ggml.token_type' has {} entries but \
                        'tokenizer.ggml.tokens' has {}: the two arrays must have \
                        the same length",
                        types.len(),
                        tokens.len()
                    )));
                }
                types.iter().map(|&t| TokenKind::from_i32(t)).collect()
            }
        };

        // Byte tokens: `<0xXX>` spellings must parse, and no
        // byte value may have two tokens.
        let mut byte_to_id: [Option<u32>; 256] = [None; 256];
        for (id, (token, kind)) in tokens.iter().zip(kinds.iter()).enumerate() {
            if *kind == TokenKind::Byte {
                let byte = parse_byte_token(token).ok_or_else(|| {
                    invalid_config(format!(
                        "token {id} {token:?} is marked as a byte token \
                        (tokenizer.ggml.token_type) but is not a '<0xHH>' \
                        byte-token spelling"
                    ))
                })?;
                if byte_to_id[byte as usize].replace(id as u32).is_some() {
                    return Err(invalid_config(format!(
                        "two byte tokens name byte 0x{byte:02X} (one of them is \
                        token {id} {token:?}): each byte value must have exactly \
                        one byte token"
                    )));
                }
            }
        }

        // Merges: type-checked only. The SPM algorithm merges
        // by score, never by this list (see the module
        // documentation), so entries referencing unknown
        // pieces are tolerated.
        if let Some(value) = file.metadata("tokenizer.ggml.merges") {
            let _merges = string_array(value, "tokenizer.ggml.merges")?;
        }

        // Special-token ids and add_* flags.
        let bos_token_id = match file.metadata("tokenizer.ggml.bos_token_id") {
            None => None,
            Some(value) => Some(as_u32(value, "tokenizer.ggml.bos_token_id")?),
        };
        let eos_token_id = match file.metadata("tokenizer.ggml.eos_token_id") {
            None => None,
            Some(value) => Some(as_u32(value, "tokenizer.ggml.eos_token_id")?),
        };
        let add_bos_token = match file.metadata("tokenizer.ggml.add_bos_token") {
            None => true,
            Some(value) => as_bool(value, "tokenizer.ggml.add_bos_token")?,
        };
        let add_eos_token = match file.metadata("tokenizer.ggml.add_eos_token") {
            None => false,
            Some(value) => as_bool(value, "tokenizer.ggml.add_eos_token")?,
        };
        let add_space_prefix = match file.metadata("tokenizer.ggml.add_space_prefix") {
            None => false,
            Some(value) => as_bool(value, "tokenizer.ggml.add_space_prefix")?,
        };
        for (label, id) in [
            ("tokenizer.ggml.bos_token_id", bos_token_id),
            ("tokenizer.ggml.eos_token_id", eos_token_id),
        ] {
            if let Some(id) = id {
                if id >= vocab_size {
                    return Err(invalid_config(format!(
                        "'{label}' is {id}, but it must be less than the vocabulary \
                        size {vocab_size}"
                    )));
                }
            }
        }
        if add_bos_token && bos_token_id.is_none() {
            return Err(invalid_config(
                "'tokenizer.ggml.add_bos_token' is true but \
                'tokenizer.ggml.bos_token_id' is missing: a BOS token id is \
                needed to prepend BOS"
                    .to_string(),
            ));
        }
        if add_eos_token && eos_token_id.is_none() {
            return Err(invalid_config(
                "'tokenizer.ggml.add_eos_token' is true but \
                'tokenizer.ggml.eos_token_id' is missing: an EOS token id is \
                needed to append EOS"
                    .to_string(),
            ));
        }

        let info = TokenizerInfo::new("llama", vocab_size, bos_token_id, eos_token_id)?;
        Ok(Self {
            info,
            tokens,
            scores,
            kinds,
            token_to_id,
            byte_to_id,
            add_bos_token,
            add_eos_token,
            add_space_prefix,
        })
    }

    /// Whether [`Tokenizer::encode`] prepends BOS.
    /// From `tokenizer.ggml.add_bos_token`, default `true`.
    #[must_use]
    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Whether [`Tokenizer::encode`] appends EOS.
    /// From `tokenizer.ggml.add_eos_token`, default `false`.
    #[must_use]
    pub fn add_eos_token(&self) -> bool {
        self.add_eos_token
    }

    /// Whether [`Tokenizer::encode`] prepends a space to the
    /// input before tokenizing. From
    /// `tokenizer.ggml.add_space_prefix`, default `false`.
    #[must_use]
    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    /// The token string for one id, or `None` when the id is
    /// outside the vocabulary.
    #[must_use]
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Queue a merge candidate for an adjacent symbol pair,
    /// when their concatenation is a vocabulary token.
    /// Mirrors llama.cpp's `try_add_bigram`.
    fn try_add_bigram(
        symbols: &[Symbol],
        text: &str,
        token_to_id: &HashMap<String, u32>,
        scores: &[f32],
        queue: &mut BinaryHeap<Bigram>,
        left: i32,
        right: i32,
    ) {
        if left < 0 || right < 0 {
            return;
        }
        let (left, right) = (left as usize, right as usize);
        if symbols[left].len == 0 || symbols[right].len == 0 {
            return;
        }
        if symbols[left].next != right as i32 {
            return;
        }
        let start = symbols[left].start;
        let size = symbols[left].len + symbols[right].len;
        let merged = &text[start..start + size];
        let Some(&id) = token_to_id.get(merged) else {
            return;
        };
        queue.push(Bigram {
            score: scores[id as usize],
            left,
            right,
            size,
        });
    }

    /// Encode the escaped text (spaces already replaced with
    /// `'▁'`) into token ids, without BOS/EOS.
    fn encode_escaped(&self, escaped: &str) -> Result<Vec<u32>, InferenceError> {
        // Split into UTF-8 characters, one symbol each.
        let mut symbols: Vec<Symbol> = Vec::new();
        for (index, (start, ch)) in escaped.char_indices().enumerate() {
            symbols.push(Symbol {
                prev: index as i32 - 1,
                next: if start + ch.len_utf8() == escaped.len() {
                    -1
                } else {
                    index as i32 + 1
                },
                start,
                len: ch.len_utf8(),
            });
        }

        // Seed the work queue with every adjacent pair, then
        // keep merging the highest-scoring pair.
        let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
        for i in 1..symbols.len() {
            Self::try_add_bigram(
                &symbols,
                escaped,
                &self.token_to_id,
                &self.scores,
                &mut queue,
                i as i32 - 1,
                i as i32,
            );
        }
        while let Some(bigram) = queue.pop() {
            let (left, right) = (bigram.left, bigram.right);
            // Skip stale queue entries: one side merged away,
            // the pair is no longer adjacent, or the symbols
            // no longer have the recorded combined length.
            if symbols[left].len == 0 || symbols[right].len == 0 {
                continue;
            }
            if symbols[left].len + symbols[right].len != bigram.size {
                continue;
            }
            if symbols[left].next != right as i32 {
                continue;
            }
            // Merge the right symbol into the left one and
            // remove the right symbol from the chain.
            symbols[left].len += symbols[right].len;
            symbols[right].len = 0;
            let right_next = symbols[right].next;
            symbols[left].next = right_next;
            if right_next >= 0 {
                symbols[right_next as usize].prev = left as i32;
            }
            Self::try_add_bigram(
                &symbols,
                escaped,
                &self.token_to_id,
                &self.scores,
                &mut queue,
                symbols[left].prev,
                left as i32,
            );
            Self::try_add_bigram(
                &symbols,
                escaped,
                &self.token_to_id,
                &self.scores,
                &mut queue,
                left as i32,
                symbols[left].next,
            );
        }

        // Emit one token id per remaining symbol, falling back
        // to `<0xXX>` byte tokens for symbols that are not
        // vocabulary tokens. (An empty input has no symbols.)
        let mut out = Vec::new();
        let mut index = if symbols.is_empty() { -1 } else { 0 };
        while index >= 0 {
            let symbol = symbols[index as usize];
            if symbol.len > 0 {
                let text = &escaped[symbol.start..symbol.start + symbol.len];
                match self.token_to_id.get(text) {
                    Some(&id) => out.push(id),
                    None => {
                        for &byte in text.as_bytes() {
                            match self.byte_to_id[byte as usize] {
                                Some(id) => out.push(id),
                                None => {
                                    return Err(InferenceError::InvalidInput {
                                        reason: format!(
                                            "the vocabulary has no byte token for byte \
                                            0x{byte:02X}, so the character {text:?} \
                                            cannot be encoded: add a '<0x{byte:02X}>' \
                                            token to the vocabulary"
                                        ),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            index = symbol.next;
        }
        Ok(out)
    }
}

impl Tokenizer for LlamaTokenizer {
    fn info(&self) -> &TokenizerInfo {
        &self.info
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, InferenceError> {
        // llama.cpp SPM `tokenize`: the space prefix is added
        // before whitespace escaping, and every space becomes
        // '▁'.
        let mut escaped = String::with_capacity(text.len() + 1);
        if self.add_space_prefix {
            escaped.push(' ');
        }
        escaped.push_str(text);
        let escaped: String = escaped
            .chars()
            .map(|c| if c == ' ' { SPACE_MARKER } else { c })
            .collect();

        let mut out = Vec::new();
        if self.add_bos_token {
            // `from_gguf` guarantees a BOS id exists when this
            // flag is set.
            out.push(
                self.info
                    .bos_token_id
                    .expect("BOS id is present when add_bos_token is set"),
            );
        }
        out.extend(self.encode_escaped(&escaped)?);
        if self.add_eos_token {
            out.push(
                self.info
                    .eos_token_id
                    .expect("EOS id is present when add_eos_token is set"),
            );
        }
        Ok(out)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, InferenceError> {
        let mut bytes = Vec::new();
        for &id in tokens {
            self.validate_token(id)?;
            let text = &self.tokens[id as usize];
            match self.kinds[id as usize] {
                TokenKind::Byte => {
                    let byte =
                        parse_byte_token(text).ok_or_else(|| InferenceError::InvalidInput {
                            reason: format!(
                                "token {id} {text:?} is marked as a byte token but is \
                                not a '<0xHH>' byte-token spelling, so it cannot be decoded"
                            ),
                        })?;
                    bytes.push(byte);
                }
                TokenKind::Normal => {
                    // Normal tokens unescape '▁' back to ' '.
                    bytes.extend_from_slice(text.replace(SPACE_MARKER, " ").as_bytes());
                }
                // Special, unknown, user-defined, unused and
                // undefined tokens are copied verbatim, as in
                // llama.cpp's `token_to_piece`.
                _ => bytes.extend_from_slice(text.as_bytes()),
            }
        }
        String::from_utf8(bytes).map_err(|_| InferenceError::InvalidInput {
            reason: "decoded tokens are not valid UTF-8: the token sequence does \
                not form a valid UTF-8 string"
                .to_string(),
        })
    }
}

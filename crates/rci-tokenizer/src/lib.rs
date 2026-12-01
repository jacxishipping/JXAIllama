//! `rci-tokenizer`: Tokenizer metadata and tokenization.
//!
//! M1, slice 4. Defines the [`Tokenizer`] trait and
//! [`TokenizerInfo`], plus [`NullTokenizer`], a test-only
//! byte-identity implementation. No real tokenizer format is
//! chosen yet (M2/M7).

pub mod tokenizer;

pub use tokenizer::{NullTokenizer, Tokenizer, TokenizerInfo};

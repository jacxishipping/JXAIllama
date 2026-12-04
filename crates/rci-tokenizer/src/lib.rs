//! `rci-tokenizer`: Tokenizer metadata and tokenization.
//!
//! M1, slice 4. Defines the [`Tokenizer`] trait and
//! [`TokenizerInfo`], plus [`NullTokenizer`], a test-only
//! byte-identity implementation. M2, slice 4 adds
//! [`LlamaTokenizer`], a real Llama (SentencePiece BPE)
//! tokenizer built from a GGUF file's own tokenizer
//! metadata.

pub mod chat;
pub mod llama;
pub mod tokenizer;

pub use chat::{ChatMessage, ChatRole, ChatTemplate};
pub use llama::LlamaTokenizer;
pub use tokenizer::{NullTokenizer, Tokenizer, TokenizerInfo};

//! `rci-model`: Model metadata and architecture registry.
//!
//! M1, slice 4. [`ModelInfo`] summarises a GGUF file's
//! metadata and tensor inventory; [`ArchitectureRegistry`]
//! classifies it as a supported or explicitly unsupported
//! architecture. No real model loading yet — that is M2.

pub mod metadata;
pub mod registry;

pub use metadata::{
    MAX_ATTENTION_HEAD_COUNT, MAX_BLOCK_COUNT, MAX_CONTEXT_LENGTH, MAX_EMBEDDING_LENGTH,
    MAX_FEED_FORWARD_LENGTH, MAX_VOCAB_SIZE, ModelInfo, ModelMetadata,
};
pub use registry::{ArchitectureEntry, ArchitectureRegistry, TensorRequirement};

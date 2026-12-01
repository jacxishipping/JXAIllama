//! `rci-model`: Model metadata, architecture registry, and
//! Llama inference.
//!
//! M1, slice 4: [`ModelInfo`] summarises a GGUF file's metadata
//! and tensor inventory; [`ArchitectureRegistry`] classifies it
//! as a supported or explicitly unsupported architecture.
//!
//! M2, slice 5: [`LlamaModel`] loads a Llama GGUF model
//! (memory-mapped weights, full inventory validation) and
//! [`LlamaSession`] runs prefill and greedy generation on it.

pub mod llama;
pub mod metadata;
pub mod registry;

pub use llama::{
    DEFAULT_RMS_NORM_EPS, DEFAULT_ROPE_FREQ_BASE, GenerationConfig, GenerationResult, LlamaConfig,
    LlamaDims, LlamaModel, LlamaSession, PrefillResult, validate_llama_model,
};
pub use metadata::{
    MAX_ATTENTION_HEAD_COUNT, MAX_ATTENTION_HEAD_COUNT_KV, MAX_BLOCK_COUNT, MAX_CONTEXT_LENGTH,
    MAX_EMBEDDING_LENGTH, MAX_FEED_FORWARD_LENGTH, MAX_VOCAB_SIZE, ModelInfo, ModelMetadata,
};
pub use registry::{ArchitectureEntry, ArchitectureRegistry, TensorRequirement};

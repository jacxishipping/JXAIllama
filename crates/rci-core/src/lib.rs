//! `rci-core`: Public API, configuration, errors.
//!
//! M1, slice 1. Structured errors and engine configuration
//! (Implementation Spec §3, §11). The execution graph, operator
//! registry and sessions live in `rci-runtime`; the model
//! registry in `rci-model`; the tokenizer in `rci-tokenizer`.

pub mod config;
pub mod engine;
pub mod error;

pub use config::{EngineConfig, MAX_THREADS};
pub use engine::Engine;
pub use error::{EngineError, InferenceError};

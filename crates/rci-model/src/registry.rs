//! Architecture registry: which model architectures this
//! build supports, and what a model of each architecture must
//! provide.
//!
//! M1, slice 4. The registry classifies a [`ModelInfo`] (see
//! [`crate::metadata`]) as supported or explicitly unsupported.
//! Only `llama` is built in; anything else is rejected with
//! [`EngineError::UnsupportedArchitecture`] naming the
//! architecture and the supported list, so the failure tells
//! the caller exactly what to do (use a `llama` model, or wait
//! for a later milestone to add the architecture).
//!
//! Validation is deliberately minimal and documented per entry:
//! for `llama`, the required metadata keys are
//! `general.architecture`, `llama.embedding_length` and
//! `llama.block_count`, and the required tensors are the
//! embedding tensor plus one block's attention-norm tensor.
//! Extra metadata keys and tensors are ignored — a real model
//! has many more of both.

use rci_core::EngineError;

use crate::metadata::ModelInfo;

/// One requirement on a tensor name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRequirement {
    /// A tensor with exactly this name must be present.
    Exact(&'static str),
    /// Some tensor name starting with this prefix must be present.
    Prefix(&'static str),
    /// A tensor named `blk.<N>.<suffix>` must be present for
    /// some block index `N` (e.g. `blk.0.attn_norm.weight` or
    /// `blk.12.attn_norm.weight`).
    BlockSuffix(&'static str),
}

impl TensorRequirement {
    /// Whether `name` satisfies this requirement.
    #[must_use]
    pub fn matches(&self, name: &str) -> bool {
        match self {
            Self::Exact(want) => name == *want,
            Self::Prefix(prefix) => name.starts_with(prefix),
            Self::BlockSuffix(suffix) => {
                let Some(rest) = name.strip_prefix("blk.") else {
                    return false;
                };
                let digits =
                    rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
                if digits == 0 {
                    return false;
                }
                rest[digits..].strip_prefix('.') == Some(suffix)
            }
        }
    }

    /// A human-readable description, used in error messages.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Exact(name) => format!("tensor '{name}'"),
            Self::Prefix(prefix) => format!("a tensor starting with '{prefix}'"),
            Self::BlockSuffix(suffix) => {
                format!("a tensor named 'blk.<N>.{suffix}' for some block index N")
            }
        }
    }
}

/// What a model of one architecture must provide.
///
/// `required_metadata_keys` names the [`ModelInfo`] fields that
/// must be present (see [`ArchitectureEntry::validate`] for the
/// key-to-field mapping; only keys `ModelInfo` tracks can be
/// required). `required_tensor_patterns` names the tensor
/// inventory the model must contain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchitectureEntry {
    /// Architecture name, as in `general.architecture` (e.g. `"llama"`).
    pub name: &'static str,
    /// Metadata keys that must be present on the [`ModelInfo`].
    pub required_metadata_keys: &'static [&'static str],
    /// Tensor-name requirements that must each be satisfied by
    /// at least one tensor in the model.
    pub required_tensor_patterns: &'static [TensorRequirement],
}

impl ArchitectureEntry {
    /// The built-in `llama` entry.
    ///
    /// Required metadata keys (minimal, documented):
    /// `general.architecture`, `llama.embedding_length`,
    /// `llama.block_count`. Required tensors: the embedding
    /// tensor `token_embd.weight` and one block's attention-norm
    /// tensor (`blk.<N>.attn_norm.weight`).
    #[must_use]
    pub const fn llama() -> Self {
        Self {
            name: "llama",
            required_metadata_keys: &[
                "general.architecture",
                "llama.embedding_length",
                "llama.block_count",
            ],
            required_tensor_patterns: &[
                TensorRequirement::Exact("token_embd.weight"),
                TensorRequirement::BlockSuffix("attn_norm.weight"),
            ],
        }
    }

    /// Validate a [`ModelInfo`] against this entry.
    ///
    /// Checks required metadata keys first, then required
    /// tensors, failing on the first missing item.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidConfig`] naming the missing key or
    /// tensor requirement.
    pub fn validate(&self, info: &ModelInfo) -> Result<(), EngineError> {
        for key in self.required_metadata_keys {
            if !metadata_key_present(info, key) {
                return Err(EngineError::InvalidConfig {
                    reason: format!(
                        "architecture '{}' requires metadata key '{key}', but it is missing \
                        from this model: add '{key}' to the model file's metadata, or use a \
                        complete model file",
                        self.name
                    ),
                });
            }
        }
        for requirement in self.required_tensor_patterns {
            if !info
                .tensor_names()
                .iter()
                .any(|name| requirement.matches(name))
            {
                return Err(EngineError::InvalidConfig {
                    reason: format!(
                        "architecture '{}' requires {}, but no tensor in this model matches: \
                        add the missing tensor to the model file, or use a complete model file",
                        self.name,
                        requirement.describe()
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Whether the metadata key is present on `info`, by the
/// key-to-field mapping. Keys `ModelInfo` does not track are
/// never present.
///
/// Note: this registry entry stays minimal by design (M1):
/// it checks only that a `llama` file is classifiable. The
/// full TinyLlama tensor inventory and dimension validation
/// for loading a model lives in [`crate::llama::validate_llama_model`],
/// which runs on top of this registry check.
fn metadata_key_present(info: &ModelInfo, key: &str) -> bool {
    match key {
        "general.architecture" => !info.architecture.is_empty(),
        "llama.context_length" => info.context_length.is_some(),
        "llama.embedding_length" => info.embedding_length.is_some(),
        "llama.block_count" => info.block_count.is_some(),
        "llama.feed_forward_length" => info.feed_forward_length.is_some(),
        "llama.attention.head_count" => info.attention_head_count.is_some(),
        "llama.attention.head_count_kv" => info.attention_head_count_kv.is_some(),
        "llama.vocab_size" => info.vocab_size.is_some(),
        "llama.rope.freq_base" => info.rope_freq_base.is_some(),
        "llama.attention.layer_norm_rms_epsilon" => info.layer_norm_rms_epsilon.is_some(),
        "tokenizer.ggml.bos_token_id" => info.bos_token_id.is_some(),
        "tokenizer.ggml.eos_token_id" => info.eos_token_id.is_some(),
        _ => false,
    }
}

/// Registry of the architectures this build supports.
///
/// Look up an entry by architecture name, register custom
/// entries (replacing any entry with the same name), and
/// validate a [`ModelInfo`] against its architecture's entry.
#[derive(Clone, Debug, Default)]
pub struct ArchitectureRegistry {
    entries: Vec<ArchitectureEntry>,
}

impl ArchitectureRegistry {
    /// An empty registry (no architecture supported).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry with the built-in entries (currently `llama` only).
    #[must_use]
    pub fn builtin() -> Self {
        let mut registry = Self::new();
        registry.register(ArchitectureEntry::llama());
        registry
    }

    /// Register an entry, replacing any existing entry with the
    /// same name.
    pub fn register(&mut self, entry: ArchitectureEntry) {
        if let Some(existing) = self.entries.iter_mut().find(|e| e.name == entry.name) {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }
    }

    /// Look up the entry for an architecture name.
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<&ArchitectureEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Names of all registered architectures, in registration order.
    #[must_use]
    pub fn supported_architectures(&self) -> Vec<&'static str> {
        self.entries.iter().map(|e| e.name).collect()
    }

    /// Validate a [`ModelInfo`] against its architecture's entry.
    ///
    /// # Errors
    ///
    /// [`EngineError::UnsupportedArchitecture`] when the model's
    /// architecture has no registry entry, naming the
    /// architecture and the supported list;
    /// [`EngineError::InvalidConfig`] from the entry when a
    /// required metadata key or tensor is missing.
    pub fn validate(&self, info: &ModelInfo) -> Result<(), EngineError> {
        let Some(entry) = self.lookup(&info.architecture) else {
            let supported = self.supported_architectures();
            let list = if supported.is_empty() {
                "(none)".to_string()
            } else {
                supported.join(", ")
            };
            return Err(EngineError::UnsupportedArchitecture {
                architecture: info.architecture.clone(),
                detail: format!(
                    "supported architectures in this build: {list}. \
                    Use a model with one of these architectures, or wait for a later \
                    milestone to add support for this architecture"
                ),
            });
        };
        entry.validate(info)
    }
}

//! Chat-template rendering for the TinyLlama chat format.
//!
//! The reference model
//! (`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, GGUF v3)
//! carries a `tokenizer.chat_template` (Jinja) that wraps
//! each turn as `<|role|>\n{content}{eos_token}` and, when a
//! reply is requested, appends a bare `<|assistant|>`
//! generation prompt. [`ChatTemplate::from_gguf`] reads that
//! template from the file and validates that it has exactly
//! this shape; [`ChatTemplate::apply`] renders a list of
//! messages with it.
//!
//! # What is supported — and what is not
//!
//! Only the TinyLlama shape is supported: a `{% for message
//! in messages %}` loop with `user` / `system` /
//! `assistant` branches, each emitting `'<|role|>\n' +
//! `message['content']` + `eos_token`, plus an
//! `add_generation_prompt` branch emitting `'<|assistant|>'`.
//! There is deliberately **no general Jinja engine** here:
//! a template that does not contain every marker of that
//! shape is rejected with [`EngineError::InvalidConfig`],
//! naming the missing markers, rather than being rendered
//! approximately. A Llama-3 / ChatML template, for example,
//! fails validation instead of silently producing the wrong
//! framing.
//!
//! # The one deliberate simplification
//!
//! A faithful Jinja render of the template would also emit
//! the template source's inter-tag whitespace — blank lines
//! before the first tag and after each `{% endif %}`. That
//! whitespace is **not** reproduced. Instead, each message
//! renders as `<|role|>\n{content}{eos}\n` — one newline
//! separating a message's EOS from the next tag — and the
//! generation prompt is a bare `<|assistant|>`. That is the
//! framing recorded in `docs/M2_REPORT.md`:
//! `<|user|>\n…</s>\n<|assistant|>`. The EOS text itself
//! (`</s>` for TinyLlama) comes from the file's own
//! vocabulary, via `tokenizer.ggml.eos_token_id` and
//! `tokenizer.ggml.tokens`; it is text, not a token id, so
//! the rendered prompt is tokenized by the normal
//! [`LlamaTokenizer`](crate::LlamaTokenizer) path like any
//! other text.

use rci_core::EngineError;
use rci_gguf::{GgufFile, MetadataValue};

/// One turn in a chat conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    /// Who is speaking.
    pub role: ChatRole,
    /// The turn's text.
    pub content: String,
}

impl ChatMessage {
    /// A message with an explicit role.
    #[must_use]
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// A message from the user.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    /// A message from the system prompt.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    /// A message from the assistant.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }
}

/// The speaker of one [`ChatMessage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    /// The system prompt.
    System,
    /// The human user.
    User,
    /// The assistant.
    Assistant,
}

impl ChatRole {
    /// The role name as it appears in the rendered tag
    /// (`<|system|>`, `<|user|>`, `<|assistant|>`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// A validated chat template, read from a GGUF file.
///
/// Built with [`ChatTemplate::from_gguf`]; rendering is
/// [`ChatTemplate::apply`]. See the module documentation
/// for the supported shape and the one deliberate
/// simplification.
#[derive(Clone, Debug)]
pub struct ChatTemplate {
    /// The raw template string, exactly as the file carries
    /// it, kept so the supported shape is inspectable.
    template: String,
    /// The EOS text appended after each message's content
    /// (`"</s>"` for TinyLlama), from the file's own
    /// vocabulary.
    eos_text: String,
}

/// Markers every supported template must contain. The
/// `\n` inside the role tags is checked separately by
/// [`role_tag_present`]: the reference file stores a real
/// newline there, while the template text quoted in the
/// task stores the two-character Jinja escape
/// (backslash + `n`); both forms are accepted.
const REQUIRED_MARKERS: &[&str] = &[
    "{% for message in messages %}",
    "message['role'] == 'user'",
    "message['role'] == 'system'",
    "message['role'] == 'assistant'",
    "add_generation_prompt",
    "'<|assistant|>'",
];

/// Whether the template contains a message branch for
/// `role`, in either stored form of the `'<|role|>\n'`
/// prefix: the Jinja escape (backslash + `n`) or a real
/// newline. The reference TinyLlama file stores a real
/// newline; the template text quoted in the task (and the
/// fixture in `tests/chat.rs`) stores the escape.
fn role_tag_present(template: &str, role: &str) -> bool {
    template.contains(&format!("'<|{role}|>\\n'")) || template.contains(&format!("'<|{role}|>\n'"))
}

/// How many times the `eos_token` terminator must appear:
/// once per role branch (user, system, assistant).
const REQUIRED_EOS_TOKEN_USES: usize = 3;

fn invalid_config(reason: String) -> EngineError {
    EngineError::InvalidConfig { reason }
}

impl ChatTemplate {
    /// Read and validate the chat template from a GGUF
    /// file.
    ///
    /// Reads `tokenizer.chat_template` (a string),
    /// `tokenizer.ggml.eos_token_id` (a u32) and
    /// `tokenizer.ggml.tokens` (an array of strings) to
    /// resolve the EOS text.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidConfig`] when the template key
    /// is missing or is not a string, the EOS id or tokens
    /// are missing or malformed, the EOS id is out of range
    /// or names an empty token, or the template does not
    /// have the supported TinyLlama shape (the error names
    /// the missing markers). No other template shape is
    /// accepted: this is not a Jinja engine.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, EngineError> {
        let template = match file.metadata("tokenizer.chat_template") {
            None => {
                return Err(invalid_config(
                    "missing metadata key 'tokenizer.chat_template': the model file \
                    carries no chat template, so chat framing cannot be applied; \
                    use raw completion instead, or use a model file that carries \
                    a chat template"
                        .to_string(),
                ));
            }
            Some(MetadataValue::String(s)) => s.clone(),
            Some(_) => {
                return Err(invalid_config(
                    "'tokenizer.chat_template' must be a string: the chat template \
                    is Jinja source text"
                        .to_string(),
                ));
            }
        };
        if template.trim().is_empty() {
            return Err(invalid_config(
                "'tokenizer.chat_template' is empty: an empty template cannot \
                frame a conversation"
                    .to_string(),
            ));
        }

        // The EOS text, from the file's own vocabulary.
        let eos_id = match file.metadata("tokenizer.ggml.eos_token_id") {
            None => {
                return Err(invalid_config(
                    "missing metadata key 'tokenizer.ggml.eos_token_id': the EOS \
                    token id is needed to render the message terminator"
                        .to_string(),
                ));
            }
            Some(MetadataValue::U32(id)) => *id,
            Some(_) => {
                return Err(invalid_config(
                    "'tokenizer.ggml.eos_token_id' must be a u32".to_string(),
                ));
            }
        };
        let tokens = match file.metadata("tokenizer.ggml.tokens") {
            None => {
                return Err(invalid_config(
                    "missing metadata key 'tokenizer.ggml.tokens': the vocabulary \
                    is needed to resolve the EOS token text"
                        .to_string(),
                ));
            }
            Some(MetadataValue::Array(items)) => items,
            Some(_) => {
                return Err(invalid_config(
                    "'tokenizer.ggml.tokens' must be an array of strings".to_string(),
                ));
            }
        };
        let eos_text = match tokens.get(eos_id as usize) {
            Some(MetadataValue::String(s)) if !s.is_empty() => s.clone(),
            Some(MetadataValue::String(_)) => {
                return Err(invalid_config(format!(
                    "'tokenizer.ggml.eos_token_id' is {eos_id}, but that token's \
                    text is empty: the EOS terminator must be non-empty text"
                )));
            }
            Some(_) => {
                return Err(invalid_config(format!(
                    "'tokenizer.ggml.tokens' element {eos_id} (the EOS token) is \
                    not a string"
                )));
            }
            None => {
                return Err(invalid_config(format!(
                    "'tokenizer.ggml.eos_token_id' is {eos_id}, but \
                    'tokenizer.ggml.tokens' has only {} entries: the EOS id is \
                    out of range",
                    tokens.len()
                )));
            }
        };

        // Validate the supported TinyLlama shape: every
        // required marker must be present, each role branch
        // must be present in either stored form, and
        // `eos_token` must be used once per role branch.
        let mut missing: Vec<String> = REQUIRED_MARKERS
            .iter()
            .copied()
            .filter(|marker| !template.contains(marker))
            .map(str::to_string)
            .collect();
        for role in ["user", "system", "assistant"] {
            if !role_tag_present(&template, role) {
                missing.push(format!("'<|{role}|>\\n' (or with a real newline)"));
            }
        }
        let eos_uses = template.matches("eos_token").count();
        if eos_uses < REQUIRED_EOS_TOKEN_USES {
            missing.push("eos_token (once per role branch)".to_string());
        }
        if !missing.is_empty() {
            return Err(invalid_config(format!(
                "'tokenizer.chat_template' is not the supported TinyLlama shape: \
                missing {} — only the TinyLlama chat template (user/system/assistant \
                roles with '<|role|>\\n' prefixes, an 'eos_token' terminator per \
                message, and an 'add_generation_prompt' branch) is supported; \
                this crate has no general Jinja engine",
                missing.join(", ")
            )));
        }

        Ok(Self { template, eos_text })
    }

    /// The raw template string, exactly as the file carries
    /// it.
    #[must_use]
    pub fn template(&self) -> &str {
        &self.template
    }

    /// The EOS text appended after each message's content.
    #[must_use]
    pub fn eos_text(&self) -> &str {
        &self.eos_text
    }

    /// Render messages with the template.
    ///
    /// Each message renders as `<|role|>\n{content}{eos}\n`
    /// — one newline separating a message's EOS from the
    /// next tag, per the framing in `docs/M2_REPORT.md` —
    /// and, when `add_generation_prompt` is true, a bare
    /// `<|assistant|>` is appended so the model continues
    /// with the assistant's reply. With no messages and no
    /// generation prompt the result is the empty string.
    ///
    /// # Errors
    ///
    /// This never fails for a template built by
    /// [`ChatTemplate::from_gguf`]; the `Result` keeps the
    /// signature stable for future validation (for example
    /// a role the template does not cover).
    pub fn apply(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, EngineError> {
        let mut out = String::new();
        for message in messages {
            out.push_str(&format!(
                "<|{}|>\n{}{}\n",
                message.role.as_str(),
                message.content,
                self.eos_text
            ));
        }
        if add_generation_prompt {
            out.push_str("<|assistant|>");
        }
        Ok(out)
    }
}

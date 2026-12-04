//! Tests for [`ChatTemplate`](rci_tokenizer::ChatTemplate):
//! the TinyLlama chat template read from a GGUF file.
//!
//! The fixture is a minimal GGUF file (a 3-token vocabulary,
//! BOS 1, EOS 2) carrying the exact TinyLlama template; the
//! expected renderings are written out in full. A real-file
//! test runs against `models/` when the model file is
//! present and skips otherwise (the M2 pattern — the file
//! is never committed).

use rci_gguf::{GgufFile, MetadataKv, MetadataValue};
use rci_tokenizer::{ChatMessage, ChatTemplate};

/// The exact TinyLlama `tokenizer.chat_template`, as the
/// reference model file carries it. The `\n` inside the
/// role tags is backslash + `n` (the Jinja string literal),
/// so this is a raw string: nothing is unescaped.
const TINYLLAMA_TEMPLATE: &str = r#"{% for message in messages %}
{% if message['role'] == 'user' %}
{{ '<|user|>\n' + message['content'] + eos_token }}
{% elif message['role'] == 'system' %}
{{ '<|system|>\n' + message['content'] + eos_token }}
{% elif message['role'] == 'assistant' %}
{{ '<|assistant|>\n'  + message['content'] + eos_token }}
{% endif %}
{% if loop.last and add_generation_prompt %}
{{ '<|assistant|>' }}
{% endif %}
{% endfor %}"#;

/// A ChatML-style template: a different, unsupported shape
/// (different role tags, no `eos_token` terminator per
/// message, no `<|assistant|>` generation prompt).
const CHATML_TEMPLATE: &str = r#"{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"#;

/// The TinyLlama template with the generation-prompt branch
/// removed: the role branches are intact, but
/// `add_generation_prompt` is gone.
const NO_GENERATION_PROMPT_TEMPLATE: &str = r#"{% for message in messages %}
{% if message['role'] == 'user' %}
{{ '<|user|>\n' + message['content'] + eos_token }}
{% elif message['role'] == 'system' %}
{{ '<|system|>\n' + message['content'] + eos_token }}
{% elif message['role'] == 'assistant' %}
{{ '<|assistant|>\n'  + message['content'] + eos_token }}
{% endif %}
{% endfor %}"#;

fn kv_str(key: &str, value: &str) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::String(value.to_string()),
    }
}

fn kv_u32(key: &str, value: u32) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::U32(value),
    }
}

fn kv_string_array(key: &str, items: &[&str]) -> MetadataKv {
    MetadataKv {
        key: key.to_string(),
        value: MetadataValue::Array(
            items
                .iter()
                .map(|s| MetadataValue::String((*s).to_string()))
                .collect(),
        ),
    }
}

/// Minimal GGUF file: model `"llama"`, a 3-token vocabulary
/// (`<unk>`, `<s>`, `</s>`), BOS 1, EOS 2, and the given
/// chat template (or none when `template` is `None`).
fn file_with_template(template: Option<&str>) -> GgufFile {
    let mut metadata = vec![
        kv_str("tokenizer.ggml.model", "llama"),
        kv_string_array("tokenizer.ggml.tokens", &["<unk>", "<s>", "</s>"]),
        kv_u32("tokenizer.ggml.bos_token_id", 1),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
    ];
    if let Some(template) = template {
        metadata.push(kv_str("tokenizer.chat_template", template));
    }
    GgufFile {
        version: 3,
        metadata,
        tensors: vec![],
        alignment: 32,
        data_start: 0,
        file_length: 0,
    }
}

fn template() -> ChatTemplate {
    ChatTemplate::from_gguf(&file_with_template(Some(TINYLLAMA_TEMPLATE)))
        .expect("fixture template builds")
}

#[test]
fn single_user_turn_with_generation_prompt() {
    let rendered = template()
        .apply(&[ChatMessage::user("What is the capital of France?")], true)
        .unwrap();
    assert_eq!(
        rendered,
        "<|user|>\nWhat is the capital of France?</s>\n<|assistant|>"
    );
}

#[test]
fn single_user_turn_without_generation_prompt() {
    let rendered = template()
        .apply(
            &[ChatMessage::user("What is the capital of France?")],
            false,
        )
        .unwrap();
    assert_eq!(rendered, "<|user|>\nWhat is the capital of France?</s>\n");
}

#[test]
fn multi_turn_conversation() {
    let rendered = template()
        .apply(
            &[
                ChatMessage::system("You are helpful."),
                ChatMessage::user("Hello."),
                ChatMessage::assistant("Hi there."),
                ChatMessage::user("What is the capital of France?"),
            ],
            true,
        )
        .unwrap();
    assert_eq!(
        rendered,
        "<|system|>\nYou are helpful.</s>\n\
         <|user|>\nHello.</s>\n\
         <|assistant|>\nHi there.</s>\n\
         <|user|>\nWhat is the capital of France?</s>\n\
         <|assistant|>"
    );
}

#[test]
fn empty_messages() {
    let template = template();
    assert_eq!(template.apply(&[], true).unwrap(), "<|assistant|>");
    assert_eq!(template.apply(&[], false).unwrap(), "");
}

#[test]
fn template_with_real_newlines_in_role_tags() {
    // The reference file stores a real newline inside the
    // role-tag quotes, not the `\n` escape the task's copy
    // of the template shows. Both forms must validate and
    // render identically.
    let real_newlines = TINYLLAMA_TEMPLATE.replace("\\n", "\n");
    assert_ne!(real_newlines, TINYLLAMA_TEMPLATE);
    let template = ChatTemplate::from_gguf(&file_with_template(Some(&real_newlines)))
        .expect("real-newline template builds");
    let rendered = template
        .apply(&[ChatMessage::user("What is the capital of France?")], true)
        .unwrap();
    assert_eq!(
        rendered,
        "<|user|>\nWhat is the capital of France?</s>\n<|assistant|>"
    );
}

#[test]
fn eos_text_comes_from_the_file_vocabulary() {
    let template = template();
    assert_eq!(template.eos_text(), "</s>");
    assert!(template.template().contains("add_generation_prompt"));
}

#[test]
fn missing_template_errors() {
    let err = ChatTemplate::from_gguf(&file_with_template(None)).unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("tokenizer.chat_template"),
        "unexpected error: {message}"
    );
}

#[test]
fn unsupported_template_errors() {
    // ChatML shape: wrong role tags, no eos_token
    // terminator, no <|assistant|> generation prompt.
    let err = ChatTemplate::from_gguf(&file_with_template(Some(CHATML_TEMPLATE))).unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("not the supported TinyLlama shape"),
        "unexpected error: {message}"
    );

    // TinyLlama shape minus the generation-prompt branch.
    let err = ChatTemplate::from_gguf(&file_with_template(Some(NO_GENERATION_PROMPT_TEMPLATE)))
        .unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("add_generation_prompt"),
        "unexpected error: {message}"
    );

    // Template present but not a string.
    let mut file = file_with_template(None);
    file.metadata.push(kv_u32("tokenizer.chat_template", 7));
    let err = ChatTemplate::from_gguf(&file).unwrap_err();
    assert!(
        err.to_string().contains("must be a string"),
        "unexpected error: {err}"
    );
}

#[test]
fn eos_token_id_out_of_range_errors() {
    let mut file = file_with_template(Some(TINYLLAMA_TEMPLATE));
    for kv in file.metadata.iter_mut() {
        if kv.key == "tokenizer.ggml.eos_token_id" {
            kv.value = MetadataValue::U32(99);
        }
    }
    let err = ChatTemplate::from_gguf(&file).unwrap_err();
    assert!(
        err.to_string().contains("out of range"),
        "unexpected error: {err}"
    );
}

// --- Real TinyLlama file -------------------------------------------------------
//
// Skipped when the model file is absent (it is never
// committed). The expected rendering is the M2 report's
// framing, with the file's own EOS text.

fn real_file_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf")
}

#[test]
fn real_file_template() {
    let path = real_file_path();
    if !path.exists() {
        return;
    }
    let file = rci_gguf::parse_file(&path).expect("real model file parses");
    let template = ChatTemplate::from_gguf(&file).expect("real template builds");
    assert_eq!(template.eos_text(), "</s>");
    // The real file stores a real newline inside the role
    // tags (see `template_with_real_newlines_in_role_tags`),
    // not the `\n` escape.
    assert!(template.template().contains("'<|user|>\n'"));
    assert!(template.template().contains("add_generation_prompt"));
    let rendered = template
        .apply(&[ChatMessage::user("What is the capital of France?")], true)
        .unwrap();
    assert_eq!(
        rendered,
        "<|user|>\nWhat is the capital of France?</s>\n<|assistant|>"
    );
}

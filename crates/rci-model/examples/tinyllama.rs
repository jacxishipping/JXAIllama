//! End-to-end TinyLlama inference: load a local GGUF model,
//! encode a prompt with the real Llama tokenizer, prefill it,
//! greedy-generate a completion, and decode the result.
//!
//! Usage:
//! `cargo run --release -p rci-model --example tinyllama -- [model.gguf] [prompt] [max_new_tokens] [--chat]`
//!
//! Defaults: model `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`
//! (relative to the workspace root), prompt
//! `"What is the capital of France?"`, 32 new tokens.
//! With `--chat`, the prompt is framed as a single user
//! turn with the model's `tokenizer.chat_template`
//! (`<|user|>\n…</s>\n<|assistant|>`); without it the
//! prompt is encoded as raw text, exactly as before.
//! The model file is not committed to git; download it first
//! (see `docs/M2_PLAN.md` slice 1) or pass a path to a
//! compatible TinyLlama Q8_0/Q4_0 GGUF file.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rci_model::{GenerationConfig, LlamaConfig, LlamaModel};
use rci_tokenizer::{ChatMessage, ChatTemplate, LlamaTokenizer, Tokenizer};

fn main() -> ExitCode {
    let chat = env::args().any(|arg| arg == "--chat");
    let args: Vec<String> = env::args().skip(1).filter(|arg| arg != "--chat").collect();
    let model_path = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"));
    let prompt = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "What is the capital of France?".to_string());
    let max_new_tokens: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);

    if !model_path.exists() {
        eprintln!(
            "model file not found: {}\n\
            Download the TinyLlama-1.1B-Chat-v1.0 Q8_0 GGUF file to that path \
            (see docs/M2_PLAN.md slice 1), or pass a model path as the first argument.",
            model_path.display()
        );
        return ExitCode::from(2);
    }

    match run(&model_path, &prompt, max_new_tokens, chat) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(model_path: &Path, prompt: &str, max_new_tokens: usize, chat: bool) -> Result<(), String> {
    let started = Instant::now();
    let model = LlamaModel::load(model_path, LlamaConfig::default())
        .map_err(|e| format!("failed to load model '{}': {e}", model_path.display()))?;
    println!(
        "loaded {} ({} layers, hidden {}, vocab {}) in {:.2}s",
        model_path.display(),
        model.num_layers(),
        model.hidden_size(),
        model.vocab_size(),
        started.elapsed().as_secs_f32()
    );

    let gguf = rci_gguf::parse_file(model_path)
        .map_err(|e| format!("failed to parse GGUF metadata: {e}"))?;
    let tokenizer =
        LlamaTokenizer::from_gguf(&gguf).map_err(|e| format!("failed to build tokenizer: {e}"))?;

    // In chat mode the prompt is a single user turn, framed
    // by the model's own chat template; otherwise it is
    // encoded as raw text, as before.
    let prompt_text = if chat {
        let template = ChatTemplate::from_gguf(&gguf)
            .map_err(|e| format!("failed to read chat template: {e}"))?;
        let rendered = template
            .apply(&[ChatMessage::user(prompt)], true)
            .map_err(|e| format!("failed to render chat prompt: {e}"))?;
        println!("rendered prompt: {rendered:?}");
        rendered
    } else {
        prompt.to_string()
    };

    let tokens = tokenizer
        .encode(&prompt_text)
        .map_err(|e| format!("failed to encode prompt: {e}"))?;
    println!("prompt: {prompt:?}");
    println!("prompt tokens ({}): {tokens:?}", tokens.len());

    let mut session = model
        .create_session()
        .map_err(|e| format!("failed to create session: {e}"))?;

    let prefill_started = Instant::now();
    let prefill = session
        .prefill_tokens(&tokens)
        .map_err(|e| format!("prefill failed: {e}"))?;
    let prefill_elapsed = prefill_started.elapsed();
    let argmax = prefill
        .logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(id, _)| id)
        .unwrap_or(0);
    println!(
        "prefill: {} tokens in {:.2}s ({:.1} tok/s); next-token argmax: {argmax}",
        prefill.tokens_processed,
        prefill_elapsed.as_secs_f32(),
        tokens.len() as f32 / prefill_elapsed.as_secs_f32().max(f32::EPSILON),
    );

    let generate_started = Instant::now();
    let generated = session
        .generate(GenerationConfig {
            max_new_tokens,
            stop_on_eos: true,
        })
        .map_err(|e| format!("generation failed: {e}"))?;
    let generate_elapsed = generate_started.elapsed();
    let text = tokenizer
        .decode(&generated.tokens)
        .map_err(|e| format!("failed to decode generated tokens: {e}"))?;
    println!(
        "generated {} tokens in {:.2}s ({:.1} tok/s), stopped_on_eos: {}",
        generated.generated,
        generate_elapsed.as_secs_f32(),
        generated.generated as f32 / generate_elapsed.as_secs_f32().max(f32::EPSILON),
        generated.stopped_on_eos,
    );
    println!("completion tokens: {:?}", generated.tokens);
    println!("completion: {text}");
    Ok(())
}

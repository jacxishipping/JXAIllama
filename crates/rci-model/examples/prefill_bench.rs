//! Prefill benchmark for TinyLlama: prompt-processing
//! throughput (tok/s) at fixed prompt lengths, on the
//! current `prefill_tokens` path.
//!
//! Usage:
//! `cargo run --release -p rci-model --example prefill_bench -- [model.gguf]`
//!
//! Default model: `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`
//! (relative to the workspace root).
//!
//! The prompts are the opening of *Pride and Prejudice*
//! (Jane Austen, 1813 — public domain), the same corpus as
//! the perplexity example, repeated to reach the longer
//! lengths and truncated to exactly 32 / 128 / 512 tokens.
//! The text is tokenized as raw prose (no chat template).
//! Each length runs on a fresh session after one 32-token
//! warmup, and the run reports tok/s and seconds. The
//! weight-bytes line lets the reader attribute the time:
//! the token-by-token path reads the whole weight set once
//! per token, so tok/s × weight bytes is the effective
//! weight-streaming rate.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rci_model::{LlamaConfig, LlamaModel};
use rci_tokenizer::{LlamaTokenizer, Tokenizer};

/// Fixed benchmark text: the opening of *Pride and
/// Prejudice* (public domain). Repeated to reach the
/// longer prompt lengths.
const CORPUS: &str = "It is a truth universally acknowledged, that a single man in possession \\
    of a good fortune, must be in want of a wife. However little known the feelings or views of \\
    such a man may be on his first entering a neighbourhood, this truth is so well fixed in the \\
    minds of the surrounding families, that he is considered the rightful property of some one \\
    or other of their daughters. 'My dear Mr. Bennet,' said his lady to him one day, 'have you \\
    heard that Netherfield Park is let at last?' Mr. Bennet replied that he had not. 'But it \\
    is,' returned she; 'for Mrs. Long has just been here, and she told me all about it.' Mr. \\
    Bennet made no answer. 'Do you not want to know who has taken it?' cried his wife \\
    impatiently. 'You want to tell me, and I have no objection to hearing it.'";

const LENGTHS: [usize; 3] = [32, 128, 512];

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let preload = args.iter().any(|a| a == "--preload");
    let model_path = args
        .iter()
        .find(|a| *a != "--preload")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"));

    if !model_path.exists() {
        eprintln!(
            "error: model file not found: {} (pass the model path as the first argument)",
            model_path.display()
        );
        return ExitCode::from(2);
    }
    match run(&model_path, preload) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(model_path: &Path, preload: bool) -> Result<(), String> {
    let gguf = rci_gguf::parse_file(model_path)
        .map_err(|e| format!("failed to parse GGUF metadata: {e}"))?;
    let weight_bytes: u64 = gguf.tensors.iter().map(|t| t.byte_length).sum();
    let tokenizer =
        LlamaTokenizer::from_gguf(&gguf).map_err(|e| format!("failed to build tokenizer: {e}"))?;
    // Repeat the corpus until the longest prompt is covered.
    let mut text = String::new();
    while text.len() < CORPUS.len() * 4 {
        text.push_str(CORPUS);
        text.push(' ');
    }
    let tokens = tokenizer
        .encode(&text)
        .map_err(|e| format!("failed to encode benchmark text: {e}"))?;
    println!("model: {}", model_path.display());
    println!(
        "weights: {weight_bytes} bytes ({:.2} GiB)",
        weight_bytes as f64 / (1 << 30) as f64
    );
    println!("prompt text: {} tokens available", tokens.len());

    let started = Instant::now();
    let model = LlamaModel::load(model_path, LlamaConfig::with_preload(preload))
        .map_err(|e| format!("failed to load model: {e}"))?;
    let load_elapsed = started.elapsed().as_secs_f32();
    println!("load: {load_elapsed:.2}s (preload: {preload})");
    println!("dispatch:\n{}", model.dispatch_report().to_text());

    // Warmup: one short prefill so the mmap pages and code
    // are warm before the timed runs.
    {
        let mut session = model
            .create_session()
            .map_err(|e| format!("failed to create session: {e}"))?;
        println!(
            "session bound: {:.1} MiB KV worst case + {:.1} MiB activations at 2048 tokens",
            session.cache_capacity_bytes() as f32 / (1 << 20) as f32,
            model.activation_bytes(2048) as f32 / (1 << 20) as f32
        );
        let warmup_started = Instant::now();
        session
            .prefill_tokens(&tokens[..32])
            .map_err(|e| format!("warmup prefill failed: {e}"))?;
        let warmup_elapsed = warmup_started.elapsed().as_secs_f32();
        println!(
            "warmup (first) prefill 32 tokens: {:.2} tok/s ({warmup_elapsed:.2}s)",
            32.0 / warmup_elapsed
        );
    }

    for &len in &LENGTHS {
        let prompt = &tokens[..len];
        let mut session = model
            .create_session()
            .map_err(|e| format!("failed to create session: {e}"))?;
        let started = Instant::now();
        session
            .prefill_tokens(prompt)
            .map_err(|e| format!("prefill of {len} tokens failed: {e}"))?;
        let elapsed = started.elapsed().as_secs_f32();
        let tok_s = len as f32 / elapsed;
        let (blocks, capacity, kv_bytes) = session.cache_blocks();
        println!(
            "prefill {len:4} tokens: {tok_s:5.2} tok/s ({elapsed:.2}s, {:.2} GiB/s weights; KV {blocks} blocks / {capacity} cap, {:.1} MiB)",
            tok_s * weight_bytes as f32 / (1 << 30) as f32,
            kv_bytes as f32 / (1 << 20) as f32
        );
    }
    Ok(())
}

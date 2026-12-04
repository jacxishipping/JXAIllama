//! Perplexity evaluation for TinyLlama: the quantized compute
//! path vs the F32-reference path, on a fixed corpus.
//!
//! Usage:
//! `cargo run --release -p rci-model --example perplexity -- [model.gguf] [--quantized-only | --reference-only]`
//!
//! Default model: `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`
//! (relative to the workspace root).
//!
//! The corpus is the opening of *Pride and Prejudice* (Jane
//! Austen, 1813 — public domain), embedded here so the run is
//! repeatable with no network fetch. The text is tokenized as
//! raw prose (no chat template) and scored with
//! `LlamaSession::token_logprobs`; perplexity is
//! `exp(-mean log-probability)`.
//!
//! Both paths use the *same* Q8_0 weights: the F32-reference
//! path dequantizes one weight row at a time and runs the F32
//! kernel instead of the fused quantized GEMV. The reported
//! difference therefore measures compute-path rounding (fused
//! quantized SIMD vs straightforward F32 computation), not
//! quantization vs full-precision weights — that comparison
//! would need the original F32 model, which this machine does
//! not have. See `docs/M4_PLAN.md` Slice 5.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rci_model::{LlamaConfig, LlamaModel};
use rci_tokenizer::{LlamaTokenizer, Tokenizer};

/// Fixed evaluation corpus: the opening of *Pride and
/// Prejudice* (public domain). Deliberately ordinary English
/// prose, not a chat prompt, so the number measures general
/// language modelling rather than chat formatting.
const CORPUS: &str = "It is a truth universally acknowledged, that a single man in possession \
    of a good fortune, must be in want of a wife. However little known the feelings or views of \
    such a man may be on his first entering a neighbourhood, this truth is so well fixed in the \
    minds of the surrounding families, that he is considered the rightful property of some one \
    or other of their daughters. 'My dear Mr. Bennet,' said his lady to him one day, 'have you \
    heard that Netherfield Park is let at last?' Mr. Bennet replied that he had not. 'But it \
    is,' returned she; 'for Mrs. Long has just been here, and she told me all about it.' Mr. \
    Bennet made no answer. 'Do you not want to know who has taken it?' cried his wife \
    impatiently. 'You want to tell me, and I have no objection to hearing it.'";

fn main() -> ExitCode {
    let quantized_only = env::args().any(|arg| arg == "--quantized-only");
    let reference_only = env::args().any(|arg| arg == "--reference-only");
    let args: Vec<String> = env::args()
        .skip(1)
        .filter(|arg| arg != "--quantized-only" && arg != "--reference-only")
        .collect();
    let model_path = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"));

    if !model_path.exists() {
        eprintln!(
            "model file not found: {}\n\
            Download the TinyLlama-1.1B-Chat-v1.0 Q8_0 GGUF file to that path \
            (see docs/M2_PLAN.md slice 1), or pass a model path as the first argument.",
            model_path.display()
        );
        return ExitCode::from(2);
    }

    match run(&model_path, quantized_only, reference_only) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// One evaluation run: mean log-probability and perplexity.
struct EvalResult {
    mean_logprob: f32,
    perplexity: f32,
    tokens: usize,
    elapsed_secs: f32,
}

fn evaluate(model_path: &Path, reference_f32: bool, tokens: &[u32]) -> Result<EvalResult, String> {
    let config = if reference_f32 {
        LlamaConfig::with_reference_f32(true)
    } else {
        LlamaConfig::default()
    };
    let model = LlamaModel::load(model_path, config)
        .map_err(|e| format!("failed to load model '{}': {e}", model_path.display()))?;
    assert_eq!(model.reference_f32(), reference_f32);
    let mut session = model
        .create_session()
        .map_err(|e| format!("failed to create session: {e}"))?;
    let started = Instant::now();
    let logprobs = session
        .token_logprobs(tokens)
        .map_err(|e| format!("scoring failed: {e}"))?;
    let elapsed = started.elapsed().as_secs_f32();
    let mean = logprobs.iter().sum::<f32>() / logprobs.len() as f32;
    Ok(EvalResult {
        mean_logprob: mean,
        perplexity: (-mean).exp(),
        tokens: tokens.len(),
        elapsed_secs: elapsed,
    })
}

fn run(model_path: &Path, quantized_only: bool, reference_only: bool) -> Result<(), String> {
    let gguf = rci_gguf::parse_file(model_path)
        .map_err(|e| format!("failed to parse GGUF metadata: {e}"))?;
    let tokenizer =
        LlamaTokenizer::from_gguf(&gguf).map_err(|e| format!("failed to build tokenizer: {e}"))?;
    let tokens = tokenizer
        .encode(CORPUS)
        .map_err(|e| format!("failed to encode corpus: {e}"))?;
    println!("corpus: {} tokens", tokens.len());
    println!("corpus: {CORPUS:?}");

    let mut quantized: Option<EvalResult> = None;
    let mut reference: Option<EvalResult> = None;
    if !reference_only {
        let result = evaluate(model_path, false, &tokens)?;
        println!(
            "quantized : mean logprob {:+.4}, perplexity {:.4} ({:.1} tok/s, {:.1}s)",
            result.mean_logprob,
            result.perplexity,
            result.tokens as f32 / result.elapsed_secs,
            result.elapsed_secs
        );
        quantized = Some(result);
    }
    if !quantized_only {
        let result = evaluate(model_path, true, &tokens)?;
        println!(
            "reference : mean logprob {:+.4}, perplexity {:.4} ({:.1} tok/s, {:.1}s)",
            result.mean_logprob,
            result.perplexity,
            result.tokens as f32 / result.elapsed_secs,
            result.elapsed_secs
        );
        reference = Some(result);
    }
    if let (Some(q), Some(r)) = (quantized, reference) {
        let delta_ppl = r.perplexity - q.perplexity;
        let delta_logprob = r.mean_logprob - q.mean_logprob;
        println!(
            "degradation (reference - quantized): mean logprob {delta_logprob:+.6}, perplexity {delta_ppl:+.4}"
        );
        println!(
            "note: both paths use the same Q8_0 weights; the difference measures compute-path \
            rounding only, not quantization vs full-precision weights."
        );
    }
    Ok(())
}

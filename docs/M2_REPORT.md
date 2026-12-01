# M2 — v0.3.0 First complete inference — report

Date: 2026-12-01. Plan: `docs/M2_PLAN.md`. All six slices
complete and verified at a clean boundary. No GitHub push,
no history/tag change, no `.github/workflows/ci.yml` touch.
Local commit only (see below).

Decisions (James, 2026-12-01): first model
**TinyLlama-1.1B-Chat-v1.0, GGUF Q8_0** (file
`tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, 1.17 GB,
`TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`); license
**Apache-2.0** for the engine code and the model weights.

## The model file — facts read from the file, not guessed

`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`,
1,170,781,568 bytes, GGUF **v3**, architecture `llama`,
`general.name` = `tinyllama_tinyllama-1.1b-chat-v1.0`,
`general.quantization_version` = 2, alignment 32,
**201 tensors** (156 Q8_0, 45 F32). Dimensions:
context 2048, embedding 2048, blocks 22, feed-forward 5632,
heads 32, KV heads 4, head dim 64, RMSNorm eps 1e-5,
RoPE freq base 10000. Tokenizer: model `llama`, BOS 1,
EOS 2, unknown 0, padding 2, vocab 32000, merges present,
chat template present. The file is gitignored under
`models/` and is never committed.

Two corrections to the plan's expectations, found by
inspection: `output.weight` **exists** as its own Q8_0
tensor `[2048, 32000]` — embeddings are *not* tied in this
file, so logits use `output.weight`. `llama.vocab_size` is
**absent** from the metadata (as are
`tokenizer.ggml.add_bos_token` / `add_eos_token`) — vocab
size is derived from the `tokenizer.ggml.tokens` array
length (32000), cross-checked against `output.weight`
dims. ggml layout confirmed: weights are `[in, out]`
(`attn_k`/`attn_v` `[2048, 256]`, `ffn_gate`/`ffn_up`
`[2048, 5632]`, `ffn_down` `[5632, 2048]`).

## What was built

- **Slice 1 — download + inspection** (`models/`,
  `.gitignore`, `docs/M2_PLAN.md`): resumable download,
  verified size, parsed with the existing `rci-gguf`
  parser / `inspect-model` example; facts above recorded.
- **Slice 2 — quantization** (`rci-quant`): scalar Q8_0,
  Q4_0, F16, F32 decoders (checked arithmetic, truncated
  input rejected) and `quantized_gemv` — `y = W x` in ggml
  layout, one output row dequantized at a time into
  scratch. Q8_0/Q4_0 GEMV matches the
  dequantize-then-`gemv` reference with max abs diff
  exactly 0.0 on the tested shapes; F32 matches
  `rci-kernels::gemv` bitwise. 14 tests.
- **Slice 3 — attention** (`rci-attention`): `KvCache`
  (per-layer flat F32 K/V, in-order appends, over-capacity
  is an error), `apply_rope` (llama.cpp pairing —
  `(x[2i], x[2i+1])`, angle `pos * theta^(-2i/d)`; the HF
  `rotate_half` pairing is explicitly not used),
  causal single-head `attend` (two-pass softmax) matching
  a separately written naive reference within 1e-5.
  15 tests.
- **Slice 4 — real tokenizer** (`rci-tokenizer`):
  `LlamaTokenizer::from_gguf`, a faithful port of
  llama.cpp's SentencePiece BPE session (space → `▁`,
  UTF-8 pieces, score-ordered priority-queue merges,
  `<0xXX>` byte fallback), implementing the existing
  `Tokenizer` trait. No gap, nothing faked. File fact:
  all 32,000 vocab scores in this file are exactly 0.0,
  so merging here is effectively leftmost-first greedy;
  the score-ordered merge is still implemented in full.
  BOS is added on encode (llama.cpp default; the file
  carries no `add_bos_token` key), EOS is not. 32 new
  tests, vocab-derived: `"Hello"` → `[1, 10994]`,
  `"Hello world"` → `[1, 10994, 3186]`,
  `"What is the capital of France?"` →
  `[1, 5618, 338, 278, 7483, 310, 3444, 29973]`,
  plus encode→decode round-trips on 15 strings.
- **Slice 5 — model + session** (`rci-model`):
  `LlamaModel::load` (mmap via `rci-memory::MappedFile`,
  parse, `ModelInfo` + full inventory validation via
  `validate_llama_model`: 9 tensors × 22 layers plus
  `token_embd` / `output_norm` / `output` weights; every
  weight must be Q8_0/Q4_0/F32 or fail as
  `UnsupportedTensorType` naming the tensor; dims checked
  against metadata), forward pass (embedding lookup,
  RMSNorm, QKV, RoPE, GQA attention over the KV cache,
  SwiGLU, tied-`output.weight` logits — see correction
  above: logits use the separate `output.weight`),
  `LlamaSession::prefill_tokens` /
  `generate` (greedy argmax, EOS stop). `ModelInfo`
  gained `attention_head_count_kv`, `rope_freq_base`,
  `layer_norm_rms_epsilon`, `bos/eos_token_id`, and the
  vocab-from-tokens fallback. 18 new tests in
  `tests/llama.rs` (10 real-model, 8 fixtures) + 4 new
  in `tests/model.rs`.
- **Slice 6 — example** (`crates/rci-model/examples/tinyllama.rs`):
  loads a GGUF path (default the model above), encodes a
  prompt, prefills, greedy-generates, decodes, prints
  text and per-token timing; clear error when the file is
  absent.

Memory: weights stay memory-mapped and are never expanded
to F32 (a full expansion would be ~4.4 GB on a 7.7 GiB
machine with ~0.7 GiB free at plan time). Only the KV
cache (~92 MB at max_seq 2048) and small activation
scratch are allocated. No new unsafe blocks (still
exactly one in the workspace: memmap2's `map` call).
No new external dependencies (only workspace-crate edges;
`thiserror` was already in `Cargo.lock`).

## Exit criteria — demonstrated

- TinyLlama-1.1B-Chat-v1.0 Q8_0 loads: 201 tensors,
  dimensions asserted (hidden 2048, layers 22, FF 5632,
  heads 32, KV heads 4, vocab 32000, context 2048).
- Prefill produces finite logits: `[BOS]` → logits len
  32000, all finite, argmax 529, max 10.8888,
  min −20.0443, first 5
  `[−4.7048, 1.0030, 4.4770, 1.5012, −1.8600]`;
  bitwise identical across two fresh sessions.
  `[1, 259, 13]` → finite, argmax 29966, max 10.8675,
  min −14.9311.
- Greedy generation matches expected-token checks (no
  pinned llama.cpp exists yet — see limitations):
  `"The capital of France is"` → next-token argmax 3681
  (`" Paris"`) and completion
  `" Paris, and it is the most populous city in the country. Paris is"`;
  `"Hello"` → `"World.java\n\n```java\nimport java.util.Scanner;\n"`.
  Both are coherent multi-token continuations, which a
  broken forward pass (wrong layout, RoPE, attention,
  or SwiGLU) would not produce.
- Unsupported architecture / tensor type return
  actionable errors (fixtures in `tests/llama.rs`).

## Example runs (release, this machine)

```text
$ cargo run --release -p rci-model --example tinyllama -- \
    models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf "The capital of France is" 16
loaded ... (22 layers, hidden 2048, vocab 32000) in 0.01s
prompt tokens (6): [1, 1576, 7483, 310, 3444, 338]
prefill: 6 tokens in 8.59s (0.7 tok/s); next-token argmax: 3681
generated 16 tokens in 22.68s (0.7 tok/s), stopped_on_eos: false
completion:  Paris, and it is the most populous city in the country. Paris is
```

`"What is the capital of France?"` (8 tokens, 11.39s
prefill) has next-token argmax **2 (EOS)**, so greedy
generation stops immediately with an empty completion.
That is the model's own output on a raw question with no
chat-template framing — the file's chat template wraps
user turns as `<|user|>\n…</s>\n<|assistant|>` — and the
two probes above show the forward pass itself is
correct; applying the chat template is follow-up work,
not a correctness fix. Speed: ~0.7 tok/s in release
(~1.4 s/token), ~19.6 s/token in debug. Scalar only;
no prefill optimisation yet (M5).

## Verification (all exit 0)

```bash
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace            # 52 suites, 243 passed, 0 failed (was 160 in M1)
cargo check --workspace --target aarch64-unknown-linux-gnu
cargo run --release -p rci-model --example tinyllama -- <model> "<prompt>" 32
```

Only warnings are the pre-existing unused-dependency
warnings (workspace and per-crate), kept deliberately
since Sprint 01. Per-crate new tests: `rci-quant` 14,
`rci-attention` 15, `rci-tokenizer` 32,
`rci-model` 22 (18 llama + 4 model-metadata).

## Known limitations

- AArch64 is a cross-check only. `cargo test --workspace
  --target aarch64-unknown-linux-gnu` could **not** run in
  this VM: `aarch64-linux-gnu-gcc` / qemu-user are not
  installed here, so no AArch64 test results are claimed.
- No llama.cpp comparison: no llama.cpp pin exists yet,
  so "matches reference behavior" is evidenced by the
  expected-token checks above, not a llama.cpp diff.
  That comparison is M5/M8 work.
- F16 weights are rejected at load even though
  `rci-quant` can decode F16: there is no F16 GEMV path,
  so F16 fails as `UnsupportedTensorType` like any other
  unsupported type.
- The example does not apply the file's chat template;
  prompts are encoded as raw text. Chat-template
  handling is a follow-up.
- `Engine::load_model` (spec §3) is still deferred to
  the API freeze (M9): `rci-core` cannot depend on
  `rci-model`. M2's inference API is `LlamaModel` /
  `LlamaSession` in `rci-model`.
- Scalar only, ~0.7 tok/s; no batching, no KV block
  allocator, no NUMA (M5/M6). Real-model tests skip
  gracefully (with a printed note) if the gitignored
  model file is absent.
- `rci-quant` Q4_0 decoding exists and is tested, but
  no Q4_0 model has been run end to end; fused
  quantized GEMM and perplexity evaluation are M4.

## Next

M3 — v0.4.0 SIMD (AVX2 / NEON, dispatch, fallback
tests), using the M2 scalar paths as correctness
oracles. Open decisions still to settle: llama.cpp
pin, GGUF version / tokenizer type for future models
(this model: GGUF v3, `llama` tokenizer), numeric
tolerances, allocation limits, CI host / AArch64
native runner.

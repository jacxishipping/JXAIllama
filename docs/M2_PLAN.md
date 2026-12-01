# M2 — v0.3.0 First complete inference — plan

Status: in progress (2026-12-01). M1 / v0.2.0 Runtime core is
complete and pushed to GitHub as snapshot `e6a7bad` (local commit
`009bda5`, 160 tests). Sprint 01 / M0 v0.1.0 Foundation is complete
and tagged locally `v0.1.0-foundation` (`f487b30`).

Sources: `docs/planning/ROADMAP.md` (M2), `docs/planning/IMPLEMENTATION_SPEC.md`
§3, §4, §5, §7, §8, §11, `docs/M1_PLAN.md`, `docs/M1_REPORT.md`.

## Decisions (James, 2026-12-01)

- First model: **TinyLlama-1.1B-Chat-v1.0, GGUF Q8_0** — file
  `tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, 1.17 GB,
  `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`.
- License: **Apache-2.0** for the engine code and the model weights.
- Still open (settle from the file, or defer explicitly):
  GGUF version, tokenizer type, llama.cpp pin, numeric
  tolerances, allocation limits. The GGUF version and tokenizer
  type are **read from the downloaded file's header/metadata**
  in slice 1 — never guessed.

## Hard constraints

- **Memory:** this VM has 7.7 GiB RAM, ~0.7 GiB free at plan
  time. The model is 1.1B parameters: a full F32 expansion
  would be ~4.4 GB and does not fit. Weights therefore stay
  **memory-mapped** (`rci-memory::MappedFile`) for the life of
  the model and are dequantized **one row at a time** into a
  small scratch buffer inside the quantized GEMV. No slice
  may allocate a full-model F32 copy. The KV cache and
  activations are the only large per-session allocations, and
  they are bounded by `max_seq_len` (default 2048, the model's
  context length — verify from the file).
- **No new unsafe blocks** without justification recorded in
  `docs/UNSAFE_POLICY.md`. (Workspace has exactly one: the
  memmap2 `map` call in `rci-memory`.)
- **No new external dependencies** unless needed; record any
  added in the report.
- **Scalar reference is the correctness oracle** for every
  kernel. No SIMD in M2 (M3). Never claim a kernel/ISA ran
  unless runtime dispatch confirms it.
- **GGUF files are untrusted input:** bounded validation via
  the existing `rci-gguf` parser; unsupported architectures
  and tensor types fail explicitly with actionable errors.
- The 1.17 GB model file is **never committed to git**: it
  lives untracked under `models/` (gitignored) and the
  example loads it from that path.
- Do NOT push to GitHub, do NOT touch tag
  `v0.1.0-foundation`, do NOT rewrite history. One local
  commit at the end, authored
  `jacxishipping <jacxishipping@gmail.com>`.

## Dependency direction

```
rci-core, rci-tensor, rci-gguf, rci-kernels, rci-memory (M0/M1, done)
  rci-quant     (dequant + quantized GEMV; deps: rci-tensor, half)
  rci-attention (RoPE, GQA attention, KV cache; deps: rci-tensor, rci-kernels)
  rci-tokenizer (real Llama BPE; deps: rci-core)
  rci-model     (LlamaModel + LlamaSession; deps: rci-core, rci-tensor,
                 rci-gguf, rci-memory, rci-quant, rci-attention,
                 rci-tokenizer, rci-kernels)
```

`Engine::load_model` (spec §3) is **not** M2 work: `rci-core`
cannot depend on `rci-model`, and an object-safe model
abstraction belongs with the API freeze (M9). M2's public
inference API lives in `rci-model` (`LlamaModel`,
`LlamaSession`); the M1 `rci-runtime::Session::run_graph`
stays as the graph-execution API.

## GGUF layout — verify from the file, do not assume

ggml stores a weight with `ne = [in_features, out_features]`
(contiguous over the input dimension), so a GEMV is
`y[j] = sum_k W[k + in*j] * x[k]`. The implementer of slice 5
must confirm this against the real file (e.g. expect
`blk.0.attn_v.weight` dims `[2048, 512]` for 4 KV heads × 64
head dim, and `token_embd.weight` dims `[2048, 32000]`) and
record the observed dims in the report. If the observed dims
contradict the convention, stop and reconcile — do not
silently transpose. Embedding lookup is column `t` of
`token_embd.weight`. **Verified 2026-12-01:**
`output.weight` exists as its own Q8_0 tensor
(`[2048, 32000]`), so logits use `output.weight`, not the
tied embedding; `attn_v`/`attn_k` are `[2048, 256]`.

Expected TinyLlama-1.1B-Chat-v1.0 dimensions (verify all from
the file in slice 1): hidden 2048, layers 22, heads 32,
KV heads 4, head dim 64, feed-forward 5632, vocab 32000,
context 2048, RoPE theta 10000, RMSNorm eps 1e-5. Tensor
types expected: Q8_0 weights, F32 norms. Any other type is
an explicit error in slice 5 until its decoder exists.

## Slices (dependency order)

### Slice 1 — Model download + inspection + gitignore
- Download the Q8_0 file to `models/` (curl, resumable),
  verify size (~1.17 GB) and that it parses with the existing
  `rci-gguf` parser / `inspect-model` example.
- Record from the file itself: GGUF version, tokenizer model
  type (`tokenizer.ggml.model`), all `llama.*` dimensions,
  tensor inventory (names, dims, types), whether
  `output.weight` exists, RoPE freq base, norm epsilon,
  BOS/EOS ids, `tokenizer.ggml.add_bos_token`.
- Add `models/` to `.gitignore`. Write this plan.
- Exit: file on disk, inspected, facts recorded in the
  report; nothing yet depends on a guessed dimension.

### Slice 1 — verified facts (2026-12-01, from the real file)

File: `models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`,
1,170,781,568 bytes. GGUF **v3**, architecture `llama`,
`general.name` = `tinyllama_tinyllama-1.1b-chat-v1.0`,
`general.quantization_version` = 2, alignment 32,
data_start 1709440, **201 tensors** (156 Q8_0, 45 F32).
Dimensions: context 2048, embedding 2048, blocks 22,
feed-forward 5632, heads 32, KV heads 4, RMSNorm eps 1e-5,
RoPE freq base 10000. Tokenizer: model `llama`,
BOS 1, EOS 2, unknown 0, padding 2, vocab 32000
(`tokenizer.ggml.tokens` / `scores` / `token_type` arrays,
`merges` present, chat template present).
**Corrections to the plan's expectations:**
`output.weight` **exists** (Q8_0 `[2048, 32000]`) — the
embeddings are *not* tied in this file; slice 5 must use
`output.weight` for logits. `llama.vocab_size` is **absent**
from the metadata, as are `tokenizer.ggml.add_bos_token` /
`add_eos_token` — slice 5 derives vocab size from the
tokenizer tokens array (32000, cross-checked against
`output.weight` dims `[2048, 32000]`), and slice 4 treats
BOS addition per llama.cpp defaults, documented in code.
ggml layout confirmed: `attn_k`/`attn_v` are `[2048, 256]`
(`[in, out]`), `ffn_gate`/`ffn_up` are `[2048, 5632]`,
`ffn_down` is `[5632, 2048]`, `token_embd.weight` is
`[2048, 32000]`.

### Slice 2 — Quantization decoding + quantized GEMV (rci-quant)
- Scalar decoders: Q8_0 (32 els/block, 2-byte F16 scale +
  32 int8), Q4_0 (32 els/block, 2-byte F16 scale + 16 bytes
  packed nibbles), F16 → F32. Each decoder validates block
  counts / lengths with checked arithmetic and rejects
  truncated input; no `unsafe`.
- `quantized_gemv`: `y = W x` for a weight stored in ggml
  layout (see above) with dtype Q8_0, Q4_0 or F32, dequantizing
  one output row at a time into a caller-provided scratch
  buffer (size = input length). F32 path must match the
  existing scalar `rci-kernels::gemv` exactly; Q8_0/Q4_0 paths
  must match a whole-tensor dequantize-then-`gemv` reference
  within 1e-5 relative (they accumulate in the same order,
  so expect near-exact agreement; record the observed max
  error in tests).
- Verification: hand-computed block fixtures (known scale +
  known bytes → known floats, including negative/zero scale
  and extreme int8 values), round-trip property test
  (dequantize(quantize(x)) ≈ x is *not* available — instead
  assert dequantize is the exact inverse of the documented
  block encoding on crafted blocks), GEMV vs reference on
  random small matrices for all three dtypes.
- Exit: any Q8_0/Q4_0/F32 weight row can be multiplied
  without a full-model F32 expansion.

### Slice 3 — RoPE + GQA attention + KV cache (rci-attention)
- `KvCache`: per-layer K/V storage, `append(layer, pos, k, v)`,
  `get(layer, pos)` views, `reset()`, capacity
  `layers × max_seq × kv_heads × head_dim` F32, checked
  arithmetic, over-capacity is an error (never silent
  truncation). `max_seq` is caller-chosen, default 2048.
- `apply_rope(q, k, pos, theta, head_dim)`: llama.cpp pairing
  — pair `(x[2i], x[2i+1])`, angle `pos * theta^(-2i/d)` —
  verified against hand-computed values for a small head dim
  (e.g. d=4, pos=1, theta=10000). Document the pairing
  choice in the code; the HF `rotate_half` pairing is a
  different convention and is *not* used.
- Causal GQA attention (scalar, F32): for one query head,
  scores over positions `0..=pos` against its KV head
  (`kv_head = q_head / (q_heads / kv_heads)`), scale
  `1/sqrt(head_dim)`, online or two-pass softmax in F32,
  weighted sum of V. Must match a naive reference
  implementation (separate code path in the test, computing
  full scores then softmax then weighted sum) within 1e-5
  relative. Causal masking is a test: attention at `pos`
  must be identical with and without future positions present
  in the cache.
- Verification: RoPE hand-computed fixtures, attention vs
  naive reference on random small inputs, GQA head-mapping
  test (KV head sharing changes output only via the mapped
  head), KV cache capacity/reset/overflow tests.
- Exit: attention math is a tested scalar reference; no
  kernel in this crate claims SIMD.

### Slice 4 — Real Llama tokenizer (rci-tokenizer)
- Target: a real tokenizer built from the GGUF file's own
  tokenizer metadata — `tokenizer.ggml.tokens` (strings),
  `tokenizer.ggml.scores`, `tokenizer.ggml.merges` (if
  present), `tokenizer.ggml.bos_token_id` /
  `eos_token_id`, `tokenizer.ggml.model` must be `"llama"`
  (SentencePiece BPE); any other model type is an explicit
  error. Implement the llama.cpp SentencePiece BPE algorithm
  (UTF-8 pre-tokenization into byte pieces, merge by score
  order), with `encode`/`decode` satisfying the existing
  `Tokenizer` trait. `decode` must round-trip `encode` on
  the model's own test strings.
- If, after inspecting the actual arrays, full BPE is not
  feasible inside M2, the slice must stop at a documented
  boundary instead: token-ID prefill/generate still ships
  (slices 5–6), `LlamaTokenizer` is marked unimplemented
  with an explicit error, and the report records the
  tokenizer as the follow-up. **Never fake a tokenizer**:
  no byte-identity tokenizer may be presented as the real
  one, and no text in/out may be claimed if it does not work.
- Verification: encode known strings and compare token ids
  against ids produced by the file's own vocabulary where
  checkable (single-token strings from the vocab, BOS/EOS
  handling per `add_bos_token`/`add_eos_token`), decode
  round-trip on several strings including multi-byte UTF-8,
  out-of-range id rejection.
- Exit: either a real tokenizer, or an explicit, documented
  gap with token-ID inference still working.

### Slice 5 — Llama model load + forward + session (rci-model)
- `LlamaModel::load(path, config)`: mmap the file
  (`rci-memory::MappedFile`), parse with `rci-gguf`
  (untrusted input), extract `ModelInfo`, validate via the
  `llama` registry entry — extended to require the full
  TinyLlama tensor inventory (all per-layer tensors for all
  `block_count` layers, `token_embd.weight`,
  `output_norm.weight`; `output.weight` optional, tied
  otherwise) and the required dimensions
  (`llama.embedding_length`, `llama.block_count`,
  `llama.feed_forward_length`, `llama.attention.head_count`,
  `llama.attention.head_count_kv`, `llama.vocab_size`,
  `llama.context_length`). Every weight tensor must be
  Q8_0, Q4_0 or F32; anything else is
  `EngineError::UnsupportedTensorType` naming the tensor.
  Dimension mismatches are `EngineError::InvalidShape`.
- Forward (one token position, scalar, F32 activations):
  embedding lookup → per layer: RMSNorm → QKV projections
  (quantized GEMV) → RoPE on Q/K → GQA attention over the
  KV cache → output projection → residual → RMSNorm →
  gate/up projections → SwiGLU (`silu(gate) * up`) → down
  projection → residual → final RMSNorm → logits via tied
  output weight. Reuse `rci-kernels` RMSNorm/SiLU where they
  apply; new scalar code lives in this crate or `rci-kernels`
  as appropriate, with the same oracle rule.
- `LlamaSession` (owned by the model, holds the KV cache and
  position): `prefill_tokens(&[u32]) -> PrefillResult`
  (logits of the last position, finite, `Vec<f32>` length
  vocab), `generate(GenerationConfig { max_new_tokens,
  stop_on_eos }) -> GenerationResult` (greedy argmax, one
  token at a time through prefill of the single new token,
  stops at EOS or the limit, returns token ids). Empty
  prompt is `InferenceError::InvalidInput`; token ids ≥
  vocab are rejected; prefill past `max_seq` is an error.
- Verification: load the real file (dimensions/tensor
  inventory asserted); prefill on `[BOS]` and on a short
  token sequence gives finite logits, deterministic across
  two runs (bitwise, scalar path); greedy generation from a
  short prompt produces tokens that decode (slice 4) to
  non-empty text; unsupported-architecture and
  unsupported-tensor-type fixtures fail with actionable
  errors; session reset clears the KV cache and position.
- Exit: the roadmap's M2 exit criteria, except the
  llama.cpp comparison (no pinned llama.cpp exists yet —
  that comparison is M5/M8 work; record it as a gap).

### Slice 6 — Example + integration + report + commit
- Example (e.g. `crates/rci-model/examples/tinyllama.rs` or
  workspace `examples/`): load `models/tinyllama-*.Q8_0.gguf`,
  encode a prompt with the real tokenizer (slice 4) — or
  accept token ids when the tokenizer is the documented gap
  — prefill, greedy-generate, decode and print the text with
  per-token timing. The example takes the model path as an
  argument and fails with a clear message when the file is
  absent (the file is never committed).
- Full workspace verification (below), real-model example
  run end to end, `docs/M2_REPORT.md` (what was built, exit
  criteria evidence, exact test counts, example output,
  known limitations, every caveat), single local commit
  `M2: first inference (v0.3.0)`.

## Verification (after every slice, all must exit 0)

```bash
cargo fmt --all --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace --target aarch64-unknown-linux-gnu
```

AArch64 is a cross-check only — `gcc-aarch64` / qemu may not
be installed in this VM; if AArch64 tests cannot run, say
only that the cross-check passed and do NOT claim AArch64
test results. No slice lands with a failing check. If a
slice cannot be completed cleanly, stop at the last verified
boundary and report what is done and what is next.

## Out of scope for M2 (do not start)

SIMD kernels (M3), full M4 quantization (Q4_0/Q8_0 *decoders*
are in scope here; fused quantized GEMM, perplexity
evaluation are M4), prefill optimisation / tiled attention
(M5), KV block allocator / batching / NUMA (M6), extra
architectures (M7), llama.cpp benchmark comparison (M5/M8),
stable API (M9). `rci-bench` gains no M2 benchmark suite
beyond the example's own timing printout.

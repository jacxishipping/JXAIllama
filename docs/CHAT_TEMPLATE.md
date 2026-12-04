# Chat template for the TinyLlama example

Date: 2026-12-01. Follow-up to M2 (the chat-template gap
recorded in `docs/M2_REPORT.md`) and M3. Local commit only;
nothing pushed to GitHub.

## The template, read from the file

`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf` (GGUF v3)
carries `tokenizer.chat_template` (Jinja):

```jinja
{% for message in messages %}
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
{% endfor %}
```

One correction to the copy of the template quoted in the
task: in the file itself the `\n` inside the role-tag
quotes is a **real newline character**, not the two-character
`\n` escape. This was found by the real-file test, which
failed until validation accepted both forms (see below).
The EOS text is `</s>` (token 2), resolved from the file's
own `tokenizer.ggml.eos_token_id` /
`tokenizer.ggml.tokens`.

## What was built

- **`rci-tokenizer`, `src/chat.rs`** — `ChatMessage`
  (`role: ChatRole`, `content: String`), `ChatRole`
  (`System` / `User` / `Assistant`), and `ChatTemplate`:
  `from_gguf(&GgufFile)` reads `tokenizer.chat_template`
  and the EOS text, and validates the template has exactly
  the TinyLlama shape (a `{% for message in messages %}`
  loop; `user` / `system` / `assistant` branches each
  emitting `'<|role|>\n' + content + eos_token`; an
  `add_generation_prompt` branch emitting
  `'<|assistant|>'`). `apply(messages,
  add_generation_prompt)` renders each message as
  `<|role|>\n{content}{eos}\n` and appends a bare
  `<|assistant|>` when a reply is requested.
- **No general Jinja engine.** Any other template shape
  is rejected with `EngineError::InvalidConfig` naming the
  missing markers (a Llama-3 / ChatML template fails
  validation instead of rendering the wrong framing).
- **The one deliberate simplification.** A faithful Jinja
  render would also emit the template source's inter-tag
  whitespace (blank lines before the first tag and after
  each `{% endif %}`). That whitespace is not reproduced.
  Instead each message ends with one newline after its EOS,
  which is the framing recorded in `docs/M2_REPORT.md`:
  `<|user|>\n…</s>\n<|assistant|>`.
- **`rci-model`, `examples/tinyllama.rs`** — a `--chat`
  flag. In chat mode the prompt is a single user turn with
  the generation prompt, and the rendered prompt is printed
  so it is inspectable. Without the flag the prompt is
  encoded as raw text, exactly as before.
  `cargo run --release -p rci-model --example tinyllama --
  [model.gguf] [prompt] [max_new_tokens] [--chat]`

## Tests

`crates/rci-tokenizer/tests/chat.rs`, 10 tests: single
user turn with/without the generation prompt (exact
strings), a multi-turn system+user+assistant+user
conversation (exact string), empty messages, the EOS text
coming from the file vocabulary, missing-template and
unsupported-template errors (ChatML shape, a template
without the generation-prompt branch, a non-string
template, an out-of-range EOS id), the real-newline
variant of the role tags, and a real-file test (skipped
when `models/` is absent) that reads the template from
the model file and asserts the exact rendering.

## Verification (all exit 0)

`cargo fmt --all --check`, `cargo check --workspace`,
`cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace` (**56 suites, 277 passed, 0
failed** — was 55 suites / 267 in M3; the new suite is
the 10 chat tests), `cargo check --workspace --target
aarch64-unknown-linux-gnu` (check only; no AArch64 test
results are claimed).

## Demo (release, this machine)

Chat mode, first rendering, no alternative tried:

```text
$ cargo run --release -p rci-model --example tinyllama -- \
    models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
    "What is the capital of France?" 32 --chat
rendered prompt: "<|user|>\nWhat is the capital of France?</s>\n<|assistant|>"
prompt tokens (24): [1, 29966, 29989, 1792, 29989, 29958, 13, 5618, 338, 278,
    7483, 310, 3444, 29973, 829, 29879, 29958, 13, 29966, 29989, 465, 22137,
    29989, 29958]
prefill: 24 tokens in 7.20s (3.3 tok/s); next-token argmax: 13
generated 8 tokens in 2.35s (3.4 tok/s), stopped_on_eos: true
completion tokens: [13, 1576, 7483, 310, 3444, 338, 3681, 29889]
completion:
The capital of France is Paris.
```

The question that used to return EOS immediately now
answers correctly. Note the prompt tokens: `</s>` is
encoded as ordinary pieces (13, 829, …), not as token 2,
because `LlamaTokenizer::encode` does not parse
special-token spellings in its input (M2, "what is not
implemented"). The model still answers correctly with
that encoding; parsing `</s>` to token 2 is a possible
follow-up, not something this change claims.

Regression, default (non-chat) mode, same run:

```text
prompt tokens (6): [1, 1576, 7483, 310, 3444, 338]
prefill: 6 tokens in 1.77s (3.4 tok/s); next-token argmax: 3681
generated 16 tokens in 4.08s (3.9 tok/s), stopped_on_eos: false
completion tokens: [3681, 29892, 322, 372, 338, 278, 1556, 14938, 681, 4272,
    297, 278, 4234, 29889, 3681, 338]
completion:  Paris, and it is the most populous city in the country. Paris is
```

Token-for-token identical to M2/M3.

## Caveats

- Only the TinyLlama template shape is supported; other
  models' templates are rejected explicitly.
- The example's chat mode is a single user turn only —
  there is no multi-turn CLI yet.
- Speed is unchanged (~3.4–3.9 tok/s here).

# Implementation Specification

## 1. Workspace

Suggested structure:

```text
rust-cpu-inference/
├── Cargo.toml
├── Cargo.lock
├── rust-toolchain.toml
├── .cargo/config.toml
├── crates/
│   ├── rci-core/
│   ├── rci-runtime/
│   ├── rci-tensor/
│   ├── rci-model/
│   ├── rci-gguf/
│   ├── rci-kernels/
│   ├── rci-quant/
│   ├── rci-memory/
│   ├── rci-hardware/
│   ├── rci-scheduler/
│   ├── rci-attention/
│   ├── rci-tokenizer/
│   └── rci-bench/
├── examples/
├── tests/
├── benchmarks/
├── scripts/
└── docs/
```

## 2. Cargo workspace baseline

```toml
[workspace]
resolver = "2"
members = [
  "crates/rci-core",
  "crates/rci-runtime",
  "crates/rci-tensor",
  "crates/rci-model",
  "crates/rci-gguf",
  "crates/rci-kernels",
  "crates/rci-quant",
  "crates/rci-memory",
  "crates/rci-hardware",
  "crates/rci-scheduler",
  "crates/rci-attention",
  "crates/rci-tokenizer",
  "crates/rci-bench",
]

[workspace.package]
edition = "2024"
license = "Apache-2.0"
rust-version = "1.85"

[workspace.dependencies]
thiserror = "2"
anyhow = "1"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tracing = "0.1"
tracing-subscriber = "0.3"
half = "2"
bytemuck = "1"
memmap2 = "0.9"
rayon = "1"
crossbeam-channel = "0.5"
parking_lot = "0.12"
libc = "0.2"
raw-cpuid = "11"
clap = { version = "4", features = ["derive"] }

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
panic = "unwind"

[profile.bench]
inherits = "release"
debug = true
```

Pin and verify exact versions in Cargo.lock at project initialization. Recheck MSRV and platform support. Keep optional dependencies optional.

## 3. Public API sketch

The following is an interface proposal; implementation may refine lifetimes and ownership.

```rust
pub struct EngineConfig {
    pub num_threads: Option<usize>,
    pub memory_limit_bytes: Option<u64>,
    pub numa_enabled: bool,
    pub kernel_autotuning: bool,
    pub allow_mmap: bool,
}

pub struct Engine { /* private runtime context */ }
pub struct Model { /* validated weights and metadata */ }
pub struct Session { /* request-owned state and KV cache */ }

impl Engine {
    pub fn new(config: EngineConfig) -> Result<Self, EngineError>;
    pub fn hardware_info(&self) -> &HardwareInfo;
    pub fn load_model(&self, config: ModelConfig) -> Result<Model, EngineError>;
}

impl Model {
    pub fn info(&self) -> &ModelInfo;
    pub fn create_session(&self) -> Result<Session, EngineError>;
}

impl Session {
    pub fn prefill_tokens(&mut self, tokens: &[u32])
        -> Result<PrefillResult, InferenceError>;
    pub fn generate(&mut self, config: GenerationConfig)
        -> Result<GenerationResult, InferenceError>;
    pub fn reset(&mut self);
}
```

Provide both text and token-ID APIs, but use token IDs for reproducible performance tests.

## 4. Tensor contracts

Core metadata:
- DType.
- Shape.
- Strides.
- Layout.
- Byte length.
- Alignment.
- Storage ownership/view.
- Quantization block metadata where applicable.

Do not represent packed quantized blocks as ordinary F32/F16 slices. Quantized layouts must expose block size, encoded bytes, scale/minimum metadata and format-specific validation.

All shape products and byte-offset calculations must use checked arithmetic.

## 5. Kernel contract

A kernel candidate declares:
- Supported operation.
- Supported dtypes and quant formats.
- Supported layouts/strides.
- Shape constraints.
- Required CPU features.
- Required OS enablement.
- Alignment constraints.
- Workspace requirements.
- Accumulation precision.
- Threading behavior.

Dispatcher selection order:
1. Validate operation and tensor metadata.
2. Determine workload shape and dtype.
3. Check compiled candidates.
4. Check CPU and OS usability.
5. Check alignment/layout requirements.
6. Select best eligible candidate using deterministic policy or cached tuning.
7. Fall back to scalar reference if no optimized candidate qualifies.

Log selected kernel in diagnostic mode. Never label a scalar fallback as SIMD.

## 6. Hardware detection

Normalized architecture enum:
- X86_64
- Aarch64
- Unknown

Discover:
- Vendor and CPU model where available.
- Physical/logical cores.
- Cache hierarchy.
- SIMD features.
- NUMA topology.
- Available memory.
- OS and kernel version.

Separate:
- Hardware advertises feature.
- OS has enabled required state.
- Current process can use feature.
- Kernel was compiled.
- Kernel supports current operation and shape.

On x86, use Rust runtime feature detection and carefully validated OS state for extensions requiring it. AMX needs appropriate OS permission and tile-state setup. On ARM, detect optional NEON/SVE/SVE2 capabilities with platform-correct mechanisms.

## 7. GGUF loader

Stages:
1. Open file and select mmap or read mode.
2. Parse magic and version.
3. Parse metadata with allocation limits.
4. Parse tensor directory.
5. Validate names, dimensions, type, alignment, offsets and byte lengths.
6. Validate all ranges against file length.
7. Resolve architecture metadata.
8. Build a validated tensor store.
9. Pass metadata to architecture registry.

Reject malformed and unsupported inputs. Avoid unchecked arithmetic and unbounded allocation.

## 8. Initial architecture execution graph

Llama-family decoder-only path:
1. Token embedding.
2. Per-layer RMSNorm.
3. Q/K/V projections.
4. RoPE.
5. Causal MHA/GQA.
6. Output projection.
7. Residual.
8. RMSNorm.
9. Gate/up projections and SwiGLU.
10. Down projection.
11. Residual.
12. Final normalization.
13. Output logits.

Architecture support must be validated by tensor names, dimensions, metadata and reference outputs. Do not assume all Llama-derived models use identical details.

## 9. Memory manager

Implement:
- Model mapping and optional preload.
- Tensor arena with lifetimes.
- Aligned kernel workspace.
- KV cache blocks.
- Session-owned buffers.
- Memory admission estimate and safety margin.
- Allocation and page-fault metrics.

Do not promise exact RAM use from a rough estimate. Record actual peak RSS and allocator metrics.

## 10. Threading

Start with a bounded worker pool and explicit thread-count configuration. Avoid nested oversubscription. The kernel interface must make threading ownership clear: either the operator scheduler parallelizes a kernel or the kernel parallelizes internally, not both unintentionally.

Add affinity and NUMA policies only after baseline correctness and thread scaling are measured.

## 11. Error model

Use typed errors for:
- Unsupported architecture.
- Unsupported GGUF version.
- Invalid metadata.
- Invalid tensor offset/length.
- Unsupported tensor type.
- Unsupported model architecture.
- Insufficient memory estimate.
- Kernel unavailable.
- Numerical or execution failure.
- Cancelled execution.

Errors must include actionable context without leaking unsafe memory details.

## 12. Unsafe Rust policy

Unsafe code is permitted only in small audited modules, such as SIMD intrinsics, mmap access and specialized pointer-based kernels.

Every unsafe block must document:
- Pointer validity.
- Length and bounds invariants.
- Alignment requirements.
- Aliasing assumptions.
- CPU feature preconditions.
- Thread-safety assumptions.

Run Miri for applicable safe abstractions and sanitizer-enabled tests where supported.

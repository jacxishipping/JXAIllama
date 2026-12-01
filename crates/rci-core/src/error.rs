//! Structured errors for `rci-core`.
//!
//! Typed errors (Implementation Spec §11). Every variant carries
//! actionable context — which operation, tensor, or value was
//! invalid and what would fix it — and never leaks memory
//! addresses, raw pointers, or unsafe details. Errors are values,
//! never panics.

use thiserror::Error;

/// Errors from engine construction, configuration, graph
/// validation, and graph execution.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum EngineError {
    /// An `EngineConfig` field is out of range.
    #[error("invalid configuration: {reason}")]
    InvalidConfig { reason: String },

    /// A model architecture is not supported by this build.
    #[error("unsupported architecture {architecture}: {detail}")]
    UnsupportedArchitecture {
        architecture: String,
        detail: String,
    },

    /// A GGUF version is not supported.
    #[error("unsupported GGUF version {version}: only v2 and v3 are supported")]
    UnsupportedGgufVersion { version: u32 },

    /// A tensor dtype is not supported for the requested operation.
    #[error("unsupported tensor type {dtype} for {what}: {detail}")]
    UnsupportedTensorType {
        dtype: String,
        what: String,
        detail: String,
    },

    /// A tensor shape does not match what an operation requires.
    #[error("invalid shape for {what}: shape {shape:?} — {reason}")]
    InvalidShape {
        what: String,
        shape: Vec<usize>,
        reason: String,
    },

    /// A tensor has the wrong dtype for an operation.
    #[error("dtype mismatch for tensor {tensor}: expected {expected}, got {actual}")]
    DTypeMismatch {
        tensor: String,
        expected: String,
        actual: String,
    },

    /// A graph refers to an operator the registry does not know.
    #[error("unknown operator {name}: register it or use one of the built-in operators")]
    UnknownOperator { name: String },

    /// An operator name is already registered.
    #[error("duplicate operator {name}: an operator with this name is already registered")]
    DuplicateOperator { name: String },

    /// A graph has a dependency cycle.
    #[error(
        "graph cycle involving nodes {nodes:?}: reorder the nodes so every input is produced before it is used"
    )]
    GraphCycle { nodes: Vec<String> },

    /// A node refers to a tensor that is neither a graph input nor
    /// produced by another node.
    #[error(
        "missing input tensor {tensor} for node {node}: declare it as a graph input or produce it with an earlier node"
    )]
    MissingInput { tensor: String, node: String },

    /// Two graph inputs, or two node outputs, share a name.
    #[error("duplicate tensor {name}: tensor names must be unique within a graph")]
    DuplicateTensor { name: String },

    /// A declared graph output is not produced by any node or input.
    #[error("missing output tensor {name}: no node produces it and it is not a graph input")]
    MissingOutput { name: String },

    /// A required input tensor was not supplied at execution time.
    #[error(
        "missing execution input {name}: supply a tensor with this name when executing the graph"
    )]
    MissingExecutionInput { name: String },

    /// No kernel implementation is available for an operation.
    #[error(
        "kernel unavailable for operation {op}: no eligible implementation is linked into this build"
    )]
    KernelUnavailable { op: String },

    /// A model or workspace does not fit in the available memory.
    #[error("insufficient memory: need {required} bytes, {available} available")]
    InsufficientMemory { required: u64, available: u64 },

    /// A kernel or execution step failed.
    #[error("execution failed at {op}: {reason}")]
    ExecutionFailed { op: String, reason: String },

    /// A tensor or memory operation failed (wrapped message only;
    /// the source error's display text, no addresses).
    #[error("tensor error: {reason}")]
    Tensor { reason: String },

    /// Execution was cancelled.
    #[error("execution cancelled")]
    Cancelled,
}

/// Errors from a single inference session (spec §3:
/// `Session::prefill_tokens` / `generate` return this type).
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum InferenceError {
    /// The underlying engine reported an error.
    #[error(transparent)]
    Engine(#[from] EngineError),

    /// Caller-supplied input is invalid (bad token ids, wrong
    /// length, empty prompt where one is required).
    #[error("invalid inference input: {reason}")]
    InvalidInput { reason: String },

    /// The session is closed (dropped or reset mid-call).
    #[error("session is closed: create a new session before running inference")]
    SessionClosed,

    /// A computation produced a non-finite or otherwise invalid
    /// numerical result.
    #[error("numerical failure at {op}: {reason}")]
    NumericalFailure { op: String, reason: String },

    /// Execution was cancelled.
    #[error("inference cancelled")]
    Cancelled,
}

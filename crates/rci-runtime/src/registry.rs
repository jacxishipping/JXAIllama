//! Operator registry for `rci-runtime`.
//!
//! M1, slice 1. The registry answers "which operation is this,
//! and what does it take?" — it is a catalogue, not an
//! executor. Built-in operators map one-to-one to scalar
//! `rci-kernels` functions; custom operators can be registered
//! for later slices, but registration of an operator does not
//! make it executable — the executor only runs operators it
//! knows how to execute, and returns
//! [`EngineError::KernelUnavailable`] otherwise.

use std::collections::BTreeMap;

use rci_core::EngineError;

use crate::graph::OpKind;

/// What an operator takes and what it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpSpec {
    /// Registry name, e.g. `"gemm"`.
    pub name: String,
    /// The operation kind.
    pub op: OpKind,
    /// Minimum number of inputs.
    pub min_inputs: usize,
    /// Maximum number of inputs.
    pub max_inputs: usize,
    /// Human-readable description.
    pub description: String,
}

impl OpSpec {
    /// Create a spec.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        op: OpKind,
        min_inputs: usize,
        max_inputs: usize,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            op,
            min_inputs,
            max_inputs,
            description: description.into(),
        }
    }
}

/// The operator registry.
#[derive(Clone, Debug, Default)]
pub struct OperatorRegistry {
    ops: BTreeMap<String, OpSpec>,
}

impl OperatorRegistry {
    /// Registry with every built-in operator.
    #[must_use]
    pub fn builtin() -> Self {
        let mut registry = Self::default();
        for (op, min, max, description) in [
            (OpKind::Add, 2, 2, "elementwise add of two F32 tensors"),
            (OpKind::Mul, 2, 2, "elementwise multiply of two F32 tensors"),
            (OpKind::Scale, 1, 1, "scale an F32 tensor by a scalar"),
            (
                OpKind::Sigmoid,
                1,
                1,
                "sigmoid of an F32 tensor, elementwise",
            ),
            (OpKind::Silu, 1, 1, "SiLU of an F32 tensor, elementwise"),
            (
                OpKind::Dot,
                2,
                2,
                "dot product of two rank-1 F32 tensors, result shape [1]",
            ),
            (
                OpKind::Gemm,
                2,
                2,
                "matrix product C = alpha*A*B + beta*C, F32, row-major",
            ),
            (
                OpKind::Gemv,
                2,
                2,
                "matrix-vector product y = alpha*A*x + beta*y, F32",
            ),
            (
                OpKind::RmsNorm,
                1,
                2,
                "RMSNorm over the last dimension, optional per-column weight",
            ),
        ] {
            let spec = OpSpec::new(op.name(), op, min, max, description);
            // Built-in names are unique by construction.
            let _ = registry.register(spec);
        }
        registry
    }

    /// Look an operator up by name.
    ///
    /// # Errors
    ///
    /// [`EngineError::UnknownOperator`] when the name is not
    /// registered.
    pub fn lookup(&self, name: &str) -> Result<&OpSpec, EngineError> {
        self.ops
            .get(name)
            .ok_or_else(|| EngineError::UnknownOperator {
                name: name.to_string(),
            })
    }

    /// Whether an operator is registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.ops.contains_key(name)
    }

    /// Registered operator names, in alphabetical order.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.ops.keys().map(String::as_str).collect()
    }

    /// Register an operator spec.
    ///
    /// # Errors
    ///
    /// [`EngineError::DuplicateOperator`] when the name is
    /// already registered.
    pub fn register(&mut self, spec: OpSpec) -> Result<(), EngineError> {
        if self.ops.contains_key(&spec.name) {
            return Err(EngineError::DuplicateOperator {
                name: spec.name.clone(),
            });
        }
        self.ops.insert(spec.name.clone(), spec);
        Ok(())
    }
}

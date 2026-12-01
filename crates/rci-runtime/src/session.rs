//! Session lifecycle for `rci-runtime`.
//!
//! M1, slice 5. A [`Session`] is request-owned state: it runs
//! graphs with the scalar executor and keeps the run's output
//! tensors in a [`TensorStore`]. [`Session::reset`] clears
//! that state, and dropping a session releases it — a
//! dropped session's tensors are not reachable afterwards,
//! because the store is the only owner and it is dropped
//! with the session.
//!
//! Determinism: the M1 scalar backend accumulates
//! sequentially, so running the same graph twice on the same
//! inputs gives bitwise-identical outputs. The documented
//! tolerance for comparing graph outputs is
//! [`DETERMINISM_TOLERANCE`] (`1e-5` relative); it is the
//! tolerance future non-sequential backends must meet, not a
//! looseness the scalar path needs.
//!
//! `Session::run_graph` is the M1 stand-in for inference:
//! `prefill_tokens` / `generate` (spec §3) are M2 work and
//! need a real model, which M1 does not load.

use std::collections::HashMap;

use rci_core::{EngineError, InferenceError};
use rci_tensor::{Tensor, TensorStore};

use crate::executor::Executor;
use crate::graph::Graph;

/// Relative tolerance for comparing graph outputs. The scalar
/// path is exact; this is the documented bound for future
/// backends.
pub const DETERMINISM_TOLERANCE: f32 = 1e-5;

/// Request-owned session: an executor plus the output store
/// of the most recent run.
#[derive(Debug)]
pub struct Session {
    executor: Executor,
    store: TensorStore,
    runs: usize,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    /// A new session with the built-in operator registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            executor: Executor::new(),
            store: TensorStore::new(),
            runs: 0,
        }
    }

    /// A new session with a custom executor.
    #[must_use]
    pub fn with_executor(executor: Executor) -> Self {
        Self {
            executor,
            store: TensorStore::new(),
            runs: 0,
        }
    }

    /// Run a graph, storing its outputs in this session.
    /// Previous outputs are cleared first, so a run never
    /// accumulates tensors from earlier runs.
    ///
    /// # Errors
    ///
    /// [`InferenceError::Engine`] on any graph, execution, or
    /// storage failure.
    pub fn run_graph(
        &mut self,
        graph: &Graph,
        inputs: &HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>, InferenceError> {
        let outputs = self.executor.execute(graph, inputs)?;
        self.store.clear();
        for (name, tensor) in &outputs {
            self.store
                .insert(name.clone(), tensor.clone())
                .map_err(|e| {
                    InferenceError::Engine(EngineError::Tensor {
                        reason: e.to_string(),
                    })
                })?;
        }
        self.runs += 1;
        Ok(outputs)
    }

    /// Clear all request-owned state: stored outputs are
    /// dropped and the run count resets to zero. A session
    /// can be reused after a reset.
    pub fn reset(&mut self) {
        self.store.clear();
        self.runs = 0;
    }

    /// Number of graphs run since creation or the last reset.
    #[must_use]
    pub fn runs(&self) -> usize {
        self.runs
    }

    /// Names of the tensors stored from the most recent run.
    #[must_use]
    pub fn stored_names(&self) -> Vec<String> {
        self.store.names()
    }

    /// Whether the session currently stores no tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// A stored output tensor, or `None`.
    #[must_use]
    pub fn stored_tensor(&self, name: &str) -> Option<&Tensor> {
        self.store.get(name)
    }
}

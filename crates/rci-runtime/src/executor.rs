//! Scalar graph executor for `rci-runtime`.
//!
//! M1, slice 1. The [`Executor`] runs a validated [`Graph`]
//! with the scalar `rci-kernels` backend, in deterministic
//! topological order. Accumulation is sequential (the scalar
//! kernels accumulate in index order), so running the same
//! graph twice on the same inputs gives bitwise-identical
//! outputs. The executor records which backend ran each node:
//! in M1 that is always `scalar` — never claim a SIMD kernel
//! ran unless runtime dispatch confirms it (M3).

use std::collections::HashMap;

use rci_core::EngineError;
use rci_kernels::{
    GemmDims, add, dot, gemm, gemv, mul, rmsnorm, rmsnorm_rows, scale, sigmoid, silu,
};
use rci_tensor::{Tensor, TensorDesc};

use crate::graph::{Graph, OpKind};
use crate::registry::OperatorRegistry;

/// Which backend executed a node. M1 has one variant; M3 adds
/// the optimized backends as they land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutedBackend {
    Scalar,
}

impl ExecutedBackend {
    /// Human-readable name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
        }
    }
}

/// Executes validated graphs with the scalar backend.
#[derive(Clone, Debug)]
pub struct Executor {
    registry: OperatorRegistry,
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}

impl Executor {
    /// An executor with the built-in operator registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            registry: OperatorRegistry::builtin(),
        }
    }

    /// An executor with a custom registry.
    #[must_use]
    pub fn with_registry(registry: OperatorRegistry) -> Self {
        Self { registry }
    }

    /// The registry this executor consults.
    #[must_use]
    pub fn registry(&self) -> &OperatorRegistry {
        &self.registry
    }

    /// Execute a graph.
    ///
    /// `inputs` must contain every declared graph input, with
    /// the declared shape and dtype. The returned map contains
    /// every declared graph output.
    ///
    /// # Errors
    ///
    /// [`EngineError::MissingExecutionInput`],
    /// [`EngineError::InvalidShape`],
    /// [`EngineError::DTypeMismatch`], or
    /// [`EngineError::ExecutionFailed`] on any failure.
    /// A failed execution returns no partial outputs.
    pub fn execute(
        &self,
        graph: &Graph,
        inputs: &HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>, EngineError> {
        for input in graph.inputs() {
            let tensor =
                inputs
                    .get(&input.name)
                    .ok_or_else(|| EngineError::MissingExecutionInput {
                        name: input.name.clone(),
                    })?;
            if tensor.desc().dtype != input.desc.dtype {
                return Err(EngineError::DTypeMismatch {
                    tensor: input.name.clone(),
                    expected: format!("{:?}", input.desc.dtype),
                    actual: format!("{:?}", tensor.desc().dtype),
                });
            }
            if tensor.desc().shape.dims() != input.desc.shape.dims() {
                return Err(EngineError::InvalidShape {
                    what: input.name.clone(),
                    shape: tensor.desc().shape.dims().to_vec(),
                    reason: format!("expected shape {:?}", input.desc.shape.dims()),
                });
            }
        }

        let mut values: HashMap<String, Tensor> = inputs.clone();
        for &idx in &graph.topological_order()? {
            let node = &graph.nodes()[idx];
            // The registry is consulted for every node, so an
            // operator removed from the registry fails here
            // with UnknownOperator instead of silently running.
            let _spec = self.registry.lookup(node.op.name())?;
            let out_desc = graph
                .output_desc(&node.output)
                .expect("validated graph infers every output")
                .clone();
            let out = self.execute_node(node, &values, &out_desc)?;
            values.insert(node.output.clone(), out);
        }

        let mut outputs = HashMap::new();
        for name in graph.outputs() {
            let tensor = values
                .get(name)
                .ok_or_else(|| EngineError::MissingOutput { name: name.clone() })?;
            outputs.insert(name.clone(), tensor.clone());
        }
        Ok(outputs)
    }

    fn execute_node(
        &self,
        node: &crate::graph::Node,
        values: &HashMap<String, Tensor>,
        out_desc: &TensorDesc,
    ) -> Result<Tensor, EngineError> {
        let input = |name: &str| -> Result<Vec<f32>, EngineError> {
            let tensor = values.get(name).ok_or_else(|| EngineError::MissingInput {
                tensor: name.to_string(),
                node: node.name.clone(),
            })?;
            f32_values(tensor, name)
        };
        // Gather all inputs first (cloned), so the output
        // tensor can be borrowed mutably afterwards without
        // aliasing the input map.
        let first = input(&node.inputs[0])?;
        let second = if node.inputs.len() > 1 {
            Some(input(&node.inputs[1])?)
        } else {
            None
        };
        let mut out = Tensor::zeros(out_desc.clone()).map_err(|e| EngineError::Tensor {
            reason: e.to_string(),
        })?;
        let mut view = out.view_mut();
        let out_slice = view.as_f32_mut_slice().ok_or_else(|| EngineError::Tensor {
            reason: format!("output {} is not a contiguous F32 tensor", node.output),
        })?;
        match node.op {
            OpKind::Add => {
                let b = second.ok_or_else(|| missing_second(node))?;
                add(&first, &b, out_slice).map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::Mul => {
                let b = second.ok_or_else(|| missing_second(node))?;
                mul(&first, &b, out_slice).map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::Scale => {
                scale(&first, node.params.scale, out_slice).map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::Sigmoid => {
                sigmoid(&first, out_slice).map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::Silu => {
                silu(&first, out_slice).map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::Dot => {
                let b = second.ok_or_else(|| missing_second(node))?;
                let value = dot(&first, &b).map_err(|e| kernel_failed(node, e))?;
                out_slice[0] = value;
            }
            OpKind::Gemm => {
                let b = second.ok_or_else(|| missing_second(node))?;
                let dims = out_desc.shape.dims();
                let (m, n) = (dims[0], dims[1]);
                let k = values[&node.inputs[0]].desc().shape.dims()[1];
                gemm(
                    GemmDims { m, n, k },
                    &first,
                    &b,
                    out_slice,
                    node.params.alpha,
                    node.params.beta,
                )
                .map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::Gemv => {
                let x = second.ok_or_else(|| missing_second(node))?;
                let m = out_desc.shape.dims()[0];
                let n = values[&node.inputs[0]].desc().shape.dims()[1];
                gemv(
                    m,
                    n,
                    &first,
                    &x,
                    out_slice,
                    node.params.alpha,
                    node.params.beta,
                )
                .map_err(|e| kernel_failed(node, e))?;
            }
            OpKind::RmsNorm => {
                let dims = out_desc.shape.dims();
                if dims.len() == 2 {
                    let (rows, cols) = (dims[0], dims[1]);
                    rmsnorm_rows(
                        &first,
                        rows,
                        cols,
                        second.as_deref(),
                        node.params.eps,
                        out_slice,
                    )
                    .map_err(|e| kernel_failed(node, e))?;
                } else {
                    rmsnorm(&first, second.as_deref(), node.params.eps, out_slice)
                        .map_err(|e| kernel_failed(node, e))?;
                }
            }
        }
        Ok(out)
    }
}

fn f32_values(tensor: &Tensor, what: &str) -> Result<Vec<f32>, EngineError> {
    tensor
        .view()
        .as_f32_slice()
        .map(<[f32]>::to_vec)
        .ok_or_else(|| EngineError::Tensor {
            reason: format!("tensor {what} is not a contiguous F32 tensor"),
        })
}

fn missing_second(node: &crate::graph::Node) -> EngineError {
    EngineError::InvalidShape {
        what: node.name.clone(),
        shape: vec![node.inputs.len()],
        reason: format!("operator {} needs a second input", node.op.name()),
    }
}

fn kernel_failed(node: &crate::graph::Node, err: rci_kernels::KernelError) -> EngineError {
    EngineError::ExecutionFailed {
        op: format!("{} ({})", node.op.name(), node.name),
        reason: err.to_string(),
    }
}

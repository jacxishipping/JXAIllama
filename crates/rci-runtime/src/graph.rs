//! Execution graph representation for `rci-runtime`.
//!
//! M1, slice 1. A [`Graph`] is a named-tensor DAG: graph inputs,
//! nodes that each produce one named tensor, and declared
//! outputs. Construction goes through [`GraphBuilder`], which
//! validates the graph completely — unknown inputs, duplicate
//! names, cycles, and shape/dtype mismatches are all rejected
//! at build time, never at execution time. Execution order is
//! the deterministic topological order (Kahn's algorithm,
//! scanning nodes in insertion order).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rci_core::EngineError;
use rci_tensor::{DType, TensorDesc, TensorShape};
use serde::{Deserialize, Serialize};

/// An operation a graph node can perform.
///
/// Every variant maps to a scalar `rci-kernels` function in
/// M1. No SIMD kernel is invented here; the registry records
/// which backend actually ran (see `executor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    Add,
    Mul,
    Scale,
    Sigmoid,
    Silu,
    Dot,
    Gemm,
    Gemv,
    RmsNorm,
}

impl OpKind {
    /// All operations, in a stable order.
    pub const ALL: [Self; 9] = [
        Self::Add,
        Self::Mul,
        Self::Scale,
        Self::Sigmoid,
        Self::Silu,
        Self::Dot,
        Self::Gemm,
        Self::Gemv,
        Self::RmsNorm,
    ];

    /// Human-readable name, used by the registry and in errors.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Scale => "scale",
            Self::Sigmoid => "sigmoid",
            Self::Silu => "silu",
            Self::Dot => "dot",
            Self::Gemm => "gemm",
            Self::Gemv => "gemv",
            Self::RmsNorm => "rmsnorm",
        }
    }

    /// Look an operation up by name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }
}

/// Scalar parameters for a node. Only the fields the node's
/// operation uses are read; the rest keep their defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpParams {
    /// Multiplier for `Scale`.
    pub scale: f32,
    /// Epsilon for `RmsNorm`.
    pub eps: f32,
    /// `alpha` for `Gemm` / `Gemv` (`C = alpha*A*B + beta*C`).
    pub alpha: f32,
    /// `beta` for `Gemm` / `Gemv`.
    pub beta: f32,
}

impl Default for OpParams {
    fn default() -> Self {
        Self {
            scale: 1.0,
            eps: 1e-6,
            alpha: 1.0,
            beta: 0.0,
        }
    }
}

/// One node: one operation producing one named tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub op: OpKind,
    pub inputs: Vec<String>,
    pub output: String,
    pub params: OpParams,
}

impl Node {
    /// Create a node.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        op: OpKind,
        inputs: Vec<String>,
        output: impl Into<String>,
        params: OpParams,
    ) -> Self {
        Self {
            name: name.into(),
            op,
            inputs,
            output: output.into(),
            params,
        }
    }
}

/// A declared graph input: a name and its descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphInput {
    pub name: String,
    pub desc: TensorDesc,
}

/// A validated execution graph.
#[derive(Clone, Debug)]
pub struct Graph {
    inputs: Vec<GraphInput>,
    nodes: Vec<Node>,
    outputs: Vec<String>,
    /// Inferred descriptor for every node output, keyed by
    /// tensor name.
    inferred: BTreeMap<String, TensorDesc>,
}

impl Graph {
    /// Declared inputs, in declaration order.
    #[must_use]
    pub fn inputs(&self) -> &[GraphInput] {
        &self.inputs
    }

    /// Nodes, in declaration order (not execution order — use
    /// [`Graph::topological_order`] for that).
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Declared outputs.
    #[must_use]
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    /// Descriptor of a graph input, or `None`.
    #[must_use]
    pub fn input_desc(&self, name: &str) -> Option<&TensorDesc> {
        self.inputs.iter().find(|i| i.name == name).map(|i| &i.desc)
    }

    /// Inferred descriptor of a node output, or `None`.
    #[must_use]
    pub fn output_desc(&self, name: &str) -> Option<&TensorDesc> {
        self.inferred.get(name)
    }

    /// Descriptor of any tensor the graph knows: an input or a
    /// node output.
    #[must_use]
    pub fn tensor_desc(&self, name: &str) -> Option<&TensorDesc> {
        self.input_desc(name).or_else(|| self.output_desc(name))
    }

    /// Deterministic execution order: node indices in
    /// topological order, ties broken by declaration order.
    ///
    /// # Errors
    ///
    /// [`EngineError::GraphCycle`] when the graph has a cycle
    /// (a validated graph cannot, but the check is kept so a
    /// hand-built graph is never trusted blindly).
    pub fn topological_order(&self) -> Result<Vec<usize>, EngineError> {
        let mut produced: BTreeSet<&str> = self.inputs.iter().map(|i| i.name.as_str()).collect();
        let mut remaining: Vec<usize> = (0..self.nodes.len()).collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while !remaining.is_empty() {
            let mut progress = false;
            let mut next_remaining = Vec::with_capacity(remaining.len());
            for &idx in &remaining {
                let node = &self.nodes[idx];
                if node.inputs.iter().all(|t| produced.contains(t.as_str())) {
                    order.push(idx);
                    produced.insert(node.output.as_str());
                    progress = true;
                } else {
                    next_remaining.push(idx);
                }
            }
            if !progress {
                let nodes = next_remaining
                    .iter()
                    .map(|&i| self.nodes[i].name.clone())
                    .collect();
                return Err(EngineError::GraphCycle { nodes });
            }
            remaining = next_remaining;
        }
        Ok(order)
    }
}

/// Builder for a [`Graph`]. Validation happens in [`GraphBuilder::build`].
#[derive(Clone, Debug, Default)]
pub struct GraphBuilder {
    inputs: Vec<GraphInput>,
    nodes: Vec<Node>,
    outputs: Vec<String>,
}

impl GraphBuilder {
    /// An empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare a graph input.
    #[must_use]
    pub fn input(mut self, name: impl Into<String>, desc: TensorDesc) -> Self {
        self.inputs.push(GraphInput {
            name: name.into(),
            desc,
        });
        self
    }

    /// Add a node.
    #[must_use]
    pub fn node(mut self, node: Node) -> Self {
        self.nodes.push(node);
        self
    }

    /// Declare a graph output.
    #[must_use]
    pub fn output(mut self, name: impl Into<String>) -> Self {
        self.outputs.push(name.into());
        self
    }

    /// Validate and build the graph.
    ///
    /// # Errors
    ///
    /// [`EngineError::DuplicateTensor`], [`EngineError::MissingInput`],
    /// [`EngineError::MissingOutput`], [`EngineError::GraphCycle`],
    /// [`EngineError::InvalidShape`], [`EngineError::DTypeMismatch`],
    /// or [`EngineError::UnsupportedTensorType`] on any validation
    /// failure.
    pub fn build(self) -> Result<Graph, EngineError> {
        if self.outputs.is_empty() {
            return Err(EngineError::InvalidConfig {
                reason: "graph must declare at least one output".to_string(),
            });
        }
        let mut defined: BTreeSet<&str> = BTreeSet::new();
        for input in &self.inputs {
            if !defined.insert(input.name.as_str()) {
                return Err(EngineError::DuplicateTensor {
                    name: input.name.clone(),
                });
            }
        }
        for node in &self.nodes {
            if !defined.insert(node.output.as_str()) {
                return Err(EngineError::DuplicateTensor {
                    name: node.output.clone(),
                });
            }
        }
        // Every node input must be defined somewhere.
        for node in &self.nodes {
            for input in &node.inputs {
                if !defined.contains(input.as_str()) {
                    return Err(EngineError::MissingInput {
                        tensor: input.clone(),
                        node: node.name.clone(),
                    });
                }
            }
        }
        for output in &self.outputs {
            if !defined.contains(output.as_str()) {
                return Err(EngineError::MissingOutput {
                    name: output.clone(),
                });
            }
        }
        // Topological order (also detects cycles) and shape
        // inference, in execution order.
        let graph = Graph {
            inputs: self.inputs,
            nodes: self.nodes,
            outputs: self.outputs,
            inferred: BTreeMap::new(),
        };
        let order = graph.topological_order()?;
        let mut inferred: BTreeMap<String, TensorDesc> = BTreeMap::new();
        for &idx in &order {
            let node = &graph.nodes[idx];
            let input_descs: Vec<&TensorDesc> = node
                .inputs
                .iter()
                .map(|name| {
                    graph
                        .input_desc(name)
                        .or_else(|| inferred.get(name))
                        .expect("topological order guarantees inputs are inferred")
                })
                .collect();
            let out = infer_output_desc(node.op, &input_descs, &node.params, &node.name)?;
            inferred.insert(node.output.clone(), out);
        }
        Ok(Graph { inferred, ..graph })
    }
}

fn require_f32(desc: &TensorDesc, what: &str) -> Result<(), EngineError> {
    if desc.dtype != DType::F32 {
        return Err(EngineError::UnsupportedTensorType {
            dtype: format!("{:?}", desc.dtype),
            what: what.to_string(),
            detail: "only F32 is supported by the scalar backend in M1".to_string(),
        });
    }
    if !desc.is_contiguous() {
        return Err(EngineError::InvalidShape {
            what: what.to_string(),
            shape: desc.shape.dims().to_vec(),
            reason: "tensor must be contiguous".to_string(),
        });
    }
    Ok(())
}

fn same_shape(a: &TensorDesc, b: &TensorDesc, what: &str) -> Result<(), EngineError> {
    if a.shape.dims() != b.shape.dims() {
        return Err(EngineError::InvalidShape {
            what: what.to_string(),
            shape: b.shape.dims().to_vec(),
            reason: format!(
                "expected shape {:?}, got {:?}",
                a.shape.dims(),
                b.shape.dims()
            ),
        });
    }
    Ok(())
}

/// Infer the output descriptor of one operation from its inputs.
///
/// This is the graph-level contract each op must satisfy; the
/// executor re-checks the same rules against real tensors.
///
/// # Errors
///
/// Shape, dtype, or arity errors as [`EngineError`].
pub fn infer_output_desc(
    op: OpKind,
    inputs: &[&TensorDesc],
    params: &OpParams,
    node_name: &str,
) -> Result<TensorDesc, EngineError> {
    let _ = params;
    let arity = |expected: usize| -> Result<(), EngineError> {
        if inputs.len() != expected {
            return Err(EngineError::InvalidShape {
                what: node_name.to_string(),
                shape: vec![inputs.len()],
                reason: format!(
                    "operator {} takes {expected} input(s), got {}",
                    op.name(),
                    inputs.len()
                ),
            });
        }
        Ok(())
    };
    match op {
        OpKind::Add | OpKind::Mul => {
            arity(2)?;
            require_f32(inputs[0], node_name)?;
            require_f32(inputs[1], node_name)?;
            same_shape(inputs[0], inputs[1], node_name)?;
            Ok(inputs[0].clone())
        }
        OpKind::Scale | OpKind::Sigmoid | OpKind::Silu => {
            arity(1)?;
            require_f32(inputs[0], node_name)?;
            Ok(inputs[0].clone())
        }
        OpKind::Dot => {
            arity(2)?;
            require_f32(inputs[0], node_name)?;
            require_f32(inputs[1], node_name)?;
            let a = inputs[0].shape.dims();
            let b = inputs[1].shape.dims();
            if a.len() != 1 || b.len() != 1 || a[0] != b[0] {
                return Err(EngineError::InvalidShape {
                    what: node_name.to_string(),
                    shape: b.to_vec(),
                    reason: format!(
                        "dot needs two rank-1 tensors of the same length, got {a:?} and {b:?}"
                    ),
                });
            }
            TensorDesc::contiguous(
                DType::F32,
                TensorShape::new(vec![1]).map_err(|e| EngineError::Tensor {
                    reason: e.to_string(),
                })?,
                inputs[0].alignment,
            )
            .map_err(|e| EngineError::Tensor {
                reason: e.to_string(),
            })
        }
        OpKind::Gemm => {
            arity(2)?;
            require_f32(inputs[0], node_name)?;
            require_f32(inputs[1], node_name)?;
            let a = inputs[0].shape.dims();
            let b = inputs[1].shape.dims();
            if a.len() != 2 || b.len() != 2 || a[1] != b[0] {
                return Err(EngineError::InvalidShape {
                    what: node_name.to_string(),
                    shape: b.to_vec(),
                    reason: format!("gemm needs A [m, k] and B [k, n], got {a:?} and {b:?}"),
                });
            }
            let shape = TensorShape::new(vec![a[0], b[1]]).map_err(|e| EngineError::Tensor {
                reason: e.to_string(),
            })?;
            TensorDesc::contiguous(DType::F32, shape, inputs[0].alignment).map_err(|e| {
                EngineError::Tensor {
                    reason: e.to_string(),
                }
            })
        }
        OpKind::Gemv => {
            arity(2)?;
            require_f32(inputs[0], node_name)?;
            require_f32(inputs[1], node_name)?;
            let a = inputs[0].shape.dims();
            let x = inputs[1].shape.dims();
            if a.len() != 2 || x.len() != 1 || a[1] != x[0] {
                return Err(EngineError::InvalidShape {
                    what: node_name.to_string(),
                    shape: x.to_vec(),
                    reason: format!("gemv needs A [m, n] and x [n], got {a:?} and {x:?}"),
                });
            }
            let shape = TensorShape::new(vec![a[0]]).map_err(|e| EngineError::Tensor {
                reason: e.to_string(),
            })?;
            TensorDesc::contiguous(DType::F32, shape, inputs[0].alignment).map_err(|e| {
                EngineError::Tensor {
                    reason: e.to_string(),
                }
            })
        }
        OpKind::RmsNorm => {
            if inputs.is_empty() || inputs.len() > 2 {
                return Err(EngineError::InvalidShape {
                    what: node_name.to_string(),
                    shape: vec![inputs.len()],
                    reason: "rmsnorm takes 1 input, or 2 with a weight".to_string(),
                });
            }
            require_f32(inputs[0], node_name)?;
            let dims = inputs[0].shape.dims();
            if dims.len() != 1 && dims.len() != 2 {
                return Err(EngineError::InvalidShape {
                    what: node_name.to_string(),
                    shape: dims.to_vec(),
                    reason: "rmsnorm needs a rank-1 or rank-2 input".to_string(),
                });
            }
            if inputs.len() == 2 {
                require_f32(inputs[1], node_name)?;
                let w = inputs[1];
                let last = dims[dims.len() - 1];
                if w.num_elements() != Some(last) {
                    return Err(EngineError::InvalidShape {
                        what: node_name.to_string(),
                        shape: w.shape.dims().to_vec(),
                        reason: format!(
                            "rmsnorm weight must have {last} elements (the last dimension), got {:?}",
                            w.shape.dims()
                        ),
                    });
                }
            }
            Ok(inputs[0].clone())
        }
    }
}

/// Build a graph input / tensor descriptor map for tests and
/// callers that need a quick F32 descriptor.
#[must_use]
pub fn f32_desc(shape: &[usize]) -> TensorDesc {
    TensorDesc::contiguous(
        DType::F32,
        TensorShape::new(shape.to_vec()).expect("test shape is valid"),
        64,
    )
    .expect("test descriptor is valid")
}

/// All tensors a graph knows, by name — used by the planner in
/// slice 2. Kept here so the planner and the executor agree on
/// the tensor inventory.
#[must_use]
pub fn tensor_inventory(graph: &Graph) -> HashMap<String, TensorDesc> {
    let mut map = HashMap::new();
    for input in graph.inputs() {
        map.insert(input.name.clone(), input.desc.clone());
    }
    for (name, desc) in graph.nodes().iter().map(|n| {
        (
            n.output.clone(),
            graph
                .output_desc(&n.output)
                .expect("validated graph infers every output"),
        )
    }) {
        map.insert(name, desc.clone());
    }
    map
}

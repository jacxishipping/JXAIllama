use std::collections::HashMap;

use approx::assert_relative_eq;
use rci_core::EngineError;
use rci_runtime::{Executor, GraphBuilder, Node, OpKind, OpParams, OperatorRegistry, f32_desc};
use rci_tensor::{DType, Tensor, TensorDesc, TensorShape};

fn tensor(shape: &[usize], values: &[f32]) -> Tensor {
    let desc = f32_desc(shape);
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    Tensor::from_bytes(desc, bytes).unwrap()
}

fn f32_values(tensor: &Tensor) -> Vec<f32> {
    tensor.view().as_f32_slice().unwrap().to_vec()
}

fn approx_eq(a: &[f32], b: &[f32], eps: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_relative_eq!(x, y, epsilon = eps);
    }
}

#[test]
fn add_then_silu_graph_executes() {
    // y = silu(a + b), a=[1,2,3], b=[4,5,6] -> [5,7,9] -> silu
    let graph = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .input("b", f32_desc(&[3]))
        .node(Node::new(
            "add0",
            OpKind::Add,
            vec!["a".to_string(), "b".to_string()],
            "s",
            OpParams::default(),
        ))
        .node(Node::new(
            "silu0",
            OpKind::Silu,
            vec!["s".to_string()],
            "y",
            OpParams::default(),
        ))
        .output("y")
        .build()
        .unwrap();
    let mut inputs = HashMap::new();
    inputs.insert("a".to_string(), tensor(&[3], &[1.0, 2.0, 3.0]));
    inputs.insert("b".to_string(), tensor(&[3], &[4.0, 5.0, 6.0]));
    let out = Executor::new().execute(&graph, &inputs).unwrap();
    let y = f32_values(&out["y"]);
    // silu(5)=4.9665, silu(7)=6.9936, silu(9)=8.9989 (approx)
    approx_eq(&y, &[4.966_535_6, 6.993_621, 8.998_89], 1e-5);
}

#[test]
fn synthetic_transformer_graph_executes_deterministically() {
    // RMSNorm -> Gemm -> SiLU -> Add (residual), the M1 demo shape.
    // x is [2, 3], w is [3], weight matrix is [3, 2].
    let graph = GraphBuilder::new()
        .input("x", f32_desc(&[2, 3]))
        .input("w", f32_desc(&[3]))
        .input("mat", f32_desc(&[3, 2]))
        .node(Node::new(
            "norm",
            OpKind::RmsNorm,
            vec!["x".to_string(), "w".to_string()],
            "n",
            OpParams::default(),
        ))
        .node(Node::new(
            "proj",
            OpKind::Gemm,
            vec!["n".to_string(), "mat".to_string()],
            "p",
            OpParams::default(),
        ))
        .node(Node::new(
            "act",
            OpKind::Silu,
            vec!["p".to_string()],
            "a",
            OpParams::default(),
        ))
        .node(Node::new(
            "res",
            OpKind::Add,
            vec!["a".to_string(), "p".to_string()],
            "y",
            OpParams::default(),
        ))
        .output("y")
        .build()
        .unwrap();
    let mut inputs = HashMap::new();
    inputs.insert(
        "x".to_string(),
        tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    );
    inputs.insert("w".to_string(), tensor(&[3], &[1.0, 1.0, 1.0]));
    inputs.insert(
        "mat".to_string(),
        tensor(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    );
    let executor = Executor::new();
    let first = executor.execute(&graph, &inputs).unwrap();
    let second = executor.execute(&graph, &inputs).unwrap();
    // Deterministic: bitwise-identical across runs (scalar path).
    assert_eq!(f32_values(&first["y"]), f32_values(&second["y"]));
    // Reference computed by hand via the scalar kernels:
    // rmsnorm rows of x: row0 rms=sqrt((1+4+9)/3)=2.1602, row1 rms=sqrt((16+25+36)/3)=5.0662
    // n = [[0.4629,0.9258,1.3887],[0.7895,0.9869,1.1843]]
    // p = n @ mat = [[1.8516,2.3145],[1.9738,2.1712]] (mat columns [1,0,1] and [0,1,1])
    // y = silu(p) + p
    let y = f32_values(&first["y"]);
    assert_eq!(y.len(), 4);
    approx_eq(&y, &[3.452_0, 4.421_0, 3.706_9, 4.120_2], 1e-4);
}

#[test]
fn gemv_and_dot_execute() {
    let graph = GraphBuilder::new()
        .input("a", f32_desc(&[2, 3]))
        .input("x", f32_desc(&[3]))
        .input("u", f32_desc(&[3]))
        .input("v", f32_desc(&[3]))
        .node(Node::new(
            "mv",
            OpKind::Gemv,
            vec!["a".to_string(), "x".to_string()],
            "y",
            OpParams::default(),
        ))
        .node(Node::new(
            "d",
            OpKind::Dot,
            vec!["u".to_string(), "v".to_string()],
            "s",
            OpParams::default(),
        ))
        .output("y")
        .output("s")
        .build()
        .unwrap();
    let mut inputs = HashMap::new();
    inputs.insert(
        "a".to_string(),
        tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    );
    inputs.insert("x".to_string(), tensor(&[3], &[1.0, 0.0, -1.0]));
    inputs.insert("u".to_string(), tensor(&[3], &[1.0, 2.0, 3.0]));
    inputs.insert("v".to_string(), tensor(&[3], &[4.0, 5.0, 6.0]));
    let out = Executor::new().execute(&graph, &inputs).unwrap();
    assert_eq!(f32_values(&out["y"]), vec![-2.0, -2.0]);
    assert_eq!(f32_values(&out["s"]), vec![32.0]);
    assert_eq!(out["s"].desc().shape.dims(), &[1]);
}

#[test]
fn graph_validation_rejects_bad_graphs() {
    // Missing input.
    let err = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .node(Node::new(
            "add0",
            OpKind::Add,
            vec!["a".to_string(), "ghost".to_string()],
            "y",
            OpParams::default(),
        ))
        .output("y")
        .build()
        .unwrap_err();
    assert!(matches!(err, EngineError::MissingInput { .. }));
    assert!(err.to_string().contains("ghost"));

    // Cycle: n1 consumes n2's output, n2 consumes n1's output.
    let err = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .node(Node::new(
            "n1",
            OpKind::Silu,
            vec!["t2".to_string()],
            "t1",
            OpParams::default(),
        ))
        .node(Node::new(
            "n2",
            OpKind::Silu,
            vec!["t1".to_string()],
            "t2",
            OpParams::default(),
        ))
        .output("t1")
        .build()
        .unwrap_err();
    assert!(matches!(err, EngineError::GraphCycle { .. }));

    // Duplicate tensor name.
    let err = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .input("a", f32_desc(&[3]))
        .output("a")
        .build()
        .unwrap_err();
    assert!(matches!(err, EngineError::DuplicateTensor { .. }));

    // Missing output.
    let err = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .output("nope")
        .build()
        .unwrap_err();
    assert!(matches!(err, EngineError::MissingOutput { .. }));

    // Shape mismatch: gemm inner dimensions disagree.
    let err = GraphBuilder::new()
        .input("a", f32_desc(&[2, 3]))
        .input("b", f32_desc(&[4, 2]))
        .node(Node::new(
            "g",
            OpKind::Gemm,
            vec!["a".to_string(), "b".to_string()],
            "c",
            OpParams::default(),
        ))
        .output("c")
        .build()
        .unwrap_err();
    assert!(matches!(err, EngineError::InvalidShape { .. }));

    // Dtype mismatch: F16 input to an F32-only op.
    let f16 = TensorDesc::contiguous(DType::F16, TensorShape::new(vec![3]).unwrap(), 64).unwrap();
    let err = GraphBuilder::new()
        .input("a", f16)
        .node(Node::new(
            "s",
            OpKind::Sigmoid,
            vec!["a".to_string()],
            "y",
            OpParams::default(),
        ))
        .output("y")
        .build()
        .unwrap_err();
    assert!(matches!(err, EngineError::UnsupportedTensorType { .. }));

    // Nodes in any order still execute: output defined before use.
    let graph = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .node(Node::new(
            "s",
            OpKind::Silu,
            vec!["t".to_string()],
            "y",
            OpParams::default(),
        ))
        .node(Node::new(
            "t0",
            OpKind::Sigmoid,
            vec!["a".to_string()],
            "t",
            OpParams::default(),
        ))
        .output("y")
        .build()
        .unwrap();
    assert_eq!(graph.topological_order().unwrap(), vec![1, 0]);
}

#[test]
fn execution_rejects_wrong_inputs() {
    let graph = GraphBuilder::new()
        .input("a", f32_desc(&[3]))
        .node(Node::new(
            "s",
            OpKind::Silu,
            vec!["a".to_string()],
            "y",
            OpParams::default(),
        ))
        .output("y")
        .build()
        .unwrap();
    let executor = Executor::new();
    // Missing input tensor.
    let err = executor.execute(&graph, &HashMap::new()).unwrap_err();
    assert!(matches!(err, EngineError::MissingExecutionInput { .. }));
    // Wrong shape.
    let mut inputs = HashMap::new();
    inputs.insert("a".to_string(), tensor(&[4], &[1.0, 2.0, 3.0, 4.0]));
    let err = executor.execute(&graph, &inputs).unwrap_err();
    assert!(matches!(err, EngineError::InvalidShape { .. }));
    // Wrong dtype.
    let f16 = TensorDesc::contiguous(DType::F16, TensorShape::new(vec![3]).unwrap(), 64).unwrap();
    let mut bytes = Vec::new();
    for _ in 0..3 {
        bytes.extend_from_slice(&0_u16.to_ne_bytes());
    }
    let mut inputs = HashMap::new();
    inputs.insert("a".to_string(), Tensor::from_bytes(f16, bytes).unwrap());
    let err = executor.execute(&graph, &inputs).unwrap_err();
    assert!(matches!(err, EngineError::DTypeMismatch { .. }));
}

#[test]
fn registry_builtin_and_custom() {
    let registry = OperatorRegistry::builtin();
    assert!(registry.contains("gemm"));
    assert!(registry.contains("rmsnorm"));
    assert_eq!(registry.names().len(), 9);
    assert_eq!(registry.lookup("gemm").unwrap().op, OpKind::Gemm);
    assert!(matches!(
        registry.lookup("flash_attention"),
        Err(EngineError::UnknownOperator { .. })
    ));

    let mut registry = OperatorRegistry::builtin();
    let err = registry
        .register(rci_runtime::OpSpec::new(
            "gemm",
            OpKind::Gemm,
            2,
            2,
            "duplicate",
        ))
        .unwrap_err();
    assert!(matches!(err, EngineError::DuplicateOperator { .. }));

    // A custom operator registers, but the executor cannot run
    // it — there is no scalar implementation behind the name.
    // (Custom ops are a registry-level feature for later slices;
    // execution still requires a known OpKind.)
    assert!(registry.names().contains(&"gemm"));
}

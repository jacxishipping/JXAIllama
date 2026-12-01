use std::collections::HashMap;

use approx::assert_relative_eq;
use rci_core::InferenceError;
use rci_runtime::{
    DETERMINISM_TOLERANCE, Executor, GraphBuilder, Node, OpKind, OpParams, Session, f32_desc,
};
use rci_tensor::Tensor;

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

fn transformer_graph() -> rci_runtime::Graph {
    GraphBuilder::new()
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
        .unwrap()
}

fn transformer_inputs() -> HashMap<String, Tensor> {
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
    inputs
}

#[test]
fn session_runs_synthetic_transformer_deterministically() {
    let graph = transformer_graph();
    let mut session = Session::new();
    let first = session.run_graph(&graph, &transformer_inputs()).unwrap();
    let second = session.run_graph(&graph, &transformer_inputs()).unwrap();
    assert_eq!(session.runs(), 2);
    // Bitwise-identical across runs (scalar path); the
    // documented tolerance is the bound future backends
    // must meet, checked here as well.
    assert_eq!(f32_values(&first["y"]), f32_values(&second["y"]));
    let y = f32_values(&first["y"]);
    for (a, b) in y
        .iter()
        .zip([3.452_048_6, 4.420_964, 3.706_948_3, 4.120_226_4])
    {
        assert_relative_eq!(*a, b, epsilon = DETERMINISM_TOLERANCE);
    }
    // Outputs are stored in the session.
    assert_eq!(session.stored_names(), vec!["y".to_string()]);
    assert!(!session.is_empty());
    assert_eq!(
        f32_values(session.stored_tensor("y").unwrap()),
        f32_values(&first["y"])
    );
}

#[test]
fn session_reset_clears_state_and_allows_reuse() {
    let graph = transformer_graph();
    let mut session = Session::new();
    session.run_graph(&graph, &transformer_inputs()).unwrap();
    assert_eq!(session.runs(), 1);
    assert!(!session.is_empty());
    session.reset();
    assert_eq!(session.runs(), 0);
    assert!(session.is_empty());
    assert!(session.stored_names().is_empty());
    assert!(session.stored_tensor("y").is_none());
    // Reuse after reset works.
    let out = session.run_graph(&graph, &transformer_inputs()).unwrap();
    assert_eq!(session.runs(), 1);
    assert_eq!(f32_values(&out["y"]).len(), 4);
}

#[test]
fn session_does_not_accumulate_across_runs() {
    let graph = transformer_graph();
    let mut session = Session::new();
    for i in 0..100 {
        session.run_graph(&graph, &transformer_inputs()).unwrap();
        // Exactly one stored tensor after every run: outputs
        // replace, never accumulate.
        assert_eq!(session.stored_names().len(), 1, "run {i}");
        assert_eq!(session.runs(), i + 1);
    }
    session.reset();
    assert!(session.is_empty());
}

#[test]
fn session_run_graph_maps_errors_to_inference_error() {
    let graph = transformer_graph();
    let mut session = Session::new();
    let err = session.run_graph(&graph, &HashMap::new()).unwrap_err();
    assert!(matches!(
        err,
        InferenceError::Engine(rci_core::EngineError::MissingExecutionInput { .. })
    ));
    // A failed run stores nothing and does not count as a run.
    assert_eq!(session.runs(), 0);
    assert!(session.is_empty());
}

#[test]
fn session_with_custom_executor() {
    let session = Session::with_executor(Executor::new());
    assert_eq!(session.runs(), 0);
    assert!(session.is_empty());
}

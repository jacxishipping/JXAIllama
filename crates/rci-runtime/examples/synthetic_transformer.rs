//! Synthetic transformer demo for M1.
//!
//! Runs RMSNorm → Gemm → SiLU → Add (residual) twice through
//! a [`Session`] and checks the outputs are identical. This is
//! the M1 exit-criterion demo: a synthetic transformer graph
//! executes correctly and deterministically on the scalar
//! backend. No model is loaded — that is M2 work.
//!
//! Run with: `cargo run -p rci-runtime --example synthetic_transformer`

use std::collections::HashMap;

use rci_core::{Engine, EngineConfig};
use rci_runtime::{ExecutionPlan, GraphBuilder, Node, OpKind, OpParams, Session, f32_desc};
use rci_tensor::Tensor;

fn tensor(shape: &[usize], values: &[f32]) -> Tensor {
    let desc = f32_desc(shape);
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    Tensor::from_bytes(desc, bytes).unwrap()
}

fn main() {
    let engine = Engine::new(EngineConfig::default()).unwrap();
    println!(
        "engine: {} worker thread(s), arch {:?}",
        engine.num_threads(),
        engine.hardware_info().architecture
    );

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

    let plan = ExecutionPlan::build(&graph, 4096, 64).unwrap();
    println!(
        "memory plan: peak {} bytes of 4096 (ranges: {:?})",
        plan.peak_bytes(),
        plan.ranges()
    );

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

    let mut session = Session::new();
    let first = session.run_graph(&graph, &inputs).unwrap();
    let second = session.run_graph(&graph, &inputs).unwrap();
    let y1 = first["y"].view().as_f32_slice().unwrap().to_vec();
    let y2 = second["y"].view().as_f32_slice().unwrap().to_vec();
    assert_eq!(y1, y2, "scalar execution must be deterministic");
    println!(
        "y = {y1:?} (identical on both runs, {} run(s))",
        session.runs()
    );
    session.reset();
    assert!(session.is_empty());
    println!("session reset: stored tensors cleared");
}

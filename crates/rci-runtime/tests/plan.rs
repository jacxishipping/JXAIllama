use std::collections::BTreeMap;

use rci_core::EngineError;
use rci_runtime::{ExecutionPlan, GraphBuilder, Node, OpKind, OpParams};
use rci_tensor::{DType, TensorDesc, TensorShape};

/// F32 descriptor with 16-byte alignment. The synthetic graph
/// uses 16-byte alignment (rather than `f32_desc`'s 64) so the
/// peak-vs-sum assertion below is meaningful: with 64-byte
/// alignment every small tensor would pay up to 63 bytes of
/// padding and the peak would exceed the byte sum on padding
/// alone.
fn desc16(shape: &[usize]) -> TensorDesc {
    TensorDesc::contiguous(DType::F32, TensorShape::new(shape.to_vec()).unwrap(), 16).unwrap()
}

fn synthetic_transformer_graph() -> rci_runtime::Graph {
    // RMSNorm -> Gemm -> SiLU -> Add (residual), the M1 demo
    // shape from crates/rci-runtime/tests/graph.rs.
    // x is [2, 3], w is [3], mat is [3, 2].
    GraphBuilder::new()
        .input("x", desc16(&[2, 3]))
        .input("w", desc16(&[3]))
        .input("mat", desc16(&[3, 2]))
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

/// Expected lifetimes (first_use, last_use) for the synthetic
/// graph. Steps: 0 = inputs available, nodes run at steps 1-4,
/// and the graph output `y` stays live until the final step 4.
fn expected_lifetimes() -> BTreeMap<&'static str, (usize, usize)> {
    BTreeMap::from([
        ("x", (0, 1)),
        ("w", (0, 1)),
        ("mat", (0, 2)),
        ("n", (1, 2)),
        ("p", (2, 4)),
        ("a", (3, 4)),
        ("y", (4, 4)),
    ])
}

#[test]
fn synthetic_transformer_plan_reuses_and_stays_within_capacity() {
    let graph = synthetic_transformer_graph();
    let plan = ExecutionPlan::build(&graph, 1024, 16).unwrap();
    assert_eq!(plan.capacity(), 1024);
    assert_eq!(plan.ranges().len(), 7);

    // Every range is inside the workspace and 16-aligned.
    for (name, range) in plan.ranges() {
        assert_eq!(range.start % 16, 0, "{name} is not 16-aligned");
        assert!(range.end <= 1024, "{name} escapes the workspace");
        assert!(range.start <= range.end);
    }

    // Simultaneously live tensors never share storage.
    let lifetimes = expected_lifetimes();
    let names: Vec<&str> = lifetimes.keys().copied().collect();
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            let (af, al) = lifetimes[a];
            let (bf, bl) = lifetimes[b];
            let lives_overlap = !(al < bf || bl < af);
            if !lives_overlap {
                continue;
            }
            let ra = plan.range(a).unwrap();
            let rb = plan.range(b).unwrap();
            assert!(
                ra.end <= rb.start || rb.end <= ra.start,
                "{a} {ra:?} and {b} {rb:?} are live together but overlap"
            );
        }
    }

    // Reuse happens: `p` is first used after `x` dies, `a`
    // after `mat` dies, `y` after `n` dies. Reuse means the
    // ranges share a start (the same storage); the ends differ
    // because each tensor keeps its own size.
    assert_eq!(
        plan.range("p").unwrap().start,
        plan.range("x").unwrap().start
    );
    assert_eq!(
        plan.range("a").unwrap().start,
        plan.range("mat").unwrap().start
    );
    assert_eq!(
        plan.range("y").unwrap().start,
        plan.range("n").unwrap().start
    );

    // Peak is at most the sum of all tensor bytes:
    // x 24 + w 12 + mat 24 + n 24 + p 16 + a 16 + y 16 = 132.
    let total_bytes: usize = [24, 12, 24, 24, 16, 16, 16].iter().sum();
    assert!(plan.peak_bytes() > 0);
    assert!(plan.peak_bytes() <= total_bytes);
}

#[test]
fn plan_is_deterministic() {
    let graph = synthetic_transformer_graph();
    let first = ExecutionPlan::build(&graph, 1024, 16).unwrap();
    let second = ExecutionPlan::build(&graph, 1024, 16).unwrap();
    assert_eq!(first, second);
}

#[test]
fn plan_over_capacity_is_a_tensor_error() {
    let graph = synthetic_transformer_graph();
    let err = ExecutionPlan::build(&graph, 16, 16).unwrap_err();
    assert!(matches!(err, EngineError::Tensor { .. }));
    assert!(err.to_string().contains("workspace exhausted"));
}

#[test]
fn plan_rejects_workspace_alignment_below_tensor_alignment() {
    let graph = synthetic_transformer_graph();
    // The graph's tensors need 16-byte alignment; an 8-byte
    // workspace cannot provide it.
    let err = ExecutionPlan::build(&graph, 1024, 8).unwrap_err();
    assert!(matches!(err, EngineError::Tensor { .. }));
    assert!(err.to_string().contains("invalid alignment"));
}

#[test]
fn input_only_graph_plans() {
    // A graph with no nodes: the output is an input, live at
    // step 0 only.
    let graph = GraphBuilder::new()
        .input("x", desc16(&[3]))
        .output("x")
        .build()
        .unwrap();
    let plan = ExecutionPlan::build(&graph, 64, 16).unwrap();
    assert_eq!(plan.ranges().len(), 1);
    assert_eq!(plan.range("x").unwrap(), &(0..12));
    assert_eq!(plan.peak_bytes(), 12);
}

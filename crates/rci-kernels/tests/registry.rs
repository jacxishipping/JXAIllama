use rci_kernels::{
    FeatureSet, GemmCall, GemmDims, GemvCall, KernelBackend, KernelCandidate, KernelOp, Registry,
};

fn all_features() -> FeatureSet {
    FeatureSet::new(&[
        "avx",
        "avx2",
        "fma",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512vnni",
        "neon",
        "sve",
        "sve2",
    ])
}

#[test]
fn scalar_is_always_selected_with_no_features() {
    let registry = Registry::default_registry();
    let features = FeatureSet::empty();
    for op in KernelOp::ALL {
        let selected = registry.select_or_scalar(op, &features);
        assert_eq!(selected.backend, KernelBackend::Scalar);
        assert_eq!(selected.priority, 0);
        assert!(selected.available);
        assert!(registry.select(op, &features).is_some());
    }
}

#[test]
fn ineligible_optimized_candidate_is_never_selected() {
    let registry = Registry::default_registry();
    // This machine (in the test) has no features at all.
    let none = FeatureSet::empty();
    assert_eq!(
        registry.select(KernelOp::Gemm, &none).unwrap().name,
        "gemm-scalar"
    );
    // Even with every feature, the optimized candidates are
    // not in this build, so scalar still wins — and the
    // report must say why.
    let all = all_features();
    let selected = registry.select(KernelOp::Gemm, &all).unwrap();
    assert_eq!(selected.name, "gemm-scalar");
    let report = registry.report(&all);
    let gemm_avx2 = report
        .entries
        .iter()
        .find(|e| e.candidate == "gemm-avx2")
        .unwrap();
    assert!(!gemm_avx2.eligible);
    assert_eq!(
        gemm_avx2.reason.as_deref(),
        Some("implementation not in this build")
    );
}

#[test]
fn missing_features_make_a_candidate_ineligible() {
    let mut registry = Registry::default_registry();
    // A real, available AVX2 candidate registered by hand.
    registry.register(KernelCandidate {
        op: KernelOp::Dot,
        name: "dot-avx2-test",
        backend: KernelBackend::Avx2,
        requires: &["avx2", "fma"],
        priority: 10,
        available: true,
    });
    // With avx2 but no fma, it must not be selected.
    let partial = FeatureSet::new(&["avx2"]);
    assert_eq!(
        registry.select(KernelOp::Dot, &partial).unwrap().name,
        "dot-scalar"
    );
    let candidate = registry
        .candidates_for(KernelOp::Dot)
        .into_iter()
        .find(|c| c.name == "dot-avx2-test")
        .unwrap();
    assert_eq!(
        candidate.ineligibility(&partial).as_deref(),
        Some("missing features: fma")
    );
    // With both features, the higher-priority candidate wins.
    let full = FeatureSet::new(&["avx2", "fma"]);
    assert_eq!(
        registry.select(KernelOp::Dot, &full).unwrap().name,
        "dot-avx2-test"
    );
}

#[test]
fn selection_is_deterministic() {
    let registry = Registry::default_registry();
    let features = all_features();
    for op in KernelOp::ALL {
        let first = registry.select_or_scalar(op, &features);
        let second = registry.select_or_scalar(op, &features);
        assert_eq!(first, second);
    }
    // Ties break by registration order: two equal-priority
    // scalar candidates for the same op, the first wins.
    let mut registry = Registry::default_registry();
    registry.register(KernelCandidate {
        op: KernelOp::Dot,
        name: "dot-scalar-duplicate",
        backend: KernelBackend::Scalar,
        requires: &[],
        priority: 0,
        available: true,
    });
    assert_eq!(
        registry
            .select(KernelOp::Dot, &FeatureSet::empty())
            .unwrap()
            .name,
        "dot-scalar"
    );
}

#[test]
fn dispatch_runs_the_scalar_implementation() {
    let registry = Registry::default_registry();
    let features = FeatureSet::empty();
    assert_eq!(
        registry
            .dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &features)
            .unwrap(),
        32.0
    );
    let mut c = [0.0; 4];
    registry
        .gemm(
            GemmCall {
                dims: GemmDims { m: 2, n: 2, k: 3 },
                a: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                b: &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                c: &mut c,
                alpha: 1.0,
                beta: 0.0,
            },
            &features,
        )
        .unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    let mut y = [0.0; 2];
    registry
        .gemv(
            GemvCall {
                m: 2,
                n: 3,
                a: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                x: &[1.0, 0.0, -1.0],
                y: &mut y,
                alpha: 1.0,
                beta: 0.0,
            },
            &features,
        )
        .unwrap();
    assert_eq!(y, [-2.0, -2.0]);
    let mut out = [0.0; 4];
    registry
        .rmsnorm(&[1.0, 2.0, 3.0, 4.0], None, 1e-6, &mut out, &features)
        .unwrap();
    assert!((out[0] - 0.36514835).abs() < 1e-5);
}

#[test]
fn detected_features_select_scalar_on_this_machine() {
    // No optimized kernel is implemented yet — detection must
    // not claim one, whatever the machine offers.
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    for op in KernelOp::ALL {
        assert_eq!(
            registry.select_or_scalar(op, &features).backend,
            KernelBackend::Scalar
        );
    }
    let text = registry.report(&features).to_text();
    assert!(text.contains("gemm: gemm-scalar (Scalar)"));
    // x86-64 only: this machine has AVX2/AVX-512, and the
    // report must still list the AVX-512 descriptor as
    // not selected (implementation not in this build).
    #[cfg(target_arch = "x86_64")]
    {
        assert!(features.has("avx2"));
        assert!(text.contains("gemm-avx512"));
    }
}

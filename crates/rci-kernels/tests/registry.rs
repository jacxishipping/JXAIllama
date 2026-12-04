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
    // With every feature, the AVX-512 GEMM is selected on
    // x86-64 (M3 Slice 5: gemm-avx512, priority 20, outranks
    // gemm-avx2's 10) — and with avx512vl missing it must
    // fall back to gemm-avx2 and the report must say why
    // gemm-avx512 was not selected.
    let all = all_features();
    let selected = registry.select(KernelOp::Gemm, &all).unwrap();
    #[cfg(target_arch = "x86_64")]
    assert_eq!(selected.name, "gemm-avx512");
    // M3 Slice 4: on AArch64 the NEON GEMM is selected
    // instead; elsewhere the scalar GEMM still wins.
    #[cfg(target_arch = "aarch64")]
    assert_eq!(selected.name, "gemm-neon");
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    assert_eq!(selected.name, "gemm-scalar");
    let partial = FeatureSet::new(&["avx2", "fma", "avx512f", "avx512bw"]);
    let report = registry.report(&partial);
    let gemm_avx512 = report
        .entries
        .iter()
        .find(|e| e.candidate == "gemm-avx512")
        .unwrap();
    assert!(!gemm_avx512.eligible);
    // The reason depends on the build: on x86-64 the
    // implementation is in the build but the `avx512vl`
    // feature is missing; off x86-64 the implementation is
    // not in this build at all, which is reported first.
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        gemm_avx512.reason.as_deref(),
        Some("missing features: avx512vl")
    );
    #[cfg(not(target_arch = "x86_64"))]
    assert_eq!(
        gemm_avx512.reason.as_deref(),
        Some("implementation not in this build")
    );
}

#[test]
fn missing_features_make_a_candidate_ineligible() {
    let mut registry = Registry::default_registry();
    // A real, available AVX2 candidate registered by hand.
    // Priority 11 so it outranks the built-in dot-avx2
    // (priority 10) when both are eligible; the point of
    // this test is feature eligibility, not tie-breaking.
    registry.register(KernelCandidate {
        op: KernelOp::Dot,
        name: "dot-avx2-test",
        backend: KernelBackend::Avx2,
        requires: &["avx2", "fma"],
        priority: 11,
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
fn detected_features_select_avx2_on_x86_64() {
    // M3 Slice 2: AVX2 kernels are implemented, so detection
    // must select them on this x86-64 machine — and must
    // never claim one on a machine without the features.
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    #[cfg(target_arch = "x86_64")]
    {
        assert!(features.has("avx2"));
        assert!(features.has("fma"));
        for op in [KernelOp::Dot, KernelOp::Gemv, KernelOp::RmsNorm] {
            assert_eq!(
                registry.select_or_scalar(op, &features).backend,
                KernelBackend::Avx2,
                "op {op:?}"
            );
        }
        // GEMM selects AVX-512 on this machine (priority 20
        // outranks AVX2's 10; M3 Slice 5 wiring).
        assert_eq!(
            registry.select_or_scalar(KernelOp::Gemm, &features).backend,
            KernelBackend::Avx512,
            "op Gemm"
        );
        let text = registry.report(&features).to_text();
        assert!(text.contains("gemm: gemm-avx512 (Avx512)"));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // M3 Slice 4: NEON kernels are implemented, so
        // detection must select them on AArch64 — and must
        // never claim one on a machine without the feature.
        assert!(features.has("neon"));
        for op in [
            KernelOp::Dot,
            KernelOp::Gemv,
            KernelOp::Gemm,
            KernelOp::RmsNorm,
        ] {
            assert_eq!(
                registry.select_or_scalar(op, &features).backend,
                KernelBackend::Neon,
                "op {op:?}"
            );
        }
        let text = registry.report(&features).to_text();
        assert!(text.contains("gemm: gemm-neon (Neon)"));
        // The AVX-512 descriptor is still not implemented,
        // so the report must still list it as not selected.
        assert!(text.contains("gemm-avx512"));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for op in KernelOp::ALL {
            assert_eq!(
                registry.select_or_scalar(op, &features).backend,
                KernelBackend::Scalar
            );
        }
        let text = registry.report(&features).to_text();
        assert!(text.contains("gemm: gemm-scalar (Scalar)"));
    }
}

#[test]
fn quantized_ops_are_registered_with_scalar_and_simd_candidates() {
    // M4 Slice 3: the registry records the dispatch decision
    // for the quantized dot/GEMM in rci-quant.
    let registry = Registry::default_registry();
    assert_eq!(KernelOp::QuantDot.name(), "qdot");
    assert_eq!(KernelOp::QuantGemm.name(), "qgemm");
    for (op, scalar_name, avx2_name, neon_name) in [
        (KernelOp::QuantDot, "qdot-scalar", "qdot-avx2", "qdot-neon"),
        (
            KernelOp::QuantGemm,
            "qgemm-scalar",
            "qgemm-avx2",
            "qgemm-neon",
        ),
    ] {
        // M5 Slice 3: QuantGemm also has an AVX-512 tiled
        // candidate at priority 11, above the AVX2 one.
        if op == KernelOp::QuantGemm {
            let candidate = registry
                .candidates_for(op)
                .into_iter()
                .find(|c| c.name == "qgemm-avx512")
                .expect("qgemm-avx512 candidate missing from the registry");
            assert_eq!(candidate.requires, ["avx512f", "fma"]);
            assert_eq!(candidate.priority, 11);
        }
        // Scalar candidate: always available, selected with
        // no features.
        let selected = registry.select_or_scalar(op, &FeatureSet::empty());
        assert_eq!(selected.backend, KernelBackend::Scalar);
        assert_eq!(selected.name, scalar_name);
        // Both SIMD descriptors are registered with the
        // right requirements and priority.
        for (name, requires) in [(avx2_name, vec!["avx2", "fma"]), (neon_name, vec!["neon"])] {
            let candidate = registry
                .candidates_for(op)
                .into_iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("candidate {name} missing from the registry"));
            assert_eq!(candidate.requires, requires.as_slice());
            assert_eq!(candidate.priority, 10);
        }
    }
    // With all features, the SIMD candidate wins on its home
    // architecture (the other one is not in this build).
    let all = all_features();
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(
            registry.select_or_scalar(KernelOp::QuantDot, &all).name,
            "qdot-avx2"
        );
        assert_eq!(
            registry.select_or_scalar(KernelOp::QuantGemm, &all).name,
            "qgemm-avx512"
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert_eq!(
            registry.select_or_scalar(KernelOp::QuantDot, &all).name,
            "qdot-neon"
        );
        assert_eq!(
            registry.select_or_scalar(KernelOp::QuantGemm, &all).name,
            "qgemm-neon"
        );
    }
}

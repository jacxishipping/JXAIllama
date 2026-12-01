use rci_core::{EngineConfig, EngineError, InferenceError, MAX_THREADS};

#[test]
fn config_defaults_are_valid() {
    let config = EngineConfig::default();
    assert!(config.validate().is_ok());
    assert_eq!(config.num_threads, None);
    assert!(config.allow_mmap);
    assert!(!config.numa_enabled);
    assert!(!config.kernel_autotuning);
    assert_eq!(config.resolved_threads(4), 4);
    assert_eq!(config.resolved_threads(0), 1);
    assert_eq!(
        EngineConfig {
            num_threads: Some(2),
            ..EngineConfig::default()
        }
        .resolved_threads(8),
        2
    );
}

#[test]
fn config_validation_rejects_bad_values() {
    let zero_threads = EngineConfig {
        num_threads: Some(0),
        ..EngineConfig::default()
    };
    assert!(matches!(
        zero_threads.validate(),
        Err(EngineError::InvalidConfig { .. })
    ));
    let too_many = EngineConfig {
        num_threads: Some(MAX_THREADS + 1),
        ..EngineConfig::default()
    };
    assert!(matches!(
        too_many.validate(),
        Err(EngineError::InvalidConfig { .. })
    ));
    let zero_memory = EngineConfig {
        memory_limit_bytes: Some(0),
        ..EngineConfig::default()
    };
    assert!(matches!(
        zero_memory.validate(),
        Err(EngineError::InvalidConfig { .. })
    ));
    // Boundary values are accepted.
    assert!(
        EngineConfig {
            num_threads: Some(MAX_THREADS),
            memory_limit_bytes: Some(1),
            ..EngineConfig::default()
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn error_messages_are_actionable_and_contain_no_addresses() {
    let err = EngineError::UnknownOperator {
        name: "flash_attention".to_string(),
    };
    let text = err.to_string();
    assert!(text.contains("flash_attention"));
    assert!(text.contains("register"));
    assert!(!text.contains("0x"));

    let err = EngineError::GraphCycle {
        nodes: vec!["a".to_string(), "b".to_string()],
    };
    assert!(err.to_string().contains("a"));
    assert!(err.to_string().contains("cycle"));

    let err = EngineError::MissingInput {
        tensor: "x".to_string(),
        node: "add0".to_string(),
    };
    let text = err.to_string();
    assert!(text.contains('x'));
    assert!(text.contains("add0"));
}

#[test]
fn inference_error_wraps_engine_error() {
    let engine_err = EngineError::KernelUnavailable {
        op: "gemm".to_string(),
    };
    let inference: InferenceError = engine_err.clone().into();
    assert_eq!(inference, InferenceError::Engine(engine_err.clone()));
    assert!(inference.to_string().contains("gemm"));

    let invalid = InferenceError::InvalidInput {
        reason: "token id 99999 exceeds vocab size 32000".to_string(),
    };
    assert!(invalid.to_string().contains("99999"));
}

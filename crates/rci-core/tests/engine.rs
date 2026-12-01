use rci_core::{Engine, EngineConfig, EngineError};
use rci_hardware::Architecture;

#[test]
fn engine_new_with_defaults() {
    let engine = Engine::new(EngineConfig::default()).unwrap();
    assert!(engine.num_threads() >= 1);
    assert_eq!(engine.config(), &EngineConfig::default());
    assert_eq!(engine.hardware_info().architecture, Architecture::current());
    // This machine reports logical cores; the pool must match.
    let cores = engine.hardware_info().logical_cores.unwrap_or(1);
    assert_eq!(engine.num_threads(), cores.max(1));
}

#[test]
fn engine_new_with_explicit_threads() {
    let config = EngineConfig {
        num_threads: Some(2),
        ..EngineConfig::default()
    };
    let engine = Engine::new(config).unwrap();
    assert_eq!(engine.num_threads(), 2);
    assert_eq!(engine.worker_pool().num_threads(), 2);
}

#[test]
fn engine_new_rejects_invalid_config() {
    let config = EngineConfig {
        num_threads: Some(0),
        ..EngineConfig::default()
    };
    assert!(matches!(
        Engine::new(config),
        Err(EngineError::InvalidConfig { .. })
    ));
}

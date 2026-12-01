//! Print the kernel-selection report for this machine.
//!
//! Usage: `cargo run -p rci-kernels --example kernel-report`

fn main() {
    let registry = rci_kernels::Registry::default_registry();
    let features = rci_kernels::FeatureSet::detect();
    let report = registry.report(&features);
    print!("{}", report.to_text());
}

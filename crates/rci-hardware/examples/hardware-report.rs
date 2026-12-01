//! Print the hardware report as JSON.
//!
//! Usage: `cargo run -p rci-hardware --example hardware-report`

fn main() {
    match rci_hardware::discover_json() {
        Some(json) => println!("{json}"),
        None => {
            eprintln!("failed to serialize hardware report");
            std::process::exit(1);
        }
    }
}

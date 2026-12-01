//! Report the memory cost of loading a file: its size, the
//! system's available memory, and the admission estimate.
//!
//! Usage: `cargo run -p rci-memory --example memory-report -- <path> [workspace-bytes]`

use std::env;
use std::path::Path;

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: memory-report <path> [workspace-bytes]");
        std::process::exit(2);
    };
    let workspace_bytes: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    match rci_memory::MappedFile::open(Path::new(path)) {
        Ok(mapped) => {
            let model_bytes = mapped.len() as u64;
            let estimate = rci_memory::estimate(
                model_bytes,
                workspace_bytes,
                rci_memory::system_available_bytes(),
            );
            println!("file: {path}");
            println!("file_bytes: {model_bytes}");
            println!("available_bytes: {:?}", estimate.available_bytes);
            println!("required_bytes: {}", estimate.required_bytes);
            println!("margin_bytes: {:?}", estimate.margin_bytes);
            println!("fits: {}", estimate.fits);
            println!(
                "mapped bytes match file: {}",
                mapped.as_bytes().len() as u64 == model_bytes
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

//! Inspect a GGUF model file: header, metadata and tensors.
//!
//! Usage: `cargo run -p rci-gguf --example inspect-model -- <path.gguf>`

use std::env;
use std::path::Path;

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: inspect-model <path.gguf>");
        std::process::exit(2);
    };
    match rci_gguf::parse_file(Path::new(path)) {
        Ok(file) => {
            println!("version: {}", file.version);
            println!("alignment: {}", file.alignment);
            println!("data_start: {}", file.data_start);
            println!("file_length: {}", file.file_length);
            println!("architecture: {:?}", file.architecture());
            println!("metadata ({}):", file.metadata.len());
            for kv in &file.metadata {
                println!("  {} = {:?}", kv.key, kv.value);
            }
            println!("tensors ({}):", file.tensors.len());
            for tensor in &file.tensors {
                let (start, end) = file.tensor_range(tensor);
                println!(
                    "  {} {:?} {:?} offset={} bytes={} file=[{}..{}]",
                    tensor.name,
                    tensor.dtype,
                    tensor.dimensions,
                    tensor.offset,
                    tensor.byte_length,
                    start,
                    end
                );
            }
            if file.trailing_bytes() > 0 {
                println!(
                    "trailing bytes after last tensor: {}",
                    file.trailing_bytes()
                );
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

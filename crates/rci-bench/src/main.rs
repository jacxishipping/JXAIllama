//! `rci-bench` command line: repeatable benchmark runs.
//!
//! Usage:
//!   rci-bench run [--workload all|gemm|gemv|dot|rmsnorm|add|qgemm|qdot|qgemv|prefill] [--warmup N] [--runs N] [--output report.json]
//!   rci-bench env

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "rci-bench", about = "Independent benchmark runner for rci")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the microbenchmarks and write a JSON report.
    Run {
        /// Workload to run, or `all`.
        #[arg(long, default_value = "all")]
        workload: String,
        /// Warm-up runs before timing.
        #[arg(long, default_value_t = 3)]
        warmup: usize,
        /// Measured runs per workload.
        #[arg(long, default_value_t = 10)]
        runs: usize,
        /// Write the JSON report here; without it, print to stdout.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Print the environment metadata that reports carry.
    Env,
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run {
            workload,
            warmup,
            runs,
            output,
        } => {
            let workloads: Vec<String> =
                workload.split(',').map(|w| w.trim().to_string()).collect();
            let options = rci_bench::RunOptions {
                warmup_runs: warmup,
                measured_runs: runs,
                threads: 1,
                workloads,
            };
            let report = rci_bench::run_benchmarks(&options);
            let json = report.to_json().unwrap_or_else(|e| {
                eprintln!("error: could not serialize report: {e}");
                std::process::exit(1);
            });
            match output {
                Some(path) => {
                    if let Err(e) = std::fs::write(&path, &json) {
                        eprintln!("error: could not write {}: {e}", path.display());
                        std::process::exit(1);
                    }
                    eprintln!("wrote {}", path.display());
                }
                None => println!("{json}"),
            }
            if report.workloads.iter().any(|w| w.correctness != "pass") {
                eprintln!("error: a workload failed its correctness check");
                std::process::exit(1);
            }
        }
        Commands::Env => {
            let env = serde_json::json!({
                "engine": rci_bench::engine_info(),
                "environment": rci_bench::environment_info(),
            });
            println!("{}", serde_json::to_string_pretty(&env).unwrap());
        }
    }
}

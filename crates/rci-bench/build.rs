//! Build script for `rci-bench`: capture the compiler, git
//! commit and build flags at build time, so every report
//! records the environment it was measured in.

use std::process::Command;

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn main() {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let compiler = command_output(&rustc, &["--version"]).unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=RCI_RUSTC_VERSION={compiler}");

    let git_commit = command_output("git", &["rev-parse", "HEAD"]);
    println!(
        "cargo:rustc-env=RCI_GIT_COMMIT={}",
        git_commit.as_deref().unwrap_or("unknown")
    );

    for var in ["OPT_LEVEL", "DEBUG", "PROFILE"] {
        let value = std::env::var(var).unwrap_or_else(|_| "unknown".to_string());
        println!("cargo:rustc-env=RCI_BUILD_{var}={value}");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC");
    // The git commit must be re-read when HEAD moves, or
    // the recorded commit goes stale: cargo only re-runs a
    // build script when a declared input changes, and the
    // commit is otherwise invisible to it. These paths are
    // relative to the package directory (crates/rci-bench).
    // A checkout without .git (e.g. a source tarball) has
    // no such files; cargo tolerates the missing paths and
    // the commit stays "unknown", as intended.
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/refs/heads/main");
}

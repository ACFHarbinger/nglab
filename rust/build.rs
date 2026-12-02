//! Build script for the `nglab` crate.
//!
//! Compiles the universal Protobuf schema (`../proto/nglab/v1/*.proto`) into
//! `$OUT_DIR/nglab.v1.rs`, which `src/pb.rs` includes as `nglab::pb`. Parsing is
//! done by the pure-Rust `protox` compiler and code generation by `prost-build`,
//! so no system `protoc` is needed at cargo build time.

use std::error::Error;
use std::path::{Path, PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let proto_root = manifest_dir.join("..").join("proto");
    let package_dir = Path::new("nglab").join("v1");
    let package_abs = proto_root.join(&package_dir);

    // Re-run when any schema file is added, removed, or edited.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", package_abs.display());

    // Paths relative to the include root, sorted for deterministic output.
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&package_abs)
        .map_err(|e| format!("reading {}: {e}", package_abs.display()))?
    {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "proto") {
            println!("cargo:rerun-if-changed={}", path.display());
            if let Some(name) = path.file_name() {
                files.push(package_dir.join(name));
            }
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no .proto files found in {}", package_abs.display()).into());
    }

    let descriptors = protox::compile(&files, [&proto_root])?;
    prost_build::Config::new().compile_fds(descriptors)?;
    Ok(())
}

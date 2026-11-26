use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_glslc() -> PathBuf {
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let candidate = Path::new(&sdk).join("Bin").join("glslc.exe");
        if candidate.exists() {
            return candidate;
        }
    }
    PathBuf::from("glslc")
}

fn is_shader_source(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("vert" | "frag" | "comp" | "geom" | "tesc" | "tese")
    )
}

fn main() {
    let shader_dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders");

    if !shader_dir.exists() {
        return;
    }

    let out_dir = Path::new("target").join("shaders");
    fs::create_dir_all(&out_dir).expect("failed to create target/shaders directory");

    let glslc = find_glslc();
    let entries = fs::read_dir(shader_dir).expect("failed to read shaders/ directory");

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || !is_shader_source(&path) {
            continue;
        }

        println!("cargo:rerun-if-changed={}", path.display());

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("invalid shader filename");
        let output_path = out_dir.join(format!("{file_name}.spv"));

        let status = Command::new(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg(&path)
            .arg("-o")
            .arg(&output_path)
            .status()
            .unwrap_or_else(|err| {
                panic!(
                    "failed to invoke shader compiler '{}': {err}",
                    glslc.display()
                )
            });

        if !status.success() {
            panic!("glslc failed to compile shader '{}'", path.display());
        }
    }
}

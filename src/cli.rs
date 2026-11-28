use std::path::PathBuf;

use clap::Parser;

/// Command-line arguments for the Vulkan 1.3 renderer.
#[derive(Debug, Clone, Parser)]
#[command(name = "my_renderer", version, about = "Modern Vulkan 1.3 3D Renderer in Rust")]
pub struct CliArgs {
    /// Automatically exit after rendering N frames (useful for CI and validation checks).
    #[arg(long)]
    pub frames: Option<u64>,

    /// Capture the final rendered frame (before exit) to a PNG file at the given path.
    #[arg(long)]
    pub screenshot: Option<PathBuf>,

    /// Optional path to a JSON scene configuration file.
    #[arg(long)]
    pub scene: Option<PathBuf>,

    /// Hide the interactive studio UI overlay on startup (can still be toggled with Tab).
    #[arg(long, default_value_t = false)]
    pub no_ui: bool,

    /// Start immediately in Hardware Progressive Path Tracing mode (requires RT GPU).
    #[arg(long, default_value_t = false)]
    pub pathtrace: bool,

    /// Optional shading style override: `pbr`, `endfield`, or `genshin`.
    #[arg(long)]
    pub style: Option<String>,

    /// Optional path to a `.vrm`, `.glb`, or `.gltf` character/scene model to load directly.
    #[arg(long)]
    pub character: Option<String>,

    /// Optional path to a custom `.glb` / `.gltf` environment map to load behind the character.
    #[arg(long)]
    pub env: Option<String>,

    /// Optional character pose preset: `relaxed`, `operator`, `wave`, `combat`, or `tpose`.
    #[arg(long)]
    pub pose: Option<String>,

    /// Initial window width in physical pixels (slightly wider for 3D + studio inspector).
    #[arg(long, default_value_t = 1440)]
    pub width: u32,

    /// Initial window height in physical pixels.
    #[arg(long, default_value_t = 840)]
    pub height: u32,
}

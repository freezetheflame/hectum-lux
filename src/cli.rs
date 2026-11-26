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

    /// Initial window width in physical pixels (slightly wider for 3D + studio inspector).
    #[arg(long, default_value_t = 1440)]
    pub width: u32,

    /// Initial window height in physical pixels.
    #[arg(long, default_value_t = 840)]
    pub height: u32,
}

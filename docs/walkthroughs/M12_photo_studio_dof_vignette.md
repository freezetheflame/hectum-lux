# M12 Walkthrough: Anime Photo Studio (Hair Angel-Ring Specular, Bokeh DoF, Vignette & HUD-Free PNG Capture)

## 1. Milestone Goal & Visual Verification

Milestone 12 polishes the static character rendering workflow into a complete **Photo Studio**:
- **Kajiya-Kay Hair Angel-Ring Specular** (`shaders/mesh3d.frag`): Adds an anisotropic horizontal specular halo band across curved hair & stylized surfaces in `Genshin Toon`.
- **Camera Depth-of-Field Bokeh Blur & Photographic Vignette** (`shaders/tonemap.frag`, `src/renderer/postprocess.rs`): Samples the `D32_SFLOAT` depth buffer (`NEAREST` sampler) to apply an 8-tap bokeh disc blur outside the camera's focal plane, paired with a smooth photographic lens vignette.
- **1-Click HUD-Free `Save Studio PNG`** (`src/ui_hud.rs`, `src/app.rs`): Clicking `Save Studio PNG` renders the next frame with `ui_payload = None` and writes a clean, HUD-free PNG to `artifacts/studio_photo_XXX.png`.

- **Build & Validation**: `cargo clippy --all-targets -- -D warnings` passed with 0 warnings; both real-time `Genshin Toon` (with DoF + Vignette + Angel-Ring) and `Path Tracing` passed with **0 Vulkan Validation Layer errors/warnings**.

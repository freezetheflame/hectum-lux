# Hectum Lux

> A modern **Vulkan 1.3** 3D studio renderer written from scratch in **Rust** (`ash`), featuring Dynamic Rendering, Synchronization2, 64-bit Buffer Device Address (BDA) programmable vertex pulling, real-time PCF soft shadows, 3D procedural materials, and a dark-glass interactive studio HUD.

![Hectum Lux M4 Showcase](docs/screenshots/m4_studio_showcase.png)

## Highlights

- **Pure Vulkan 1.3 Architecture** — Zero legacy `VkRenderPass` or `VkFramebuffer`. Built strictly on `VK_KHR_dynamic_rendering`, `VK_KHR_synchronization2` (`vkCmdPipelineBarrier2`, `vkQueueSubmit2`), `scalarBlockLayout`, and 64-bit GPU pointers (`VK_KHR_buffer_device_address` + Push Constants).
- **Three-Pass Real-Time Pipeline**:
  1. **Pass 0 — Directional Sun Shadow Map**: `2048×2048` `D32_SFLOAT` depth-only pass with slope-scaled bias.
  2. **Pass 1 — Physically-Based 3D Studio**: Cook-Torrance microfacet GGX BRDF, 12-tap rotated Poisson-disk hardware PCF soft shadows (`sampler2DShadow`), hemisphere sky/ground bounce, ACES filmic tone mapping, anti-aliased `fwidth` reference grid, and 3D local-space procedural Carrara marble / checkerboard / contour shaders.
  3. **Pass 2 — Obsidian Glass Studio Inspector**: Custom Vulkan 1.3 `egui` backend (`loadOp = LOAD`, linear premultiplied alpha blending) with live scene outliner, transform/PBR editors, **Shader X-Ray** (`PBR Lit` / `Normals` / `Shadows` / `Depth`), and decoupled JSON Scene IR export.
- **Classic CG Hall-of-Fame Models Included** — Built-in Wavefront `.obj` loader with polygon fan-triangulation, automatic AABB floor-grounding, and area-weighted smooth vertex normal generation (`Stanford Bunny`, `Utah Teapot`, `Stanford Armadillo`, `CMU Spot`, `Blender Suzanne`).
- **Deterministic Memory & Zero Validation Tolerance** — All VRAM allocations managed via `gpu-allocator` with explicit `Drop` ordering and automated `VK_LAYER_KHRONOS_validation` hard-failure gating.

## Controls

| Input | Action |
| :--- | :--- |
| **LMB Drag** | Orbit camera around target |
| **RMB / MMB Drag** | Pan camera target in view plane |
| **Scroll Wheel** | Smooth dolly zoom |
| **`W A S D` + `Q E`** | Fly / translate camera in world space |
| **`R`** | Reset camera view |
| **`Tab`** | Toggle Studio Inspector HUD |
| **`Esc`** | Clean shutdown |

## Quick Start (Windows x64 + Vulkan 1.3 SDK)

```powershell
# Interactive 3D Studio
cargo run --release

# Automated validation smoke test & PNG frame capture
cargo run -- --frames 4 --screenshot artifacts/latest_frame.png
```

## Milestone Walkthroughs

- [M1 — Window Creation, Vulkan 1.3 Dynamic Rendering Clear & Screenshot Readback](docs/walkthroughs/M1_window_and_clear.md)
- [M2 — Graphics Pipeline, VRAM Staging Upload & BDA RGB Triangle](docs/walkthroughs/M2_graphics_pipeline_triangle.md)
- [M3 — 3D MVP Spaces, Depth Buffer, PBR Lighting & Modern Studio UI](docs/walkthroughs/M3_3d_scene_and_modern_ui.md)
- [M4 — Real-Time PCF Soft Shadows, 3D Procedural Marble & Shader X-Ray](docs/walkthroughs/M4_shadows_materials_and_debug_views.md)

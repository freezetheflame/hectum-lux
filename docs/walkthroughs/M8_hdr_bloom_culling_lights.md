# M8 Walkthrough: Real-Time Large-Scene Pipeline (AABB Frustum Culling, Dynamic Point Lights & HDR Compute Bloom)

## 1. Milestone Goal & Visual Verification

Milestone 8 upgrades `hectum-lux` with three pillars of a modern AAA real-time engine:
1. **CPU 6-Plane AABB Frustum Culling** (`Gribb-Hartmann` clip-space plane extraction) to skip drawing off-screen glTF primitives (`82/103` meshes drawn from the Sponza courtyard entrance).
2. **Dynamic Multi-Point Light System** (`MAX_POINT_LIGHTS = 8`) with UE4/Frostbite smooth windowing attenuation and organic fire flicker inside Sponza's 4 courtyard iron braziers (plus a 1-click **`Sponza Dusk`** torchlight preset).
3. **True Linear HDR Pipeline (`R16G16B16A16_SFLOAT`) + Dual-Pass Compute Gaussian Bloom + ACES Filmic Tonemapping**: Pass 1 renders pure linear HDR radiance (`> 1.0` preserved), Pass 1.5 runs half-res soft-knee bright extraction + 2× separable 9-tap Gaussian blur + ACES exposure/tonemap into the `B8G8R8A8_SRGB` swapchain, and Pass 2 overlays the crisp `egui` Studio UI on top.

- **Build & Validation**: `cargo clippy --all-targets -- -D warnings` passed with 0 warnings; `cargo run -- --frames 4 --screenshot artifacts/latest_frame.png` passed with **0 Vulkan Validation Layer errors/warnings**.

---

## 2. Core CG & Vulkan 1.3 Concepts Introduced

### A. Gribb-Hartmann 6-Plane Frustum Culling (`Aabb` + `Frustum`)
- Extract the 6 inward-pointing clip-space frustum planes directly from the rows of `view_proj` (`r3 ± r0`, `r3 ± r1`, `r2` for Vulkan `[0, 1]` near plane, `r3 - r2` for far plane).
- For each plane, evaluate the AABB corner furthest along the plane's inward normal ("positive vertex"). If even that corner is outside (`dot(n, p) + d < 0`), the entire mesh is guaranteed invisible and skipped in both Pass 0B (Depth Pre-Pass) and Pass 1 (3D PBR).
- Note: Pass 0A (Sun Shadow Map) intentionally skips camera-frustum culling so off-screen pillars still cast shadows into the visible courtyard.

### B. Linear HDR Framebuffer (`R16G16B16A16_SFLOAT`) & Compute Bloom
- Rendering directly to an 8-bit `SRGB` swapchain clips all radiance above `1.0`, destroying highlight energy before post-processing.
- By rendering 3D meshes and the HDR Skybox into a 16-bit half-float `R16G16B16A16_SFLOAT` buffer, bright firelight speculars and sunlit arches preserve true HDR values (`2.0..24.0`).
- `bloom_extract.comp` applies a 4-tap box downsample (suppressing single-pixel firefly flicker) and a soft-knee threshold curve, followed by two horizontal+vertical 9-tap Gaussian passes (`bloom_blur.comp`) and final ACES Filmic Tonemapping (`tonemap.frag`).

### C. Physically-Based Point Light Attenuation
- Uses inverse-square falloff multiplied by a smooth quartic window function `(1 - (d/R)^4)^2 / (d^2 + 0.35)` so light intensity reaches exact `0` at `radius` with zero hard cutoff rings.

---

## 3. Key Files Touched

| File | Responsibility |
| :--- | :--- |
| [src/scene/culling.rs](file:///d:/projects/my_renderer/src/scene/culling.rs) | `Aabb` and `Frustum` (`Gribb-Hartmann` Vulkan `[0, 1]` depth plane extraction + `intersects_aabb`) |
| [src/renderer/postprocess.rs](file:///d:/projects/my_renderer/src/renderer/postprocess.rs) | `PostProcessSystem` (`R16G16B16A16_SFLOAT` HDR target, ping-pong half-res Bloom, Compute pipelines & ACES Tonemap graphics pipeline) |
| [shaders/bloom_extract.comp](file:///d:/projects/my_renderer/shaders/bloom_extract.comp), [shaders/bloom_blur.comp](file:///d:/projects/my_renderer/shaders/bloom_blur.comp), [shaders/tonemap.vert](file:///d:/projects/my_renderer/shaders/tonemap.vert), [shaders/tonemap.frag](file:///d:/projects/my_renderer/shaders/tonemap.frag) | Complete Compute Bloom + Full-Screen Triangle ACES Tonemap post-processing stack |
| [shaders/mesh3d.frag](file:///d:/projects/my_renderer/shaders/mesh3d.frag) & [shaders/skybox.frag](file:///d:/projects/my_renderer/shaders/skybox.frag) | Pure linear HDR output + Cook-Torrance GGX multi-point light loop |
| [src/renderer/mod.rs](file:///d:/projects/my_renderer/src/renderer/mod.rs) | Wires Frustum Culling stats, flickering point lights, HDR Pass 1, and Post-Process Pass 1.5 |
| [src/ui_hud.rs](file:///d:/projects/my_renderer/src/ui_hud.rs) | Live `82/103 culled` telemetry, `Sponza Dusk` preset, and `HDR BLOOM, TORCHES & CULLING` inspector controls |

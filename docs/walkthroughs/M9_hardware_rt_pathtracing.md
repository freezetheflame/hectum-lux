# M9 Walkthrough: Toggleable Hardware Ray Tracing (`VK_KHR_ray_query`) & Progressive Monte Carlo Path Tracing

## 1. Milestone Goal & Visual Verification

Milestone 9 unlocks the dedicated **RTX RT Cores** on the user's NVIDIA GeForce RTX 4070 SUPER using Vulkan 1.3's **`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`**, adding two **hot-swappable (随开随关)** ray-traced modes directly inside the live Studio HUD:

1. **Real-Time Hybrid RT Shadows (`RT Shadows` toggle)**: Replaces the `2048×2048` PCF Shadow Map in `mesh3d.frag` with pixel-exact hardware ray queries (`rayQueryEXT`) against the full 331,718-triangle TLAS — zero shadow-map aliasing, zero peter-panning. Verified in [latest_rt_shadows.png](file:///d:/projects/my_renderer/artifacts/latest_rt_shadows.png).
2. **Progressive Hardware Monte Carlo Path Tracing (`Path Trace` button)**: Switches Pass 1 to a full-screen Compute Shader (`pathtrace.comp`) that traces up to 6 bounces of Global Illumination (Cosine-Weighted Diffuse + GGX Specular Importance Sampling + Next-Event Estimation soft sun disc + real RT-shadowed point lights + Alpha-Cutout foliage traversal + HDRI skybox), progressively accumulating in `R32G32B32A32_SFLOAT` at **~56 FPS (~18 ms/sample at 1440×840)** and feeding straight into M8's Compute Bloom + ACES Filmic Tonemap. Verified at 62 spp in [latest_pathtrace.png](file:///d:/projects/my_renderer/artifacts/latest_pathtrace.png).

- **Build & Validation**: `cargo clippy --all-targets -- -D warnings` passed with 0 warnings; both `--frames 4` (RT Shadows) and `--frames 64 --pathtrace` (Path Tracing) passed with **0 Vulkan Validation Layer errors/warnings**.

---

## 2. Core CG & Vulkan 1.3 Concepts Introduced

### A. Two-Level Hardware Acceleration Structures (BLAS + TLAS)
- **BLAS (Bottom-Level Acceleration Structure)**: Hardware BVH built once per unique mesh (`103` Sponza parts + Studio meshes) directly on the GPU via `vkCmdBuildAccelerationStructuresKHR`, reading vertex/index buffers via 64-bit BDA (`ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR`).
- **TLAS (Top-Level Acceleration Structure)**: Lightweight scene-wide BVH of `VkAccelerationStructureInstanceKHR` transforms + `instance_custom_index` pointing to `GpuRtInstance[]`. Automatically rebuilt when scene objects/presets change.

### B. Inline Ray Queries (`VK_KHR_ray_query`) vs. Ray Tracing Pipelines
- Instead of maintaining complex Shader Binding Tables (SBTs), `GL_EXT_ray_query` lets **any** Fragment Shader (`mesh3d.frag`) or Compute Shader (`pathtrace.comp`) traverse the exact same RTX RT Core hardware directly inline via `rayQueryInitializeEXT` / `rayQueryProceedEXT`.
- Non-opaque meshes (Sponza's hanging ivy) use `FORCE_NO_OPAQUE` so `rayQueryProceedEXT` performs exact alpha-cutout testing against Bindless Set 3 textures, while all 100 opaque stone/fabric meshes use `FORCE_OPAQUE` for peak RT Core throughput.

### C. Progressive Monte Carlo Path Tracing & Next-Event Estimation (NEE)
- Each pixel fires 1 sub-pixel-jittered camera ray per frame using a decorrelated PCG32 RNG (`(x, y, frame_idx)`), giving free progressive anti-aliasing.
- At each hit, we evaluate direct sunlight (with a `0.018` rad physical sun disc cone for soft shadows) and direct fire-brazier point lights (with real shadow rays!), then stochastically importance-sample either a **GGX specular bounce** or **Cosine-weighted diffuse bounce** with Russian Roulette termination after bounce 2.
- Moving the camera, sun, or scene hashes `pt_state_hash` and automatically resets `accum_frame_count = 0`; stopping the camera lets the `RGBA32F` buffer converge smoothly in 1–2 seconds.

---

## 3. Key Files Touched

| File | Responsibility |
| :--- | :--- |
| [src/renderer/context.rs](file:///d:/projects/my_renderer/src/renderer/context.rs) | Detects and enables `VK_KHR_acceleration_structure`, `VK_KHR_deferred_host_operations`, `VK_KHR_ray_query` |
| [src/renderer/raytracing.rs](file:///d:/projects/my_renderer/src/renderer/raytracing.rs) | `GpuBlas`, `RayTracingSystem` (TLAS builder, `RGBA32F` accumulator, Set 4 RT descriptor & `pathtrace.comp` dispatch) |
| [shaders/pathtrace.comp](file:///d:/projects/my_renderer/shaders/pathtrace.comp) | Multi-bounce Hardware Ray-Query Monte Carlo Path Tracer (Bindless PBR + Normal Maps + Alpha Cutout + NEE + RT Point Lights) |
| [shaders/mesh3d.frag](file:///d:/projects/my_renderer/shaders/mesh3d.frag) | Set 4 `u_tlas` + toggleable Hardware RT Sun Shadows |
| [src/renderer/postprocess.rs](file:///d:/projects/my_renderer/src/renderer/postprocess.rs) | Adds `STORAGE` usage to `hdr_scene` and `hdr_from_compute` barrier path so Path Tracing flows straight into Bloom + ACES |
| [src/renderer/mod.rs](file:///d:/projects/my_renderer/src/renderer/mod.rs), [src/ui_hud.rs](file:///d:/projects/my_renderer/src/ui_hud.rs), [src/cli.rs](file:///d:/projects/my_renderer/src/cli.rs) | Hot-swappable `Path Trace` / `RT Shadows` buttons, auto-reset accumulation hash, `--pathtrace` CLI flag |

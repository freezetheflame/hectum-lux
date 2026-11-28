# M7 Walkthrough: Crytek Sponza Atrium, glTF 2.0, Vulkan 1.2 Bindless PBR & FPS Camera

## 1. Milestone Goal & Visual Verification

Milestone 7 upgrades `hectum-lux` from single-object studio showcases to **full architectural scene rendering** using the industry-standard **Khronos Crytek Sponza Atrium** (`262,267` triangles, `103` draw primitives, `26` PBR materials, `69` textures), combined with an interactive **FPS Walk / Free-Look Camera** so you can roam inside the courtyard like a CS map.

- **Build & Validation**: `cargo clippy --all-targets -- -D warnings` passed with 0 warnings; `cargo run -- --frames 4 --screenshot artifacts/latest_frame.png` passed with **0 Vulkan Validation Layer errors/warnings**.
- **Triangle Throughput**: `331,718` triangles (`262,267` Sponza + `69,451` Courtyard Gold Bunny) rendered with Shadow Map, Camera Depth Pre-Pass, Compute SSAO, Split-Sum IBL, and Dark-Glass Studio UI.

---

## 2. Core CG & Vulkan 1.3 Concepts Introduced

### A. Vulkan 1.2 Bindless Descriptor Indexing (`VK_EXT_descriptor_indexing`)
- **Problem**: A real architectural scene has 60–500+ textures. The legacy Vulkan 1.0 approach binds a new `VkDescriptorSet` per material, causing CPU driver overhead and preventing GPU-driven rendering (`MultiDrawIndirect`).
- **Solution**: Allocate **one** descriptor set (`set = 3, binding = 0`) containing an array of 512 `COMBINED_IMAGE_SAMPLER` slots with `PARTIALLY_BOUND | UPDATE_AFTER_BIND`. Each `GpuMaterial` (stored in a 64-bit BDA buffer) stores 4 `u32` texture indices (`albedo`, `normal`, `metallic_roughness`, `occlusion`). The fragment shader indexes directly with `u_bindless_textures[nonuniformEXT(idx)]` — **zero descriptor set switches across the entire Sponza building**.

### B. Tangent-Space Normal Mapping & TBN Matrix
- **Problem**: Modeling every individual brick seam and stone carving as triangles would require tens of millions of vertices.
- **Solution**: Store per-texel surface tilt perturbations in a linear `R8G8B8A8_UNORM` normal map (`[0, 1]` mapped to `[-1, 1]`). Each `MeshVertex` (`48` bytes) carries a tangent vector `vec4 tangent` (`xyz` = tangent along `+U`, `w` = handedness `±1`). In the fragment shader, we Gram-Schmidt orthonormalize `T` against `N`, compute bitangent `B = cross(N, T) * tangent.w`, and transform the sampled normal into world space:
  $$N_{\text{world}} = \text{normalize}(T \cdot n_x + B \cdot n_y + N \cdot n_z)$$

### C. Hardware Mipmaps & 16× Anisotropic Filtering
- **Problem**: Without mipmaps, distant brick walls shimmer violently (texture aliasing). With standard trilinear mipmaps alone, surfaces viewed at grazing angles (like Sponza's stone courtyard floor) look overly blurry.
- **Solution**: On upload (`BindlessTexturePool::upload_rgba8`), we generate a full mipmap chain via `vkCmdBlitImage` (`LINEAR`) and enable `anisotropy_enable(true)` with `max_anisotropy(16.0)` on the Bindless sampler.

### D. Alpha-Cutout Masking (`AlphaMode::Mask`)
- **Problem**: Sponza's hanging ivy leaves and potted plants are modeled as simple quads with alpha-channel cutouts.
- **Solution**: When `mat.alpha_cutoff > 0.0` and `base_sample.a < alpha_cutoff`, the fragment shader executes `discard;` before writing color or depth, yielding crisp leaf silhouettes.

### E. Color Space Separation (sRGB vs. Linear)
- Albedo textures are uploaded as `VK_FORMAT_R8G8B8A8_SRGB` so GPU texture units automatically linearize gamma-encoded colors on sample.
- Normal maps, Metallic-Roughness (`G = roughness`, `B = metallic` per glTF 2.0), and Occlusion (`R`) maps are uploaded as `VK_FORMAT_R8G8B8A8_UNORM` so raw mathematical values are never gamma-distorted.

---

## 3. Key Files Touched

| File | Responsibility |
| :--- | :--- |
| [src/renderer/context.rs](file:///d:/projects/my_renderer/src/renderer/context.rs) | Enables `sampler_anisotropy` and Vulkan 1.2 Bindless Descriptor Indexing features |
| [src/renderer/textures.rs](file:///d:/projects/my_renderer/src/renderer/textures.rs) | `BindlessTexturePool` (`set = 3`), 16× Anisotropic sampler, `cmd_blit_image` mipmap pyramid |
| [src/scene/gltf_loader.rs](file:///d:/projects/my_renderer/src/scene/gltf_loader.rs) | Full glTF 2.0 node-hierarchy importer, sRGB/UNORM classification, automatic smooth tangent generator |
| [src/scene/mesh.rs](file:///d:/projects/my_renderer/src/scene/mesh.rs) | Upgrades `MeshVertex` from `32` to `48` bytes (`+ tangent: [f32; 4]`) |
| [shaders/mesh3d.vert](file:///d:/projects/my_renderer/shaders/mesh3d.vert) & [shaders/mesh3d.frag](file:///d:/projects/my_renderer/shaders/mesh3d.frag) | Bindless Set 3 sampling, `GpuMaterial` BDA fetch, Gram-Schmidt TBN Normal Mapping, Alpha-Cutout `discard`, double-sided `gl_FrontFacing` normal flip |
| [src/renderer/pipeline.rs](file:///d:/projects/my_renderer/src/renderer/pipeline.rs) | `GpuMaterial` (`48`B), `SceneGpuData` (`272`B), `CullModeFlags::NONE` double-sided glTF pipeline |
| [src/renderer/mod.rs](file:///d:/projects/my_renderer/src/renderer/mod.rs) | Cached `GpuGltfScene` uploader & 3-pass drawing (Shadow, Depth Pre-Pass, 3D PBR) |
| [src/scene/camera.rs](file:///d:/projects/my_renderer/src/scene/camera.rs) & [src/app.rs](file:///d:/projects/my_renderer/src/app.rs) | `fps_mode` in-place `look_fps` + `WASD/QE` + `Shift` sprint walkthrough controls |

---

## 4. RenderDoc Inspection Checklist

1. **Event Browser**: Verify 3 passes draw all 103 Sponza primitives (`Pass 0A: Sun Shadow Map`, `Pass 0B: Camera Depth Pre-Pass`, `Pass 1: 3D Lit Scene`), followed by `Pass 2: egui HUD`.
2. **Pipeline State -> Fragment Shader -> Set 3**: Inspect `u_bindless_textures[0..68]` — verify Albedo slots are `R8G8B8A8_SRGB` with full mip chains, and Normal/MR/AO slots are `R8G8B8A8_UNORM`.
3. **Shader X-Ray (`Norm` button in HUD)**: Confirm brick mortar lines and lion relief carvings appear in vibrant tangent-perturbed world normals rather than flat polygon faces.

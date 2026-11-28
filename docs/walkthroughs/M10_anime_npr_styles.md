# M10 Walkthrough: Multi-Style Rendering Engine (`Realistic PBR` | `Endfield Style` | `Genshin Toon`), Inverted-Hull Outlines & `.vrm` Anime Character Studio

## 1. Milestone Goal & Visual Verification

Milestone 10 introduces a real-time **Shading Style Switcher** and **Anime Character Static Render Studio** capable of loading standard `.vrm` / `.glb` / `.gltf` character models directly (including the official open-source Pixiv `three-vrm` sample at `assets/scenes/character/anime_sample.vrm`, `36,470` triangles, `19` textures) and switching live between:
1. **`Genshin Toon` (原神赛璐璐二次元风)**: Verified in [latest_genshin.png](file:///d:/projects/my_renderer/artifacts/latest_genshin.png)
2. **`Endfield Style` (明日方舟：终末地半写实风格化 PBR)**: Verified in [latest_endfield.png](file:///d:/projects/my_renderer/artifacts/latest_endfield.png)
3. **`Realistic PBR` + `Path Tracing`**: Full physically-based rendering or RTX hardware Monte Carlo Path Tracing on the exact same character model!

- **Build & Validation**: `cargo clippy --all-targets -- -D warnings` passed with 0 warnings; both `--style genshin` and `--style endfield` passed with **0 Vulkan Validation Layer errors/warnings**.

---

## 2. Core NPR & Stylized CG Techniques Implemented

### A. Inverted-Hull Comic Outline Pass (`shaders/outline.vert`, `shaders/outline.frag`)
- Renders the mesh a second time with **`vk::CullModeFlags::FRONT`** (backfaces only), extruding each vertex outward along its clip-space projected normal:
  $$\text{clip.xy} \mathrel{+}= \text{normalize}(\text{clip\_normal.xy}) \cdot (\text{width\_px} \cdot 2 \cdot \text{atten}) \cdot \text{inv\_screen} \cdot \text{clip.w}$$
- Clip-space extrusion keeps comic ink thickness consistent across camera zoom distances, while `outline.frag` blends surface albedo with a customizable ink tint (`mix(albedo * 0.16, ink_tint, 0.45)`) and honors alpha-cutout masks.

### B. Genshin Impact Cel-Shaded NPR (`shading_style == 2`)
- **Stepped Half-Lambert Cel Ramp**: Quantizes `min(dot(N, L) * 0.5 + 0.5, shadow)` via `smoothstep(thresh - feather, thresh + feather, val)` into crisp lit & shadow bands.
- **Warm Terminator Band & Cool Shadow Tint**: Adds a warm saturation stripe right at the cel shadow boundary and shifts shadows toward a clean lavender/indigo tint instead of muddy grey.
- **Quantized Anime Specular + Fresnel Rim Light**: Crisp stepped specular highlights for hair/eyes/metal + strong silhouette-popping Fresnel rim lighting.

### C. Arknights: Endfield Stylized Semi-Realistic PBR (`shading_style == 1`)
- Retains full Cook-Torrance GGX micro-detail, normal maps, and metallic reflections, while layering a **Gaussian Subsurface Scattering (SSS) warm terminator** for skin/cloth, a subtle cool shadow lift, and a crisp directional Fresnel rim light.

---

## 3. CLI & Drop-In Character Workflow

Drop any `.vrm`, `.glb`, or `.gltf` anime character model anywhere on disk and render it directly:
```powershell
cargo run --release -- --character path\to\your_character.vrm --style genshin
cargo run --release -- --character path\to\your_character.vrm --style endfield
cargo run --release -- --character path\to\your_character.vrm --pathtrace
```

---

## 4. Key Files Touched

| File | Responsibility |
| :--- | :--- |
| [shaders/outline.vert](file:///d:/projects/my_renderer/shaders/outline.vert) & [shaders/outline.frag](file:///d:/projects/my_renderer/shaders/outline.frag) | Clip-space Inverted-Hull backface extrusion & colored comic ink shader |
| [shaders/mesh3d.frag](file:///d:/projects/my_renderer/shaders/mesh3d.frag) | `EndfieldStylized` (`1`) and `GenshinToon` (`2`) shading branches |
| [src/scene/mod.rs](file:///d:/projects/my_renderer/src/scene/mod.rs) | `ShadingStyle`, `StyleConfig`, and `SceneConfig::preset_anime_character()` |
| [src/renderer/pipeline.rs](file:///d:/projects/my_renderer/src/renderer/pipeline.rs) | `GraphicsPipeline::new_outline` (`CullModeFlags::FRONT`) & expanded `SceneGpuData` (`576`B) |
| [src/renderer/mod.rs](file:///d:/projects/my_renderer/src/renderer/mod.rs), [src/ui_hud.rs](file:///d:/projects/my_renderer/src/ui_hud.rs), [src/cli.rs](file:///d:/projects/my_renderer/src/cli.rs) | Outline pass submission, live `RENDERING STYLE` Inspector controls, `--character` & `--style` CLI flags |

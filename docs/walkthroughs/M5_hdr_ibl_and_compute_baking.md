# M5 Walkthrough: Photographic HDRI Image-Based Lighting (Split-Sum Compute IBL), Multiscattering Metals & Early-Z Skybox

## 1. Why Metals Need Image-Based Lighting (IBL)

For a pure conductor (`metallic = 1.0`, e.g., Gold, Copper, Chrome), diffuse reflection is physically **zero** ($k_D = 0$). Without an environment map, 99% of a curved metal object's surface reflects blackness!
Real metals look unmistakably metallic because they act as **curved roughness-filtered mirrors** reflecting all $360^\circ$ of incoming scene radiance $L_i(\omega_i)$.

---

## 2. Vulkan 1.3 Compute-Baked Split-Sum IBL Pipeline (`src/renderer/ibl.rs`)

Integrating thousands of hemisphere rays per pixel at 120 FPS is too expensive directly in `mesh3d.frag`, so we implement **Brian Karis's Split-Sum Approximation** plus **Fdez-Agüera Multiple-Scattering Energy Compensation** using **3 Vulkan Compute Shaders (`.comp`)**:

```mermaid
flowchart LR
    HDR["Radiance .hdr File\n(RGBE Shared Exponent)\n1024x512 Panorama"] -->|"f32 -> f16 Upload"| Eq["Equirectangular VkImage\n(RGBA16_SFLOAT)"]
    Eq -->|"ibl_irradiance.comp\n64x64x6 Dispatch"| Irr["Irradiance Cubemap\n(Cosine Diffuse Integral)"]
    Eq -->|"ibl_prefilter.comp\n7 Mip Levels (512..8)\nGGX Importance Sampling"| Pref["Prefiltered Specular Cubemap\n(Roughness 0.0 -> 1.0)"]
    LUTComp["ibl_brdf_lut.comp\n256x256 Hammersley"] --> LUT["2D BRDF LUT (RG16F)\nFresnel Scale & Bias"]
    Irr & Pref & LUT -->|"Set 1 in Pass 1"| PBR["mesh3d.frag +\nEarly-Z skybox.frag"]
```

1. **Radiance `.hdr` RGBE Decoding (`src/scene/hdr_loader.rs`)**:
   - Unpacks adaptive scanline RLE and 4-byte `[R, G, B, Exponent]` pixels ($C = \frac{m + 0.5}{256} \cdot 2^{E - 128}$) into linear HDR light values far exceeding `1.0`.
2. **Compute Pass A — `ibl_brdf_lut.comp` (`256×256` `RG16_SFLOAT`)**:
   - Integrates the GGX Fresnel split-sum scale & bias over `(NdotV, roughness)` using a 256-sample low-discrepancy Hammersley sequence.
3. **Compute Pass B — `ibl_irradiance.comp` (`64×64×6` `RGBA16_SFLOAT`)**:
   - Convolves the hemisphere cosine-weighted diffuse irradiance $E(\mathbf{N}) = \frac{1}{\pi}\int_{\Omega} L_i(\omega_i)(\mathbf{N}\cdot\omega_i)\,d\omega_i$ for natural wrap-around sky/ground color on marble and ceramics.
4. **Compute Pass C — `ibl_prefilter.comp` (`512×512×6` with `7` Mip Levels)**:
   - Mip `0` (`roughness = 0.0`) stores the razor-sharp mirror environment; Mips `1..6` convolve wider GGX specular lobes via importance sampling so `textureLod(u_prefiltered_map, R, roughness * 6.0)` smoothly transitions from mirror chrome to satin brushed gold!
   - Also powers our **Early-Z Full-Screen Triangle Skybox (`skybox.vert/frag`)** drawn at `z_ndc = 1.0` after 3D meshes (`LESS_OR_EQUAL`), giving free adjustable studio bokeh backdrop blur!

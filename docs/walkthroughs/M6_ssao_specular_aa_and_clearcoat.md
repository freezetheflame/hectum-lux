# M6 Walkthrough: Why Mirror-Gold Scanned Meshes Looked Weird — SSAO, Lagarde Specular Occlusion, Specular AA & Clearcoat

## 1. Diagnosing the "Lumpy Mercury Bunny" Artifact in M5

When we applied `metallic = 1.0, roughness = 0.11` under `Royal Esplanade` to the 1994 Stanford Bunny scan, four subtle physical/sampling effects combined to make the Bunny look blotchy ("crumpled tin foil / leopard spots") while the smooth Bezier Utah Teapot looked sleek:

1. **Laser-Scanned Clay Ripples + High-Contrast Horizon**: The 1994 `bun_zipper` figurine has sculpted clay fur ridges. Because reflection $\mathbf{R} = \text{reflect}(-\mathbf{V}, \mathbf{N})$ **doubles normal curvature ($2\Delta\theta$)**, reflecting `Royal Esplanade`'s pitch-black storefronts right next to blinding skylights turned every clay bump into a stark black/white blob.
2. **Missing PDF Mip Filtering in GGX Convolution**: Sampling `lod = 0` of a sharp HDRI with 192 samples left high-frequency ringing in low-roughness prefiltered mips. Generating a hardware mip pyramid on the equirectangular HDRI and selecting `mipLevel = 0.5 * log2(sa_sample / sa_texel) + 1.0` (Chetan Jags / Epic Games) eliminates blotchy prefilter ringing.
3. **Missing Geometric Specular Anti-Aliasing (Tokuyoshi & Kaplanyan 2021)**: Rapid per-pixel normal derivatives (`dFdx(N)`, `dFdy(N)`) on dense 69k-triangle scans need screen-space roughness filtering ($\alpha'^2 = \alpha^2 + \kappa$) so micro-ridges integrate smoothly instead of shimmering.
4. **Missing Screen-Space Ambient Occlusion (SSAO) & Specular Occlusion (Lagarde 2014)**: Without cavity occlusion, ear canals, neck folds, and paw creases reflected bright skybox light straight *through* solid body geometry!

---

## 2. Multi-Pass Pipeline Flow in M6

```mermaid
flowchart LR
    P0A["Pass 0A: Sun Shadow Map\n2048x2048 D32_SFLOAT"] --> P1
    P0B["Pass 0B: Camera Depth Pre-Pass\n(shadow.vert -> D32_SFLOAT)"] --> SSAO["Compute: ssao.comp\n16-Sample Hemisphere AO"]
    SSAO --> Blur["Compute: ssao_blur.comp\n5x5 Depth-Bilateral Filter"]
    Blur --> P1["Pass 1: 3D Studio\nSpecular AA + Specular Occlusion\n+ Clearcoat Glaze + Skybox"]
    P1 --> P2["Pass 2: Studio UI"]
```

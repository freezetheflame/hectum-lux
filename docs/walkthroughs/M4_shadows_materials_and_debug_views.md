# M4 Walkthrough: Real-Time PCF Soft Shadow Mapping, 3D Procedural Marble/Checker Textures & Shader X-Ray Modes

## 1. Three-Pass Dynamic Rendering Architecture

Every frame now runs **three** back-to-back Vulkan 1.3 Dynamic Rendering passes inside a single `VkCommandBuffer` with explicit `Synchronization2` image transitions:

```mermaid
flowchart LR
    P0["Pass 0: Sun Shadow Map\n2048x2048 D32_SFLOAT\n(shadow.vert, depth-only)"] -->|"Barrier2:\nDEPTH_WRITE -> SHADER_SAMPLED_READ"| P1["Pass 1: 3D Lit Studio\nmesh3d.vert + mesh3d.frag\n12-Tap Rotated Poisson PCF\n+ 3D Marble / Checker"]
    P1 -->|"Barrier2:\nCOLOR_WRITE -> READ|WRITE"| P2["Pass 2: Modern egui HUD\nShader X-Ray Switcher +\nShadow & Pattern Controls"]
    P2 --> Out["Swapchain / PNG"]
```

---

## 2. Core CG Principles & Math

### 2.1 Two-Pass Shadow Mapping ("Seeing from the Sun")

A pixel $P_{\text{world}}$ is in shadow if **another surface is closer to the Sun than $P_{\text{world}}$ along the same sun ray**:

1. **Pass 0 — Render Depth from the Sun's Eye (`ShadowSystem`, `shaders/shadow.vert`)**:
   - Because the Sun is infinitely far away, its rays are parallel, so we build an **Orthographic Projection** matrix ($P_{\text{ortho}} \cdot V_{\text{sun}}$) instead of a perspective matrix.
   - We render only depth (`2048x2048` `VK_FORMAT_D32_SFLOAT`, zero color attachments!) storing the closest distance $z_{\text{closest}}(u, v)$ seen by each sun ray.
2. **Pass 1 — Shadow Test & Percentage-Closer Filtering (`compute_shadow_factor` in `mesh3d.frag`)**:
   - Transform $P_{\text{world}}$ by `light_view_proj` to find where it lands on the Sun's `2048x2048` texture $(u, v)$ and its sun-distance $z_{\text{receiver}}$.
   - **Solving "Shadow Acne" (Self-Shadowing Stripes)**: Due to finite `2048x2048` texel resolution, a slanted surface can falsely shadow itself! We combine hardware rasterizer `depthBias` in Pass 0 with **Slope-Scaled Normal Offset** ($P' = P + \mathbf{N}(0.006 + 0.014 \sin\theta)$) in Pass 1, eliminating stripes while keeping feet anchored to the floor (no "Peter-Panning").
   - **Soft Penumbra (12-Tap Rotated Poisson Disk + Hardware Bilinear `sampler2DShadow`)**: Instead of a single hard `0` or `1` check, we sample 12 points in a randomly rotated Poisson disk around $(u, v)$, each accelerated by hardware 2x2 `VK_COMPARE_OP_LESS_OR_EQUAL` bilinear filtering (`48` effective depth comparisons per pixel!).

### 2.2 3D Solid Procedural Textures (`v_local_pos` Marble & Anti-Aliased Checkerboard)

Laser-scanned models like the 1994 Stanford Bunny have **no 2D UV coordinates (`vt`)**. Evaluating 3D Fractional Brownian Motion (`fbm3d`) turbulence in **object local space (`v_local_pos`)** carves the Bunny out of a continuous 3D block of Carrara marble — zero UV seams, zero stretching, and the veins rotate rigidly with the model!

---

## 3. RenderDoc Inspection Checklist

1. **Event Browser — Inspect Pass 0 (`2048x2048` Depth-Only)**:
   - Click the first `vkCmdBeginRendering..vkCmdEndRendering` block and open **Texture Viewer**: see the top-down silhouette of the Bunny, Teapot, and Suzanne from the Sun's point of view!
2. **Studio UI — Try `Shader X-Ray` (`View: PBR Lit | Normals | Shadows | Depth`)**:
   - Toggle `Normals`, `Shadows`, and `Depth` live in the right inspector to inspect the mathematical inputs feeding the Cook-Torrance BRDF.

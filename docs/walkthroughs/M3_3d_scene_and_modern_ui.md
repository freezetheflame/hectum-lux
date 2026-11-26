# M3 Walkthrough: 3D MVP Spaces, Depth Buffer (`D32_SFLOAT`), PBR Studio Lighting & Modern `egui` Vulkan 1.3 Overlay

## 1. Pipeline Data Flow

Every frame now executes a two-pass **Vulkan 1.3 Dynamic Rendering** pipeline (3D Lit Scene $\to$ Alpha-Blended Modern Studio UI) with zero `VkRenderPass` objects:

```mermaid
flowchart LR
    Scene["SceneConfig (JSON IR)\nCamera + Sun + 5x 3D Objects"] -->|"144B memcpy"| SceneBuf["Per-Frame SceneGpuData\n(CpuToGpu BDA Pointer)"]
    Scene -->|"112B PushConstants\n+ vkCmdDrawIndexed"| Pass1["Pass 1: 3D Studio Scene\nmesh3d.vert + mesh3d.frag\n+ D32_SFLOAT Depth Test"]
    Pass1 -->|"Color Barrier2\nWRITE -> READ|WRITE"| Pass2["Pass 2: Modern egui HUD\nui.vert + ui.frag (loadOp=LOAD)\nPremultiplied Linear Alpha Blend"]
    Pass2 -->|"PRESENT_SRC_KHR\nor Screenshot DMA"| Out["1440x840 Studio Viewport"]
```

---

## 2. Core CG Principles & Math

### 2.1 The 3D Coordinate Space Chain (`Local -> World -> View -> Clip -> NDC -> Screen`)

To project a 3D mesh onto a 2D monitor, every vertex $p_{\text{local}} = (x, y, z, 1)^T$ multiplies through three $4\times 4$ matrices:

1. **Model Matrix ($M = T \cdot R \cdot S$)**: Places the object from its own local origin into the shared 3D **World Space** ($p_{\text{world}} = M \, p_{\text{local}}$).
   - Surface normals transform by the cofactor/inverse-transpose matrix $(M^{-1})^T$ so non-uniform scaling never skews perpendicular normals!
2. **View Matrix ($V = \text{look\_at\_rh}(\text{eye}, \text{target}, +\mathbf{Y})$)**: Moves and rotates the entire world into **Camera Space**, where the camera sits at $(0, 0, 0)$ looking down the $-Z$ axis.
3. **Perspective Projection Matrix ($P = \text{perspective\_rh}(\text{fov}_y, \text{aspect}, z_{\text{near}}, z_{\text{far}})$)**:
   - Encodes human foreshortening ("distant objects look smaller") by setting $w_{\text{clip}} = -z_{\text{view}}$.
   - GPU hardware automatically performs **Perspective Divide**:
     $$(x_{\text{ndc}}, y_{\text{ndc}}, z_{\text{ndc}}) = \left(\frac{x_{\text{clip}}}{w_{\text{clip}}}, \frac{y_{\text{clip}}}{w_{\text{clip}}}, \frac{z_{\text{clip}}}{w_{\text{clip}}}\right)$$
   - Dividing by $-z_{\text{view}}$ shrinks $x, y$ proportionally to distance and maps depth $[z_{\text{near}}, z_{\text{far}}] \to [0, 1]$.

### 2.2 Depth Buffer (`Z-Buffer`, `VK_FORMAT_D32_SFLOAT`)

Without a depth buffer, triangles overwrite each other in **submission order** (so an object drawn second paints on top of a closer object drawn first, and a 3D torus self-intersects wildly!).
A **Depth Buffer** (`src/renderer/depth.rs`) is a companion `1440x840` `f32` image initialized to `1.0` (infinitely far) at the start of Pass 1:
- For every pixel fragment at $(x, y)$ with depth $z \in [0, 1]$, hardware compares $z \le \text{Depth}[x, y]$ (`VK_COMPARE_OP_LESS_OR_EQUAL`).
- If closer, the pixel passes: hardware writes both the new color and updates $\text{Depth}[x, y] \leftarrow z$. If farther, the fragment is discarded immediately!
- Notice how the **Ruby Core Crystal** sits *inside* the hole of the **Brushed Gold Torus**: the front half of the torus cleanly occludes the crystal, while the crystal cleanly occludes the back half of the torus!

### 2.3 Cook-Torrance Microfacet PBR & Premultiplied Linear UI Blending

- **3D Surface Shading (`shaders/mesh3d.frag`)**: Combines GGX normal distribution ($D$), Smith-GGX geometry shadowing ($G$), Schlick Fresnel ($F$), hemisphere sky/ground ambient bounce, ACES filmic tone mapping, and `fwidth`-based anti-aliased ground grid lines.
- **UI Compositing (`shaders/ui.vert` & `ui.frag`)**: Unpacks `egui`'s premultiplied sRGB colors & glyph atlas texels into premultiplied **linear light space**, blending via `ONE + ONE_MINUS_SRC_ALPHA` in Pass 2 (`loadOp = LOAD`) so dark translucent glass cards and thin font strokes stay razor-sharp without gamma halos.

---

## 3. Rust vs. C++ Design Notes

1. **Zero-Descriptor-Set 3D Architecture via Dual BDA Pointers**:
   - Instead of C++ boilerplate managing `VkDescriptorSetLayout`/`VkDescriptorPool` for per-frame 3D camera uniforms, `MeshPushConstants` (`112` bytes) carries **two 64-bit GPU pointers**: `scene_data_addr` (`SceneGpuData`) and `vertex_buffer_addr` (`MeshVertex[]`), plus per-object `model` and PBR material floats.
2. **Input Ownership Routing (`egui_winit` + Camera)**:
   - `RendererApp::window_event` passes each `WindowEvent` to `egui_state.on_window_event` first and checks `consumed` / `is_using_pointer()`, ensuring slider drags never spin the 3D camera behind the HUD.

---

## 4. RenderDoc Inspection Checklist

1. **Event Browser — Two Dynamic Rendering Passes**:
   - Expand a captured frame: inspect Pass 1 (`vkCmdBeginRendering` with Color + `D32_SFLOAT` Depth, 5 `vkCmdDrawIndexed` calls) followed by `vkCmdPipelineBarrier2` and Pass 2 (`vkCmdBeginRendering` with `loadOp = LOAD` for `egui` scissor-clipped draws).
2. **Texture Viewer — Inspect `D32_SFLOAT` Depth Buffer**:
   - Click the final `vkCmdDrawIndexed` in Pass 1 and view the **Depth** attachment: verify silhouettes of the Torus, Crystal, Sphere, and Cube in smooth `[0..1]` grayscale depth.
3. **Mesh Viewer — Inspect Indexed 3D Torus Geometry**:
   - Select the Torus `vkCmdDrawIndexed` call and open **Mesh Viewer** to orbit around the post-VS 3D wireframe right inside RenderDoc!

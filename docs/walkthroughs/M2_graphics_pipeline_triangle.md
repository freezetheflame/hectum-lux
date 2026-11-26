# M2 Walkthrough: Graphics Pipeline, VRAM Staging Upload, BDA Vertex Pulling & RGB Triangle

## 1. Pipeline Data Flow

M2 activates the full programmable & fixed-function rasterization pipeline on the RTX 4070 SUPER:

```mermaid
flowchart LR
    Scene["CPU: SceneConfig::vertices\n3x Vertex (72 bytes)"] -->|"memcpy"| Stage["Staging VkBuffer\n(CpuToGpu PCIe RAM)"]
    Stage -->|"vkCmdCopyBuffer +\nBufferMemoryBarrier2"| VRAM["Vertex VkBuffer\n(GpuOnly GDDR6X VRAM)\n64-bit BDA Pointer"]
    VRAM -->|"cmd_push_constants (8B)\n+ cmd_draw(3, 1, 0, 0)"| VS["Vertex Shader\ntriangle.vert\npcs.vertex_buffer.vertices[i]"]
    VS -->|"Clip/NDC Coords\n+ Negative-Height Viewport"| Rast["Fixed-Function Rasterizer\nCCW Winding Check &\nBarycentric Interpolation"]
    Rast -->|"Per-Pixel v_color"| FS["Fragment Shader\ntriangle.frag"]
    FS -->|"Linear RGBA"| ROP["ROP Hardware\nsRGB OETF -> Swapchain"]
```

1. **Startup VRAM Upload (`src/renderer/buffer.rs`)**:
   - `SceneConfig` defines 3 `Vertex` structs (`72` bytes total) in pure CPU memory.
   - `GpuBuffer::new_device_local_from_slice` creates a temporary `CpuToGpu` staging buffer, `memcpy`s the 72 bytes, allocates a `GpuOnly` buffer in dedicated GDDR6X VRAM with `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`, submits a one-shot `vkCmdCopyBuffer` + `VkBufferMemoryBarrier2` (`TRANSFER_WRITE -> SHADER_READ`), frees the staging buffer, and queries the 64-bit GPU virtual address (`vkGetBufferDeviceAddress`).
2. **Ahead-of-Time Pipeline Compilation (`src/renderer/pipeline.rs`)**:
   - `build.rs` compiles `shaders/triangle.vert` and `shaders/triangle.frag` to SPIR-V (`target/shaders/*.spv`).
   - `GraphicsPipeline::new_triangle` loads the SPIR-V words via `ash::util::read_spv`, creates temporary `VkShaderModule`s, compiles them together with rasterizer/blend state and `vk::PipelineRenderingCreateInfo` (zero `VkRenderPass`!) into GPU machine code (`VkPipeline`), and immediately destroys the temporary `VkShaderModule`s.
3. **Per-Frame Draw Execution (`src/renderer/mod.rs`)**:
   - Inside `cmd_begin_rendering .. cmd_end_rendering`, CPU binds `VkPipeline`, sets dynamic `VkViewport` (with negative height `-H` so `+Y` points up) & `VkRect2D` scissor, pushes the 8-byte `PushConstants { vertex_buffer_addr }`, and calls `vkCmdDraw(cmd, 3, 1, 0, 0)`.

---

## 2. Core CG Principles & Math

### 2.1 Programmable Vertex Pulling (BDA) & `scalar` Memory Alignment

In C++/Rust, `Vertex { position: [f32; 3], color: [f32; 3] }` occupies `24` bytes (`align = 4`). Historically, GLSL's `std140`/`std430` layouts padded `vec3` up to `16` bytes (`vec4` alignment), silently misaligning consecutive `vec3` fields!
Enabling Vulkan 1.2's `scalarBlockLayout` (`GL_EXT_scalar_block_layout`) instructs the GPU load/store units to pack structs using natural scalar (`4`-byte `float`) alignment, making Rust `#[repr(C)]` structs and GLSL `layout(buffer_reference, scalar)` structs 1:1 byte-identical.

### 2.2 NDC Clip Space, Negative Viewport Height & Winding Order

After the Vertex Shader writes `gl_Position = (x_c, y_c, z_c, w_c)`, fixed-function hardware divides by $w_c$ (Perspective Divide, here $w_c = 1$) to get **Normalized Device Coordinates (NDC)**:
- $x_{\text{ndc}} \in [-1, +1]$ (left to right),
- $y_{\text{ndc}} \in [-1, +1]$,
- $z_{\text{ndc}} \in [0, 1]$ (near to far in Vulkan).

Raw Vulkan maps $y_{\text{ndc}} = -1$ to the **top** of the screen (`+Y` down). Using Vulkan 1.1+ Core's negative viewport height (`viewport.y = H`, `viewport.height = -H`), the viewport transform:
$$
y_{\text{screen}} = y_{\text{viewport}} + \frac{1 + y_{\text{ndc}}}{2} \cdot \text{height} = H + \frac{1 + y_{\text{ndc}}}{2} (-H) = \frac{1 - y_{\text{ndc}}}{2} H
$$
maps $y_{\text{ndc}} = +1 \implies y_{\text{screen}} = 0$ (top edge) and $y_{\text{ndc}} = -1 \implies y_{\text{screen}} = H$ (bottom edge)!
Our 3 vertices — Top $(0, +0.6)$, Bottom-Left $(-0.6, -0.5)$, Bottom-Right $(+0.6, -0.5)$ — trace a **counter-clockwise (CCW)** loop on screen, passing `VK_CULL_MODE_BACK_BIT` with `VK_FRONT_FACE_COUNTER_CLOCKWISE`.

### 2.3 Barycentric Interpolation in the Rasterizer

For every pixel center $P = (x, y)$ inside triangle $(V_0, V_1, V_2)$, the hardware rasterizer computes **Barycentric Coordinates** $(\lambda_0, \lambda_1, \lambda_2)$ via signed sub-triangle areas (edge functions):
$$
\lambda_0 = \frac{\text{Area}(P, V_1, V_2)}{\text{Area}(V_0, V_1, V_2)}, \quad
\lambda_1 = \frac{\text{Area}(V_0, P, V_2)}{\text{Area}(V_0, V_1, V_2)}, \quad
\lambda_2 = 1 - \lambda_0 - \lambda_1
$$
Inside the triangle, $\lambda_i \ge 0$ and $\lambda_0 + \lambda_1 + \lambda_2 = 1$. Every `out` variable from the Vertex Shader (`v_color`) is automatically blended across the triangle interior before invoking `triangle.frag`:
$$
C(P) = \lambda_0 C_0 + \lambda_1 C_1 + \lambda_2 C_2
$$
Because `C_0, C_1, C_2` are in linear light space and our swapchain is `B8G8R8A8_SRGB`, this color mixing happens physically linearly before ROP gamma encoding!

---

## 3. Rust vs. C++ Design Notes

1. **Compile-Time Byte-Casting Safety (`bytemuck::Pod` vs. `reinterpret_cast`)**:
   - In C++, `memcpy(mapped, vertices.data(), bytes)` or `reinterpret_cast<const uint8_t*>` compiles even if `Vertex` accidentally contains a `std::string`, vtable pointer, or uninitialized padding bytes.
   - In Rust, `GpuBuffer::new_device_local_from_slice<T: Pod>` requires `T: bytemuck::Pod`, enforcing at compile time that `T` is a plain-old-data value type safe to copy bitwise to PCIe memory.
2. **4-Byte Aligned SPIR-V Loading (`ash::util::read_spv`)**:
   - `fs::read` returns `Vec<u8>` (1-byte aligned), whereas Vulkan's `VkShaderModuleCreateInfo::pCode` requires `const uint32_t*` (4-byte aligned). Casting `bytes.as_ptr() as *const u32` in Rust is Undefined Behavior whenever the heap allocator returns a non-4-byte-aligned `[u8]` buffer; `ash::util::read_spv` validates the SPIR-V header and returns a guaranteed 4-byte-aligned `Vec<u32>`.
3. **RAII Scope Cleanup on Temporary Handles**:
   - `VkShaderModule`s in `GraphicsPipeline::new_triangle` and the `CpuToGpu` staging buffer + transient `VkCommandPool`/`VkFence` in `GpuBuffer::new_device_local_from_slice` are destroyed immediately once compilation/DMA completes, keeping steady-state VRAM footprint minimal and deterministic.

---

## 4. RenderDoc Inspection Checklist

Launch `d:\projects\my_renderer\target\debug\my_renderer.exe` in RenderDoc and press **F12** to capture a frame:

1. **Event Browser — Inspect `vkCmdDraw(3, 1)`**:
   - Expand `vkCmdBeginRendering` and click `vkCmdDraw(3, 1)`: confirm `vkCmdBindPipeline`, `vkCmdSetViewport`, `vkCmdSetScissor`, and `vkCmdPushConstants` precede the draw call.
2. **Pipeline State $\to$ Vertex Shader — Inspect Push Constants & BDA Buffer**:
   - Open the **Pipeline State** tab, click the **VS (Vertex Shader)** box, look under **Push Constants**: you will see the 64-bit `vertex_buffer` pointer (`0x...`), and you can click the arrow icon next to the BDA buffer to view the raw `position` and `color` floats in VRAM!
3. **Mesh Viewer — Verify Post-VS Clip Coordinates**:
   - Open the **Mesh Viewer** tab (`VS Out` stage): verify the 3 output rows show `gl_Position` `(0.0, 0.6, 0.0, 1.0)`, `(-0.6, -0.5, 0.0, 1.0)`, `(0.6, -0.5, 0.0, 1.0)` and the wireframe preview shows an upright triangle.

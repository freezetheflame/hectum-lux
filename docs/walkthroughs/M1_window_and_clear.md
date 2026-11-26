# M1 Walkthrough: Window Creation, Vulkan 1.3 Dynamic Rendering Clear & Screenshot Readback

## 1. Pipeline Data Flow

Even without a vertex or fragment shader in M1, every frame traverses a complete CPU-to-GPU command, synchronization, rasterizer-output (ROP), and presentation/DMA pipeline:

```mermaid
flowchart LR
    Scene["CPU: SceneConfig\nclear_color_linear:\n[0.04, 0.10, 0.24, 1.0]"] --> Cmd["VkCommandBuffer\ncmd_pipeline_barrier2\ncmd_begin_rendering (CLEAR)\ncmd_end_rendering"]
    Cmd -->|"vkQueueSubmit2"| ROP["GPU ROP Unit\nLinear -> sRGB OETF\nFast Color Clear"]
    ROP --> SwapImg["Swapchain VkImage\nB8G8R8A8_SRGB\n(COLOR_ATTACHMENT_OPTIMAL)"]
    SwapImg -->|"Normal Frame:\nBarrier2 -> PRESENT_SRC_KHR"| Present["vkQueuePresentKHR\nWindows DWM -> Monitor"]
    SwapImg -->|"Screenshot Frame:\nBarrier2 -> TRANSFER_SRC_OPTIMAL\ncmd_copy_image_to_buffer"| Staging["gpu-allocator Buffer\nMemoryLocation::GpuToCpu"]
    Staging -->|"wait_for_fences\nBGRA8 -> RGBA8"| PNG["Disk: PNG File\n(56, 89, 134, 255)"]
```

1. **CPU Scene Layer (`src/scene/mod.rs`)**: `SceneConfig` stores `clear_color_linear = [0.04, 0.10, 0.24, 1.0]` as pure `serde`-serializable data, completely independent of Vulkan handles.
2. **Swapchain Image Acquisition (`src/renderer/mod.rs`)**:
   - CPU waits on `in_flight_fence[frame_idx]` (`MAX_FRAMES_IN_FLIGHT = 2`) so the command buffer slot is free.
   - `vkAcquireNextImageKHR` requests the next available image index from the presentation engine and schedules `image_available_semaphore[frame_idx]` to be signaled on the GPU once DWM releases that image.
3. **Dynamic Rendering & ROP Clear**:
   - `vkCmdPipelineBarrier2` transitions the acquired `VkImage` from `UNDEFINED` (discarding previous contents and resetting GPU compression metadata) to `COLOR_ATTACHMENT_OPTIMAL`.
   - `vkCmdBeginRendering` binds the `VkImageView` directly in the command stream with `loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR` and `storeOp = VK_ATTACHMENT_STORE_OP_STORE` — zero `VkRenderPass` or `VkFramebuffer` objects exist.
   - The GPU's fixed-function **ROP (Render Output Unit)** clears the attachment in linear space and applies hardware sRGB encoding on write.
4. **Screenshot DMA Readback (`src/renderer/screenshot.rs`) & Presentation**:
   - On normal frames, a single `vkCmdPipelineBarrier2` transitions `COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR`.
   - On the target screenshot frame, `PendingScreenshot` allocates a host-visible `GpuToCpu` staging buffer via `gpu-allocator`, transitions `COLOR_ATTACHMENT_OPTIMAL -> TRANSFER_SRC_OPTIMAL`, records `vkCmdCopyImageToBuffer`, and transitions `TRANSFER_SRC_OPTIMAL -> PRESENT_SRC_KHR`.
   - After `vkQueueSubmit2` and waiting on `in_flight_fence`, the CPU reads the mapped `BGRA8` sRGB bytes, swizzles `B <-> R` to `RGBA8`, and encodes the PNG.

---

## 2. Core CG Principles & Math

### 2.1 Linear Light vs. sRGB Hardware Encoding (IEC 61966-2-1 OETF)

Lighting math (addition, scalar multiplication, interpolation) is only physically valid in **linear light space** ($1.0$ = twice as many photons as $0.5$). Human vision, however, is much more sensitive to dark tones than bright tones, so 8-bit displays and PNG files store **sRGB non-linear values** to avoid banding in shadows.

Because our swapchain uses `VK_FORMAT_B8G8R8A8_SRGB`, the GPU ROP hardware automatically converts each linear channel $C_{\text{lin}} \in [0, 1]$ using the exact piecewise sRGB Opto-Electronic Transfer Function (OETF) before quantizing to `u8`:

$$
C_{\text{sRGB}}(C_{\text{lin}}) =
\begin{cases}
12.92 \, C_{\text{lin}}, & C_{\text{lin}} \le 0.0031308 \\
1.055 \, C_{\text{lin}}^{1/2.4} - 0.055, & C_{\text{lin}} > 0.0031308
\end{cases}
$$

Substituting M1's linear clear color $[0.04, 0.10, 0.24, 1.0]$:
- $R$: $(1.055 \times 0.04^{1/2.4} - 0.055) \times 255 \approx 0.22092 \times 255 \approx \mathbf{56}$
- $G$: $(1.055 \times 0.10^{1/2.4} - 0.055) \times 255 \approx 0.34919 \times 255 \approx \mathbf{89}$
- $B$: $(1.055 \times 0.24^{1/2.4} - 0.055) \times 255 \approx 0.52693 \times 255 \approx \mathbf{134}$
- $A$: $\mathbf{255}$

Notice why `screenshot.rs` **must not** re-apply gamma correction when `format == B8G8R8A8_SRGB`: `vkCmdCopyImageToBuffer` copies the raw bytes `[134, 89, 56, 255]` (`[B, G, R, A]`) already encoded in sRGB. Swizzling `B <-> R` yields `[56, 89, 134, 255]`, matching the monitor output pixel-for-pixel without gamma washout.

### 2.2 Synchronization2: Execution Order, Cache Coherency & Image Layouts

A `vk::ImageMemoryBarrier2` performs three distinct hardware operations on modern GPUs (like RTX 4070 SUPER):
1. **Execution Dependency (`src_stage_mask -> dst_stage_mask`)**: Ensures `COLOR_ATTACHMENT_OUTPUT` finishes writing pixels before the `COPY` (DMA transfer) engine begins reading them.
2. **Memory Availability & Visibility (`src_access_mask -> dst_access_mask`)**: Flushes dirty cache lines from the ROP Color Cache (`COLOR_ATTACHMENT_WRITE`) to L2/VRAM (**Availability**), and invalidates stale L1/Transfer read caches (`TRANSFER_READ`) before DMA reads (**Visibility**).
3. **Layout Transition (`old_layout -> new_layout`)**: NVIDIA GPUs store color attachments in proprietary tiled layouts with lossless Delta Color Compression (DCC). Transitioning to `TRANSFER_SRC_OPTIMAL` or `PRESENT_SRC_KHR` instructs the driver to decompress or resolve compression metadata if required by the DMA/Display engine.

### 2.3 Per-Swapchain-Image Present Semaphores (`VUID-03268`)

With `MAX_FRAMES_IN_FLIGHT = 2` and a 3-image `MAILBOX` swapchain:
- `in_flight_fence[frame_idx]` signals when `vkQueueSubmit2` finishes on the GPU, **not** when `vkQueuePresentKHR` finishes reading `render_finished_semaphore`.
- Indexing `render_finished_semaphores` by `swapchain_image_index` (`0..images.len()`) instead of `frame_idx` (`0..2`) guarantees a present semaphore is never reused until `vkAcquireNextImageKHR` hands that exact swapchain image back.

---

## 3. Rust vs. C++ Design Notes

1. **Reversed Member Destruction Order (`app.rs` & `renderer/mod.rs`)**:
   - **C++**: Class members are destroyed in **reverse** order of declaration (bottom-to-top). C++ Vulkan wrappers declare `VkInstance` at the top and child resources at the bottom so automatic RAII destructors run bottom-up.
   - **Rust**: `struct` fields are dropped in **forward** declaration order (**top-to-bottom**)! In `RendererApp` (`src/app.rs`), `renderer: Option<Renderer>` is intentionally declared *above* `window: Option<Window>`, guaranteeing `VkSwapchainKHR` and `VkSurfaceKHR` are destroyed while the Win32 `HWND` is still valid.
2. **`ManuallyDrop<Allocator>` vs. `std::optional` / Raw Pointer (`renderer/mod.rs`)**:
   - `gpu_allocator::vulkan::Allocator` borrows/clones `ash::Device` internally and asserts on drop that all allocations were freed, while itself needing to drop *before* `vkDestroyDevice`.
   - In C++, developers typically wrap `VmaAllocator` in a raw handle or `std::optional` and call `vmaDestroyAllocator` inside `~Renderer()`. In Rust, `ManuallyDrop<Allocator>` suppresses automatic field drop with **zero runtime tag overhead** (`sizeof::<ManuallyDrop<T>>() == sizeof::<T>()`), allowing `Renderer::drop` to call `device_wait_idle()`, free child resources, call `ManuallyDrop::drop(&mut self.allocator)`, and finally call `self.ctx.destroy()`.
3. **`unsafe` Containment with Explicit Invariants**:
   - Every `ash` FFI call is `unsafe` because Rust's borrow checker cannot see across the Vulkan C ABI into GPU timelines (e.g., whether a `VkBuffer` is still referenced by an executing `VkCommandBuffer`).
   - All `unsafe` blocks live inside `src/renderer/*` with explicit `// SAFETY:` comments documenting GPU timeline and handle lifetime preconditions, while `src/app.rs`, `src/scene/`, and `src/main.rs` remain 100% safe Rust.

---

## 4. RenderDoc Inspection Checklist

Launch **RenderDoc**, set Executable Path to `d:\projects\my_renderer\target\debug\my_renderer.exe`, leave Command-Line Arguments empty (interactive mode), click **Launch**, and press **F12** (or **PrintScreen**) to capture a frame:

1. **Event Browser — Verify Pure Vulkan 1.3 Dynamic Rendering**:
   - Expand the captured frame: confirm you see `vkCmdPipelineBarrier2` $\to$ `vkCmdBeginRendering` $\to$ `vkCmdEndRendering` $\to$ `vkCmdPipelineBarrier2` $\to$ `vkQueuePresentKHR`, with **zero** `vkCmdBeginRenderPass` calls.
2. **Texture Viewer — Verify Linear vs. sRGB Clear Values**:
   - Select `vkCmdEndRendering` and open the **Texture Viewer** tab on **Color Out 0**.
   - Right-click any pixel on the cobalt-blue canvas: with linear display active, notice the values read `(0.040, 0.100, 0.240, 1.000)`, while the raw 8-bit sRGB bytes match `(56, 89, 134, 255)` (`56 / 255 = 0.220`, `89 / 255 = 0.349`, `134 / 255 = 0.525`), matching our analytical OETF calculation to the exact integer.
3. **Resource Inspector — Verify Swapchain Format & Usage Flags**:
   - Open **Window $\to$ Resource Inspector**, click the Swapchain `Image`, and inspect its creation parameters: confirm `format = VK_FORMAT_B8G8R8A8_SRGB` and `usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT`.

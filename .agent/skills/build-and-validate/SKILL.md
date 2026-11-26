---
name: build-and-validate
description: Compile shaders to SPIR-V, run cargo check/build, execute the renderer briefly in debug mode, and verify zero Vulkan Validation Layer errors or warnings.
---

# Build and Validate Workflow

Run these steps sequentially whenever modifying Rust or shader code:

1. **Compile Shaders**: Run the shader compilation script (or `glslc` / `build.rs`) and verify all `.spv` binaries generate cleanly.
2. **Rust Static Checks**: Run `cargo clippy --all-targets` to catch idiomatic Rust issues and potential bugs.
3. **Runtime Validation Check**:
   - Run the renderer with a short auto-exit flag (e.g., `cargo run -- --frames 5 --headless-or-auto-exit`) with Vulkan Validation Layers enabled.
   - Capture full stdout/stderr.
4. **Analyze Output**:
   - If ANY `VUID-` validation error, warning, or panic occurs, stop immediately, explain the root cause (referencing the exact Vulkan spec rule), fix the code, and re-run this workflow until output is 100% clean.
- **Vulkan 1.3 Only**:
  - MUST use **Dynamic Rendering** (`cmd_begin_rendering` / `vk::RenderingInfo`). NEVER create legacy `VkRenderPass` or `VkFramebuffer`.
  - MUST use **Synchronization2** (`cmd_pipeline_barrier2`, `vk::ImageMemoryBarrier2`) for all pipeline barriers and image layout transitions.
  - Prefer **Buffer Device Address (BDA)** and **Push Constants** for per-draw data where appropriate.
- **Memory Management**: MUST use `gpu-allocator` for all buffer/image allocations. Never hand-roll raw `allocate_memory` sub-allocators.
- **Validation Layers**: Debug builds MUST enable `VK_LAYER_KHRONOS_validation` and attach a debug utils messenger. Any Validation Error or Warning is treated as a hard failure.
- **Shaders**: Write shaders in GLSL (or Slang) under `shaders/` and compile to SPIR-V (`target/shaders/` or via `build.rs`).

## 3. Rust Engineering Standards (For a C++ Developer)

- **Contain `unsafe`**: `ash` calls are `unsafe`. Wrap raw Vulkan handles into clean, safe Rust structs with clear ownership boundaries. Document invariants with `// SAFETY:` comments on every `unsafe` block.
- **Explicit Destruction Order**: Vulkan requires child resources to be destroyed before `ash::Device`. Leverage Rust's struct field drop order (fields drop top-to-bottom) or an explicit `destroy()` / deletion queue, and always call `device_wait_idle()` before teardown.
- **Idiomatic Rust over C++ Habits**: Prefer `enum` + pattern matching, `Result<T, E>` (with `anyhow`/`thiserror`), and Type-State patterns over C++-style class hierarchies or global mutable state.
- **Decoupled Scene Layer**: Keep rendering backend decoupled from scene definitions. Define scene objects, transforms, lights, and materials as `serde`-serializable structs so an LLM can drive them later.

## 4. Pedagogical Collaboration Protocol

The user knows C++ well and is using this project to deeply learn both **Computer Graphics principles** and **Rust design philosophy**.

- Whenever introducing a new Vulkan/CG concept (e.g., Swapchain, Image Layout Transition, Depth Buffer, PBR), briefly explain the **GPU hardware behavior and math** before writing code.
- Whenever using a distinctive Rust pattern (e.g., Lifetimes, `ManuallyDrop`, Type-State, `Arc`/`Mutex`, Trait objects), briefly contrast it with how C++ would handle the same problem.

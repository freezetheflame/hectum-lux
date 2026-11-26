pub mod buffer;
pub mod context;
pub mod depth;
pub mod frame;
pub mod pipeline;
pub mod screenshot;
pub mod shadow;
pub mod swapchain;
pub mod ui;

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use thiserror::Error;

use crate::renderer::buffer::GpuBuffer;
use crate::renderer::context::VulkanContext;
use crate::renderer::depth::DepthTarget;
use crate::renderer::frame::{FrameSync, MAX_FRAMES_IN_FLIGHT};
use crate::renderer::pipeline::{GraphicsPipeline, MeshPushConstants, SceneGpuData};
use crate::renderer::screenshot::PendingScreenshot;
use crate::renderer::shadow::{ShadowPushConstants, ShadowSystem};
use crate::renderer::swapchain::SwapchainState;
use crate::renderer::ui::EguiRenderer;
use crate::scene::SceneConfig;
use crate::scene::mesh::{CpuMesh, PrimitiveKind};

/// Structured domain errors for renderer validation and initialization.
#[derive(Debug, Error)]
pub enum RendererError {
    #[error(
        "Vulkan Validation Layer reported {count} error(s)/warning(s); \
         treated as a hard failure per project rules"
    )]
    ValidationFailure { count: usize },
}

/// Device-local indexed 3D mesh uploaded to GDDR6X VRAM.
struct GpuMesh {
    vertex_buffer: GpuBuffer,
    vertex_addr: vk::DeviceAddress,
    index_buffer: GpuBuffer,
    index_count: u32,
}

/// UI payload prepared for a single frame.
pub struct UiFramePayload<'a> {
    pub textures_delta: &'a egui::TexturesDelta,
    pub clipped_primitives: &'a [egui::ClippedPrimitive],
    pub pixels_per_point: f32,
}

/// High-level safe Vulkan 1.3 3D + Shadow + UI renderer owning all GPU subsystems in order.
pub struct Renderer {
    mesh_pipeline: GraphicsPipeline,
    shadow: ShadowSystem,
    egui_renderer: EguiRenderer,
    meshes: HashMap<PrimitiveKind, GpuMesh>,
    scene_buffers: Vec<GpuBuffer>,
    depth: DepthTarget,
    swapchain: SwapchainState,
    frame_sync: FrameSync,
    allocator: ManuallyDrop<Allocator>,
    ctx: VulkanContext,
    framebuffer_resized: bool,
    rendered_frames: u64,
}

impl Renderer {
    pub fn new(
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let mut ctx = VulkanContext::new(display_handle, window_handle)?;

        let mut allocator = match Allocator::new(&AllocatorCreateDesc {
            instance: ctx.instance.clone(),
            device: ctx.device.clone(),
            physical_device: ctx.physical_device,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        }) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: No child resources exist yet.
                unsafe { ctx.destroy() };
                return Err(anyhow!("failed to initialize gpu-allocator: {err}"));
            }
        };

        struct InitializedSubsystems {
            swapchain: SwapchainState,
            depth: DepthTarget,
            frame_sync: FrameSync,
            scene_buffers: Vec<GpuBuffer>,
            shadow: ShadowSystem,
            mesh_pipeline: GraphicsPipeline,
            egui_renderer: EguiRenderer,
        }

        let init_result = (|| -> Result<InitializedSubsystems> {
            let swapchain = SwapchainState::new(&ctx, width, height)?;
            let depth = DepthTarget::new(&ctx.device, &mut allocator, swapchain.extent)?;
            let frame_sync =
                FrameSync::new(&ctx.device, ctx.queue_family_index, swapchain.images.len())?;

            let mut scene_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
            for slot in 0..MAX_FRAMES_IN_FLIGHT {
                let buf = GpuBuffer::new(
                    &ctx.device,
                    &mut allocator,
                    &format!("scene_gpu_data_{slot}"),
                    std::mem::size_of::<SceneGpuData>() as vk::DeviceSize,
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    MemoryLocation::CpuToGpu,
                )?;
                scene_buffers.push(buf);
            }

            let shadow = ShadowSystem::new(&ctx.device, &mut allocator)?;
            let mesh_pipeline = GraphicsPipeline::new_mesh3d(
                &ctx.device,
                swapchain.format,
                shadow.descriptor_set_layout,
            )?;
            let egui_renderer = EguiRenderer::new(&ctx, &mut allocator, swapchain.format)?;

            Ok(InitializedSubsystems {
                swapchain,
                depth,
                frame_sync,
                scene_buffers,
                shadow,
                mesh_pipeline,
                egui_renderer,
            })
        })();

        match init_result {
            Ok(sub) => Ok(Self {
                mesh_pipeline: sub.mesh_pipeline,
                shadow: sub.shadow,
                egui_renderer: sub.egui_renderer,
                meshes: HashMap::new(),
                scene_buffers: sub.scene_buffers,
                depth: sub.depth,
                swapchain: sub.swapchain,
                frame_sync: sub.frame_sync,
                allocator: ManuallyDrop::new(allocator),
                ctx,
                framebuffer_resized: false,
                rendered_frames: 0,
            }),
            Err(err) => {
                // SAFETY: Initialization aborted; clean up device and instance.
                unsafe {
                    let _ = ctx.device.device_wait_idle();
                }
                drop(allocator);
                // SAFETY: Allocator dropped before `ctx.destroy()`.
                unsafe { ctx.destroy() };
                Err(err)
            }
        }
    }

    pub fn gpu_name(&self) -> &str {
        &self.ctx.device_name
    }

    pub fn notify_resized(&mut self) {
        self.framebuffer_resized = true;
    }

    pub fn rendered_frames(&self) -> u64 {
        self.rendered_frames
    }

    /// Counts active triangles in the current visible scene for HUD telemetry.
    pub fn active_triangle_count(&self, scene: &SceneConfig) -> u32 {
        scene
            .objects
            .iter()
            .filter(|o| o.visible)
            .filter_map(|o| self.meshes.get(&o.primitive))
            .map(|m| m.index_count / 3)
            .sum()
    }

    /// Lazily loads & uploads any requested `PrimitiveKind` mesh to GDDR6X VRAM on first use.
    fn ensure_scene_meshes_uploaded(&mut self, scene: &SceneConfig) -> Result<()> {
        for obj in scene.objects.iter().filter(|o| o.visible) {
            if self.meshes.contains_key(&obj.primitive) {
                continue;
            }
            let kind = obj.primitive;
            let cpu_mesh = CpuMesh::generate(kind)?;
            let label = kind.label();
            let vertex_buffer = GpuBuffer::new_device_local_from_slice(
                &self.ctx,
                &mut self.allocator,
                &format!("mesh_vb_{label}"),
                &cpu_mesh.vertices,
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )?;
            let vertex_addr = vertex_buffer.device_address()?;
            let index_buffer = GpuBuffer::new_device_local_from_slice(
                &self.ctx,
                &mut self.allocator,
                &format!("mesh_ib_{label}"),
                &cpu_mesh.indices,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            let index_count = cpu_mesh.indices.len() as u32;
            self.meshes.insert(
                kind,
                GpuMesh {
                    vertex_buffer,
                    vertex_addr,
                    index_buffer,
                    index_count,
                },
            );
        }
        Ok(())
    }

    /// Renders Pass 0 (Shadow Map) -> Pass 1 (3D Lit Scene) -> Pass 2 (`egui` Studio UI).
    pub fn draw_frame(
        &mut self,
        window_width: u32,
        window_height: u32,
        scene: &SceneConfig,
        ui_payload: Option<UiFramePayload<'_>>,
        capture_screenshot: Option<&Path>,
    ) -> Result<()> {
        if window_width == 0 || window_height == 0 {
            return Ok(());
        }

        self.ensure_scene_meshes_uploaded(scene)?;

        if let Some(ref ui) = ui_payload {
            if !ui.textures_delta.set.is_empty() || !ui.textures_delta.free.is_empty() {
                self.egui_renderer.apply_textures_delta(
                    &self.ctx,
                    &mut self.allocator,
                    ui.textures_delta,
                )?;
            }
        }

        let frame_idx = self.frame_sync.current_frame;
        let in_flight_fence = self.frame_sync.frames[frame_idx].in_flight_fence;
        let image_available_sem = self.frame_sync.frames[frame_idx].image_available_semaphore;
        let cmd = self.frame_sync.frames[frame_idx].command_buffer;

        // 1. Wait for previous GPU frame using this slot to complete.
        // SAFETY: `in_flight_fence` belongs to `self.ctx.device`.
        unsafe {
            self.ctx
                .device
                .wait_for_fences(std::slice::from_ref(&in_flight_fence), true, u64::MAX)
                .context("failed waiting on in_flight_fence")?;
        }

        // 2. Acquire next presentable image from the Swapchain.
        // SAFETY: `image_available_sem` is unsignaled.
        let acquire_result = unsafe {
            self.swapchain.swapchain_loader.acquire_next_image(
                self.swapchain.swapchain,
                u64::MAX,
                image_available_sem,
                vk::Fence::null(),
            )
        };

        let (image_index, acquire_suboptimal) = match acquire_result {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(window_width, window_height)?;
                return Ok(());
            }
            Err(err) => return Err(err).context("failed to acquire swapchain image"),
        };

        // SAFETY: `in_flight_fence` is signaled and safe to reset.
        unsafe {
            self.ctx
                .device
                .reset_fences(std::slice::from_ref(&in_flight_fence))
                .context("failed to reset in_flight_fence")?;
        }

        // Update this frame slot's BDA SceneGpuData buffer.
        let aspect =
            self.swapchain.extent.width as f32 / self.swapchain.extent.height.max(1) as f32;
        let view_proj_mat = scene.camera.view_proj_matrix(aspect);
        let light_vp_mat = scene.sun.light_view_proj_matrix(scene.camera.target);
        let eye = scene.camera.eye_position();
        let sun_dir = scene.sun.direction_to_sun();

        let scene_gpu = SceneGpuData {
            view_proj: view_proj_mat.to_cols_array_2d(),
            light_view_proj: light_vp_mat.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, scene.sun.intensity],
            sun_color: [
                scene.sun.color[0],
                scene.sun.color[1],
                scene.sun.color[2],
                1.0,
            ],
            sky_ambient: [
                scene.sky_ambient[0],
                scene.sky_ambient[1],
                scene.sky_ambient[2],
                1.0,
            ],
            ground_ambient: [
                scene.ground_ambient[0],
                scene.ground_ambient[1],
                scene.ground_ambient[2],
                1.0,
            ],
            render_params: [
                scene.sun.shadow_softness,
                if scene.sun.cast_shadows { 1.0 } else { 0.0 },
                scene.debug_view.shader_id(),
                scene.camera.z_near,
            ],
        };
        self.scene_buffers[frame_idx].write_slice(std::slice::from_ref(&scene_gpu))?;
        let scene_data_addr = self.scene_buffers[frame_idx].device_address()?;

        let img_idx = image_index as usize;
        let swapchain_image = self.swapchain.images[img_idx];
        let swapchain_view = self.swapchain.image_views[img_idx];
        let render_finished_sem = self.frame_sync.render_finished_semaphores[img_idx];
        let shadow_slot = &self.shadow.maps[frame_idx];

        let pending_screenshot = if capture_screenshot.is_some() {
            Some(PendingScreenshot::new(
                &self.ctx.device,
                &mut self.allocator,
                self.swapchain.extent,
                self.swapchain.format,
            )?)
        } else {
            None
        };

        // 3. Begin command buffer recording.
        // SAFETY: `in_flight_fence` guaranteed prior execution on `cmd` finished.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.ctx.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }

        let color_subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let depth_subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        // --- PASS 0: Directional Shadow Map Dynamic Rendering (`2048x2048` D32_SFLOAT) ---
        let shadow_to_write = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            )
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .image(shadow_slot.image)
            .subresource_range(depth_subresource);

        let dep_shadow_write = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&shadow_to_write));

        let shadow_depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(shadow_slot.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE) // Store shadow depths for Pass 1 PCF sampling!
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });

        let shadow_extent = vk::Extent2D {
            width: ShadowSystem::RESOLUTION,
            height: ShadowSystem::RESOLUTION,
        };

        let rendering_shadow = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: shadow_extent,
            })
            .layer_count(1)
            .depth_attachment(&shadow_depth_attachment);

        let viewport_shadow = vk::Viewport {
            x: 0.0,
            y: ShadowSystem::RESOLUTION as f32,
            width: ShadowSystem::RESOLUTION as f32,
            height: -(ShadowSystem::RESOLUTION as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor_shadow = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: shadow_extent,
        };

        // SAFETY: `cmd` is recording and `shadow_slot` image/view are valid.
        unsafe {
            self.ctx
                .device
                .cmd_pipeline_barrier2(cmd, &dep_shadow_write);
            self.ctx
                .device
                .cmd_begin_rendering(cmd, &rendering_shadow);

            if scene.sun.cast_shadows {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow.pipeline,
                );
                self.ctx
                    .device
                    .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport_shadow));
                self.ctx
                    .device
                    .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor_shadow));

                for obj in scene
                    .objects
                    .iter()
                    .filter(|o| o.visible && !o.is_ground_grid)
                {
                    let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                        continue;
                    };
                    let light_mvp = (light_vp_mat * obj.model_matrix()).to_cols_array_2d();
                    let shadow_pcs = ShadowPushConstants {
                        vertex_buffer_addr: gpu_mesh.vertex_addr,
                        light_mvp,
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        gpu_mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.shadow.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&shadow_pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
                }
            }

            self.ctx.device.cmd_end_rendering(cmd);
        }

        // Transition ShadowMap (`ATTACHMENT -> SHADER_READ_ONLY`) + Swapchain Color + Camera Depth!
        let pass1_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(shadow_slot.image)
                .subresource_range(depth_subresource),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(swapchain_image)
                .subresource_range(color_subresource),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(self.depth.image)
                .subresource_range(depth_subresource),
        ];

        let dep_pass1 = vk::DependencyInfo::default().image_memory_barriers(&pass1_barriers);

        // --- PASS 1: 3D Studio Scene Dynamic Rendering (PBR + PCF Soft Shadows) ---
        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(swapchain_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: scene.clear_color_linear,
                },
            });

        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });

        let rendering_3d = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain.extent,
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment))
            .depth_attachment(&depth_attachment);

        let viewport_3d = vk::Viewport {
            x: 0.0,
            y: self.swapchain.extent.height as f32,
            width: self.swapchain.extent.width as f32,
            height: -(self.swapchain.extent.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor_3d = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain.extent,
        };

        // SAFETY: `cmd` is recording; shadow map is in `SHADER_READ_ONLY_OPTIMAL`.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier2(cmd, &dep_pass1);
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_3d);

            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.mesh_pipeline.pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.mesh_pipeline.layout,
                0,
                std::slice::from_ref(&shadow_slot.descriptor_set),
                &[],
            );
            self.ctx
                .device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport_3d));
            self.ctx
                .device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor_3d));

            for obj in scene.objects.iter().filter(|o| o.visible) {
                let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                    continue;
                };

                let pcs = MeshPushConstants {
                    scene_data_addr,
                    vertex_buffer_addr: gpu_mesh.vertex_addr,
                    model: obj.model_matrix().to_cols_array_2d(),
                    base_color_metallic: [
                        obj.base_color[0],
                        obj.base_color[1],
                        obj.base_color[2],
                        obj.metallic,
                    ],
                    material_params: [
                        obj.roughness,
                        if obj.is_ground_grid { 1.0 } else { 0.0 },
                        obj.emissive,
                        obj.pattern.shader_id(),
                    ],
                };

                self.ctx.device.cmd_bind_index_buffer(
                    cmd,
                    gpu_mesh.index_buffer.vk_buffer(),
                    0,
                    vk::IndexType::UINT32,
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.mesh_pipeline.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pcs),
                );
                self.ctx
                    .device
                    .cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
            }

            self.ctx.device.cmd_end_rendering(cmd);
        }

        // --- PASS 2: Studio UI Overlay Dynamic Rendering (`loadOp = LOAD` + Alpha Blend) ---
        if let Some(ref ui) = ui_payload {
            if !ui.clipped_primitives.is_empty() {
                let ui_barrier = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(
                        vk::AccessFlags2::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    )
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(swapchain_image)
                    .subresource_range(color_subresource);
                let dep_ui = vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&ui_barrier));

                // SAFETY: Synchronizes 3D color writes before UI alpha-blended reads/writes.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &dep_ui);
                }

                self.egui_renderer.record_rendering_pass(
                    &self.ctx.device,
                    &mut self.allocator,
                    cmd,
                    frame_idx,
                    swapchain_view,
                    self.swapchain.extent,
                    ui.pixels_per_point,
                    ui.clipped_primitives,
                )?;
            }
        }

        if let Some(ref screenshot) = pending_screenshot {
            screenshot.record_copy_and_transition_to_present(
                &self.ctx.device,
                cmd,
                swapchain_image,
            );
        } else {
            let to_present = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(swapchain_image)
                .subresource_range(color_subresource);

            let dep_to_present = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&to_present));

            // SAFETY: `cmd` is recording and `swapchain_image` is in `COLOR_ATTACHMENT_OPTIMAL`.
            unsafe {
                self.ctx.device.cmd_pipeline_barrier2(cmd, &dep_to_present);
            }
        }

        // SAFETY: All Dynamic Rendering scopes have closed cleanly.
        unsafe {
            self.ctx.device.end_command_buffer(cmd)?;
        }

        // 4. Submit via Vulkan 1.3 `vkQueueSubmit2`.
        let wait_sem_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available_sem)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        let cmd_submit_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal_sem_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(render_finished_sem)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);

        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(std::slice::from_ref(&wait_sem_info))
            .command_buffer_infos(std::slice::from_ref(&cmd_submit_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal_sem_info));

        // SAFETY: Semaphores, command buffer, and unsignaled `in_flight_fence` are valid.
        unsafe {
            self.ctx
                .device
                .queue_submit2(
                    self.ctx.graphics_queue,
                    std::slice::from_ref(&submit_info),
                    in_flight_fence,
                )
                .context("failed to submit command buffer via vkQueueSubmit2")?;
        }

        if let (Some(path), Some(screenshot)) = (capture_screenshot, pending_screenshot) {
            // SAFETY: `in_flight_fence` was just submitted to `graphics_queue`.
            unsafe {
                self.ctx
                    .device
                    .wait_for_fences(std::slice::from_ref(&in_flight_fence), true, u64::MAX)?;
            }
            let save_res = screenshot.save_to_png(path);
            // SAFETY: `in_flight_fence` is signaled.
            unsafe {
                screenshot.destroy(&self.ctx.device, &mut self.allocator);
            }
            save_res?;
        }

        // 5. Present Swapchain image.
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&render_finished_sem))
            .swapchains(std::slice::from_ref(&self.swapchain.swapchain))
            .image_indices(std::slice::from_ref(&image_index));

        // SAFETY: `render_finished_sem` was signaled by `queue_submit2`.
        let present_result = unsafe {
            self.swapchain
                .swapchain_loader
                .queue_present(self.ctx.graphics_queue, &present_info)
        };

        let needs_recreate = match present_result {
            Ok(suboptimal) => suboptimal || acquire_suboptimal || self.framebuffer_resized,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => true,
            Err(err) => return Err(err).context("failed to present swapchain image"),
        };

        if needs_recreate {
            self.framebuffer_resized = false;
            self.recreate_swapchain(window_width, window_height)?;
        }

        self.frame_sync.current_frame = (self.frame_sync.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        self.rendered_frames += 1;

        Ok(())
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        // SAFETY: Wait until all queues are idle before retiring swapchain and depth buffer.
        unsafe {
            self.ctx.device.device_wait_idle()?;
        }
        let prev_format = self.swapchain.format;
        self.swapchain.recreate(&self.ctx, width, height)?;
        self.depth
            .recreate(&self.ctx.device, &mut self.allocator, self.swapchain.extent)?;
        self.frame_sync
            .recreate_present_semaphores(&self.ctx.device, self.swapchain.images.len())?;

        if self.swapchain.format != prev_format {
            // SAFETY: GPU is idle.
            unsafe { self.mesh_pipeline.destroy(&self.ctx.device) };
            self.mesh_pipeline = GraphicsPipeline::new_mesh3d(
                &self.ctx.device,
                self.swapchain.format,
                self.shadow.descriptor_set_layout,
            )?;
            self.egui_renderer
                .recreate_pipeline(&self.ctx.device, self.swapchain.format)?;
        }
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // Explicit Vulkan destruction order:
        // 1. Wait for GPU idle
        // 2. Destroy pipelines, ShadowSystem, EguiRenderer, meshes, scene buffers, and DepthTarget BEFORE allocator!
        // 3. Destroy FrameSync & Swapchain
        // 4. Drop `gpu-allocator` BEFORE destroying `ash::Device`
        // 5. Destroy `VulkanContext`
        // SAFETY: `device_wait_idle` ensures no GPU work is active; all allocations freed before allocator drop.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.mesh_pipeline.destroy(&self.ctx.device);
            self.shadow.destroy(&self.ctx.device, &mut self.allocator);
            self.egui_renderer
                .destroy(&self.ctx.device, &mut self.allocator);
            for (_, mut mesh) in self.meshes.drain() {
                mesh.vertex_buffer
                    .destroy(&self.ctx.device, &mut self.allocator);
                mesh.index_buffer
                    .destroy(&self.ctx.device, &mut self.allocator);
            }
            for mut buf in self.scene_buffers.drain(..) {
                buf.destroy(&self.ctx.device, &mut self.allocator);
            }
            self.depth.destroy(&self.ctx.device, &mut self.allocator);
            self.frame_sync.destroy(&self.ctx.device);
            self.swapchain.destroy(&self.ctx.device);
            ManuallyDrop::drop(&mut self.allocator);
            self.ctx.destroy();
        }
    }
}

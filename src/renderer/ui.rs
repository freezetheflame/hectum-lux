use std::collections::HashMap;

use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::buffer::GpuBuffer;
use crate::renderer::context::VulkanContext;
use crate::renderer::frame::MAX_FRAMES_IN_FLIGHT;
use crate::renderer::pipeline::load_shader_module;

/// GPU vertex matching `EguiVertex` in `shaders/ui.vert` (`20` bytes tightly packed).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UiGpuVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color_rgba: u32,
}

// SAFETY: `UiGpuVertex` is `#[repr(C)]` with 4 `f32`s + 1 `u32` = `20` bytes, `align = 4`, zero padding.
unsafe impl Zeroable for UiGpuVertex {}
// SAFETY: All bit patterns are valid for `f32` and `u32` with zero padding.
unsafe impl Pod for UiGpuVertex {}

/// Push constants for `ui.vert` (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UiPushConstants {
    vertex_buffer_addr: vk::DeviceAddress,
    screen_size_points: [f32; 2],
}

// SAFETY: `UiPushConstants` is `#[repr(C)]`: `u64` (`8`B) + `[f32; 2]` (`8`B) = `16` bytes, zero padding.
unsafe impl Zeroable for UiPushConstants {}
// SAFETY: All bit patterns are valid for `u64` and `f32` with zero padding.
unsafe impl Pod for UiPushConstants {}

struct UiTexture {
    width: u32,
    height: u32,
    rgba_shadow: Vec<u8>,
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
    descriptor_set: vk::DescriptorSet,
}

struct FrameUiMeshBuffers {
    vertex_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
}

struct PreparedDrawCmd {
    texture_id: egui::TextureId,
    scissor: vk::Rect2D,
    first_index: u32,
    index_count: u32,
}

/// Pure Vulkan 1.3 Dynamic Rendering + BDA renderer for `egui` studio overlays.
pub struct EguiRenderer {
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    textures: HashMap<egui::TextureId, UiTexture>,
    frame_buffers: Vec<FrameUiMeshBuffers>,
}

impl EguiRenderer {
    const INITIAL_VERTEX_BYTES: vk::DeviceSize = 256 * 1024;
    const INITIAL_INDEX_BYTES: vk::DeviceSize = 256 * 1024;

    pub fn new(
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        color_format: vk::Format,
    ) -> Result<Self> {
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);

        // SAFETY: `ctx.device` is valid.
        let sampler = unsafe { ctx.device.create_sampler(&sampler_info, None) }
            .context("failed to create egui atlas VkSampler")?;

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);

        let dsl_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));

        // SAFETY: `ctx.device` is valid.
        let descriptor_set_layout =
            unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None) }
                .context("failed to create egui VkDescriptorSetLayout")?;

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 32,
        };
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(32)
            .pool_sizes(std::slice::from_ref(&pool_size));

        // SAFETY: `ctx.device` is valid.
        let descriptor_pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None) }
            .context("failed to create egui VkDescriptorPool")?;

        let (pipeline, pipeline_layout) =
            Self::create_pipeline(&ctx.device, descriptor_set_layout, color_format)?;

        let mut frame_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for slot in 0..MAX_FRAMES_IN_FLIGHT {
            let vertex_buffer = GpuBuffer::new(
                &ctx.device,
                allocator,
                &format!("egui_vbo_{slot}"),
                Self::INITIAL_VERTEX_BYTES,
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                MemoryLocation::CpuToGpu,
            )?;
            let index_buffer = GpuBuffer::new(
                &ctx.device,
                allocator,
                &format!("egui_ibo_{slot}"),
                Self::INITIAL_INDEX_BYTES,
                vk::BufferUsageFlags::INDEX_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
            frame_buffers.push(FrameUiMeshBuffers {
                vertex_buffer,
                index_buffer,
            });
        }

        Ok(Self {
            pipeline,
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            sampler,
            textures: HashMap::new(),
            frame_buffers,
        })
    }

    pub fn recreate_pipeline(
        &mut self,
        device: &ash::Device,
        color_format: vk::Format,
    ) -> Result<()> {
        // SAFETY: Caller waited for `device_wait_idle()`.
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
        }
        let (pipeline, layout) =
            Self::create_pipeline(device, self.descriptor_set_layout, color_format)?;
        self.pipeline = pipeline;
        self.pipeline_layout = layout;
        Ok(())
    }

    fn create_pipeline(
        device: &ash::Device,
        descriptor_set_layout: vk::DescriptorSetLayout,
        color_format: vk::Format,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout)> {
        let vert_module = load_shader_module(device, "ui.vert.spv")?;
        let frag_module = match load_shader_module(device, "ui.frag.spv") {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: Destroy `vert_module` on error path.
                unsafe { device.destroy_shader_module(vert_module, None) };
                return Err(err);
            }
        };

        let result = (|| -> Result<(vk::Pipeline, vk::PipelineLayout)> {
            let pc_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: std::mem::size_of::<UiPushConstants>() as u32,
            };

            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&descriptor_set_layout))
                .push_constant_ranges(std::slice::from_ref(&pc_range));

            // SAFETY: `device` and `descriptor_set_layout` are valid.
            let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
                .context("failed to create egui VkPipelineLayout")?;

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert_module)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag_module)
                    .name(c"main"),
            ];

            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .line_width(1.0)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);

            // Premultiplied alpha blending in linear light space
            let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA);

            let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
                .attachments(std::slice::from_ref(&blend_attachment));

            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(std::slice::from_ref(&color_format));

            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .color_blend_state(&color_blending)
                .dynamic_state(&dynamic_state)
                .layout(layout)
                .push_next(&mut rendering_info);

            // SAFETY: All create-info pointers are valid.
            let pipeline = match unsafe {
                device.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipeline_info),
                    None,
                )
            } {
                Ok(pipes) => pipes[0],
                Err((_, err)) => {
                    // SAFETY: Clean up `layout` on failure.
                    unsafe { device.destroy_pipeline_layout(layout, None) };
                    return Err(err).context("failed to compile egui VkPipeline");
                }
            };

            Ok((pipeline, layout))
        })();

        // SAFETY: `VkShaderModule`s are no longer needed after compilation.
        unsafe {
            device.destroy_shader_module(frag_module, None);
            device.destroy_shader_module(vert_module, None);
        }

        result
    }

    /// Applies `egui::TexturesDelta` (uploading or updating font/icon atlas images) before rendering.
    pub fn apply_textures_delta(
        &mut self,
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        delta: &egui::TexturesDelta,
    ) -> Result<()> {
        for &(tex_id, ref image_delta) in &delta.set {
            let patch_pixels: Vec<u8> = match &image_delta.image {
                egui::ImageData::Color(color_img) => color_img
                    .pixels
                    .iter()
                    .flat_map(|c| c.to_array())
                    .collect(),
                egui::ImageData::Font(font_img) => font_img
                    .srgba_pixels(None)
                    .flat_map(|c| c.to_array())
                    .collect(),
            };
            let patch_w = image_delta.image.width() as u32;
            let patch_h = image_delta.image.height() as u32;

            if let Some([pos_x, pos_y]) = image_delta.pos {
                if let Some(existing) = self.textures.get_mut(&tex_id) {
                    let px = pos_x as u32;
                    let py = pos_y as u32;
                    for row in 0..patch_h {
                        let dst_y = py + row;
                        if dst_y >= existing.height {
                            break;
                        }
                        let dst_start = ((dst_y * existing.width + px) * 4) as usize;
                        let src_start = (row * patch_w * 4) as usize;
                        let row_bytes = (patch_w.min(existing.width - px) * 4) as usize;
                        existing.rgba_shadow[dst_start..dst_start + row_bytes]
                            .copy_from_slice(&patch_pixels[src_start..src_start + row_bytes]);
                    }
                    let full_bytes = existing.rgba_shadow.clone();
                    let w = existing.width;
                    let h = existing.height;
                    let image = existing.image;
                    Self::upload_rgba_to_image(ctx, allocator, image, w, h, &full_bytes, true)?;
                    continue;
                }
            }

            // Full texture creation or replacement
            if let Some(old_tex) = self.textures.remove(&tex_id) {
                // SAFETY: Wait idle before freeing replaced atlas texture.
                unsafe {
                    let _ = ctx.device.device_wait_idle();
                    Self::destroy_ui_texture(&ctx.device, self.descriptor_pool, allocator, old_tex);
                }
            }

            let new_tex = self.create_ui_texture(ctx, allocator, patch_w, patch_h, patch_pixels)?;
            self.textures.insert(tex_id, new_tex);
        }

        if !delta.free.is_empty() {
            // SAFETY: Ensure no in-flight frame still samples textures marked for removal.
            unsafe {
                let _ = ctx.device.device_wait_idle();
            }
            for tex_id in &delta.free {
                if let Some(tex) = self.textures.remove(tex_id) {
                    // SAFETY: GPU is idle.
                    unsafe {
                        Self::destroy_ui_texture(&ctx.device, self.descriptor_pool, allocator, tex);
                    }
                }
            }
        }

        Ok(())
    }

    fn create_ui_texture(
        &self,
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        width: u32,
        height: u32,
        rgba_shadow: Vec<u8>,
    ) -> Result<UiTexture> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .context("failed to create egui atlas VkImage")?;
        // SAFETY: `image` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name: "egui_font_atlas",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Destroy unreferenced `image` on failure.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(anyhow!("failed to allocate egui atlas memory: {err}"));
            }
        };

        // SAFETY: `allocation` matches `image` requirements.
        if let Err(err) =
            unsafe { ctx.device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: Clean up `image`.
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(anyhow!("failed to bind egui atlas memory: {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        // SAFETY: `image` is valid and bound.
        let view = unsafe { ctx.device.create_image_view(&view_info, None) }
            .context("failed to create egui atlas VkImageView")?;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(std::slice::from_ref(&self.descriptor_set_layout));

        // SAFETY: `descriptor_pool` and `descriptor_set_layout` are valid.
        let descriptor_set = unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) }
            .context("failed to allocate egui VkDescriptorSet")?[0];

        let img_info = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        let write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));

        // SAFETY: `descriptor_set`, `view`, and `sampler` are valid.
        unsafe {
            ctx.device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        Self::upload_rgba_to_image(ctx, allocator, image, width, height, &rgba_shadow, false)?;

        Ok(UiTexture {
            width,
            height,
            rgba_shadow,
            image,
            view,
            allocation: Some(allocation),
            descriptor_set,
        })
    }

    fn upload_rgba_to_image(
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        image: vk::Image,
        width: u32,
        height: u32,
        rgba: &[u8],
        was_shader_read: bool,
    ) -> Result<()> {
        let mut staging = GpuBuffer::new(
            &ctx.device,
            allocator,
            "egui_atlas_staging",
            rgba.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        )?;
        staging.write_slice(rgba)?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        // SAFETY: `ctx.device` is valid.
        let cmd_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }?;
        // SAFETY: `ctx.device` is valid.
        let fence = unsafe { ctx.device.create_fence(&vk::FenceCreateInfo::default(), None) }?;

        let upload_res = (|| -> Result<()> {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: `cmd_pool` is valid.
            let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }?[0];

            let subresource = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };

            let old_layout = if was_shader_read {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            };
            let src_stage = if was_shader_read {
                vk::PipelineStageFlags2::FRAGMENT_SHADER
            } else {
                vk::PipelineStageFlags2::TOP_OF_PIPE
            };
            let src_access = if was_shader_read {
                vk::AccessFlags2::SHADER_SAMPLED_READ
            } else {
                vk::AccessFlags2::NONE
            };

            let to_dst = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(image)
                .subresource_range(subresource);

            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });

            let to_shader_read = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(image)
                .subresource_range(subresource);

            let dep1 =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst));
            let dep2 = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&to_shader_read));

            // SAFETY: `cmd`, `staging`, and `image` are valid.
            unsafe {
                ctx.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                ctx.device.cmd_pipeline_barrier2(cmd, &dep1);
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.vk_buffer(),
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&region),
                );
                ctx.device.cmd_pipeline_barrier2(cmd, &dep2);
                ctx.device.end_command_buffer(cmd)?;

                let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
                let submit = vk::SubmitInfo2::default()
                    .command_buffer_infos(std::slice::from_ref(&cmd_info));
                ctx.device.queue_submit2(
                    ctx.graphics_queue,
                    std::slice::from_ref(&submit),
                    fence,
                )?;
                ctx.device
                    .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)?;
            }
            Ok(())
        })();

        // SAFETY: Upload waited on `fence` (or failed before submit).
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_command_pool(cmd_pool, None);
            staging.destroy(&ctx.device, allocator);
        }

        upload_res
    }

    /// Uploads `clipped_primitives` into `frame_idx` host-mapped buffers and records UI draw calls.
    #[allow(clippy::too_many_arguments)]
    pub fn record_rendering_pass(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        target_view: vk::ImageView,
        extent: vk::Extent2D,
        pixels_per_point: f32,
        clipped_primitives: &[egui::ClippedPrimitive],
    ) -> Result<()> {
        if clipped_primitives.is_empty() || extent.width == 0 || extent.height == 0 {
            return Ok(());
        }

        let mut vertices: Vec<UiGpuVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut draw_cmds: Vec<PreparedDrawCmd> = Vec::new();

        for egui::ClippedPrimitive {
            clip_rect,
            primitive,
        } in clipped_primitives
        {
            let egui::epaint::Primitive::Mesh(mesh) = primitive else {
                continue;
            };
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            if !self.textures.contains_key(&mesh.texture_id) {
                continue;
            }

            // Clamp scissor rectangle strictly within [0..extent] to satisfy Vulkan VUID-00595.
            let min_x = ((clip_rect.min.x * pixels_per_point).round() as i32)
                .clamp(0, extent.width as i32) as u32;
            let min_y = ((clip_rect.min.y * pixels_per_point).round() as i32)
                .clamp(0, extent.height as i32) as u32;
            let max_x = ((clip_rect.max.x * pixels_per_point).round() as i32)
                .clamp(min_x as i32, extent.width as i32) as u32;
            let max_y = ((clip_rect.max.y * pixels_per_point).round() as i32)
                .clamp(min_y as i32, extent.height as i32) as u32;

            if max_x <= min_x || max_y <= min_y {
                continue;
            }

            let base_vertex = vertices.len() as u32;
            let first_index = indices.len() as u32;

            for v in &mesh.vertices {
                let [r, g, b, a] = v.color.to_array();
                let packed_rgba = u32::from_le_bytes([r, g, b, a]);
                vertices.push(UiGpuVertex {
                    pos: [v.pos.x, v.pos.y],
                    uv: [v.uv.x, v.uv.y],
                    color_rgba: packed_rgba,
                });
            }

            indices.extend(mesh.indices.iter().map(|&i| base_vertex + i));

            draw_cmds.push(PreparedDrawCmd {
                texture_id: mesh.texture_id,
                scissor: vk::Rect2D {
                    offset: vk::Offset2D {
                        x: min_x as i32,
                        y: min_y as i32,
                    },
                    extent: vk::Extent2D {
                        width: max_x - min_x,
                        height: max_y - min_y,
                    },
                },
                first_index,
                index_count: mesh.indices.len() as u32,
            });
        }

        if draw_cmds.is_empty() {
            return Ok(());
        }

        let needed_vb = (vertices.len() * std::mem::size_of::<UiGpuVertex>()) as vk::DeviceSize;
        let needed_ib = (indices.len() * std::mem::size_of::<u32>()) as vk::DeviceSize;

        let fb = &mut self.frame_buffers[frame_idx];
        if needed_vb > fb.vertex_buffer.size() {
            // SAFETY: `frame_idx` fence was already waited on in `Renderer::draw_frame`.
            unsafe { fb.vertex_buffer.destroy(device, allocator) };
            fb.vertex_buffer = GpuBuffer::new(
                device,
                allocator,
                &format!("egui_vbo_{frame_idx}"),
                needed_vb.next_power_of_two(),
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                MemoryLocation::CpuToGpu,
            )?;
        }
        if needed_ib > fb.index_buffer.size() {
            // SAFETY: `frame_idx` fence was already waited on in `Renderer::draw_frame`.
            unsafe { fb.index_buffer.destroy(device, allocator) };
            fb.index_buffer = GpuBuffer::new(
                device,
                allocator,
                &format!("egui_ibo_{frame_idx}"),
                needed_ib.next_power_of_two(),
                vk::BufferUsageFlags::INDEX_BUFFER,
                MemoryLocation::CpuToGpu,
            )?;
        }

        fb.vertex_buffer.write_slice(&vertices)?;
        fb.index_buffer.write_slice(&indices)?;
        let vb_addr = fb.vertex_buffer.device_address()?;
        let ib_handle = fb.index_buffer.vk_buffer();

        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD) // Composite UI over rendered 3D scene!
            .store_op(vk::AttachmentStoreOp::STORE);

        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment));

        // Standard top-down viewport matching egui logical point coordinates (+Y down).
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };

        let push_constants = UiPushConstants {
            vertex_buffer_addr: vb_addr,
            screen_size_points: [
                extent.width as f32 / pixels_per_point,
                extent.height as f32 / pixels_per_point,
            ],
        };

        // SAFETY: `cmd` is recording, `target_view` is in `COLOR_ATTACHMENT_OPTIMAL`, and buffers are valid.
        unsafe {
            device.cmd_begin_rendering(cmd, &rendering_info);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            device.cmd_bind_index_buffer(cmd, ib_handle, 0, vk::IndexType::UINT32);
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push_constants),
            );

            for draw in &draw_cmds {
                if let Some(tex) = self.textures.get(&draw.texture_id) {
                    device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&draw.scissor));
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        0,
                        std::slice::from_ref(&tex.descriptor_set),
                        &[],
                    );
                    device.cmd_draw_indexed(cmd, draw.index_count, 1, draw.first_index, 0, 0);
                }
            }

            device.cmd_end_rendering(cmd);
        }

        Ok(())
    }

    unsafe fn destroy_ui_texture(
        device: &ash::Device,
        pool: vk::DescriptorPool,
        allocator: &mut Allocator,
        mut tex: UiTexture,
    ) {
        // SAFETY: Caller guarantees GPU idle.
        unsafe {
            let _ = device.free_descriptor_sets(pool, std::slice::from_ref(&tex.descriptor_set));
            device.destroy_image_view(tex.view, None);
            if let Some(alloc) = tex.allocation.take() {
                let _ = allocator.free(alloc);
            }
            device.destroy_image(tex.image, None);
        }
    }

    /// Destroys all UI buffers, atlas textures, descriptor pool/layout, sampler, and pipeline.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed before calling.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle; free allocations before destroying parent handles.
        unsafe {
            for (_, tex) in self.textures.drain() {
                Self::destroy_ui_texture(device, self.descriptor_pool, allocator, tex);
            }
            for mut fb in self.frame_buffers.drain(..) {
                fb.vertex_buffer.destroy(device, allocator);
                fb.index_buffer.destroy(device, allocator);
            }
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
                self.pipeline_layout = vk::PipelineLayout::null();
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.descriptor_pool, None);
                self.descriptor_pool = vk::DescriptorPool::null();
            }
            if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
                self.descriptor_set_layout = vk::DescriptorSetLayout::null();
            }
            if self.sampler != vk::Sampler::null() {
                device.destroy_sampler(self.sampler, None);
                self.sampler = vk::Sampler::null();
            }
        }
    }
}

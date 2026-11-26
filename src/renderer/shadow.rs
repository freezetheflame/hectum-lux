use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::frame::MAX_FRAMES_IN_FLIGHT;
use crate::renderer::pipeline::load_shader_module;

/// Push constants for `shaders/shadow.vert` (`72` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ShadowPushConstants {
    pub vertex_buffer_addr: vk::DeviceAddress,
    pub light_mvp: [[f32; 4]; 4],
}

// SAFETY: `ShadowPushConstants` is `#[repr(C)]` (`u64` 8B + 16x `f32` 64B = `72` bytes, `72 % 8 == 0`, zero padding).
unsafe impl Zeroable for ShadowPushConstants {}
// SAFETY: All bit patterns are valid for `u64` and `f32` with zero padding.
unsafe impl Pod for ShadowPushConstants {}

pub struct ShadowMapSlot {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub descriptor_set: vk::DescriptorSet,
    allocation: Option<Allocation>,
}

/// Manages per-frame `2048x2048` `D32_SFLOAT` directional shadow maps, hardware PCF comparison
/// sampler, and depth-only Vulkan 1.3 Dynamic Rendering pipeline.
pub struct ShadowSystem {
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    pub maps: Vec<ShadowMapSlot>,
}

impl ShadowSystem {
    pub const RESOLUTION: u32 = 2048;
    pub const FORMAT: vk::Format = vk::Format::D32_SFLOAT;

    pub fn new(device: &ash::Device, allocator: &mut Allocator) -> Result<Self> {
        // Hardware 2x2 bilinear depth-comparison sampler (`sampler2DShadow`).
        // `CLAMP_TO_BORDER` + `FLOAT_OPAQUE_WHITE` makes regions outside the shadow frustum evaluate
        // to depth `1.0` (unshadowed), avoiding dark box artifacts on the far floor!
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .compare_enable(true)
            .compare_op(vk::CompareOp::LESS_OR_EQUAL);

        // SAFETY: `device` is valid.
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .context("failed to create shadow comparison VkSampler")?;

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);

        let dsl_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));

        // SAFETY: `device` is valid.
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .context("failed to create shadow VkDescriptorSetLayout")?;

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: MAX_FRAMES_IN_FLIGHT as u32,
        };
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
            .pool_sizes(std::slice::from_ref(&pool_size));

        // SAFETY: `device` is valid.
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .context("failed to create shadow VkDescriptorPool")?;

        let (pipeline, pipeline_layout) = Self::create_depth_only_pipeline(device)?;

        let mut maps = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for slot in 0..MAX_FRAMES_IN_FLIGHT {
            let map_slot = Self::create_shadow_map_slot(
                device,
                allocator,
                descriptor_pool,
                descriptor_set_layout,
                sampler,
                slot,
            )?;
            maps.push(map_slot);
        }

        log::info!(
            "Initialized ShadowSystem: {}x{} D32_SFLOAT ({} in-flight slots, hardware PCF enabled)",
            Self::RESOLUTION,
            Self::RESOLUTION,
            MAX_FRAMES_IN_FLIGHT
        );

        Ok(Self {
            pipeline,
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            sampler,
            maps,
        })
    }

    fn create_depth_only_pipeline(
        device: &ash::Device,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout)> {
        let vert_module = load_shader_module(device, "shadow.vert.spv")?;

        let res = (|| -> Result<(vk::Pipeline, vk::PipelineLayout)> {
            let pc_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: std::mem::size_of::<ShadowPushConstants>() as u32,
            };
            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .push_constant_ranges(std::slice::from_ref(&pc_range));

            // SAFETY: `device` is valid.
            let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
                .context("failed to create shadow VkPipelineLayout")?;

            let vert_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_module)
                .name(c"main");

            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

            // `cull_mode = NONE` guarantees thin open shells (like Utah Teapot's lid/spout) cast
            // watertight shadows; hardware slope-scaled depth bias prevents shadow acne!
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .line_width(1.0)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .depth_bias_enable(true)
                .depth_bias_constant_factor(1.5)
                .depth_bias_slope_factor(2.0);

            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);

            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

            // Depth-only Dynamic Rendering: zero color attachments!
            let mut rendering_info =
                vk::PipelineRenderingCreateInfo::default().depth_attachment_format(Self::FORMAT);

            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(std::slice::from_ref(&vert_stage))
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .depth_stencil_state(&depth_stencil)
                .dynamic_state(&dynamic_state)
                .layout(layout)
                .push_next(&mut rendering_info);

            // SAFETY: All stage and state pointers are valid.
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
                    return Err(err).context("failed to compile shadow depth VkPipeline");
                }
            };

            Ok((pipeline, layout))
        })();

        // SAFETY: `vert_module` is no longer needed once pipeline compilation finishes.
        unsafe {
            device.destroy_shader_module(vert_module, None);
        }

        res
    }

    fn create_shadow_map_slot(
        device: &ash::Device,
        allocator: &mut Allocator,
        pool: vk::DescriptorPool,
        dsl: vk::DescriptorSetLayout,
        sampler: vk::Sampler,
        slot: usize,
    ) -> Result<ShadowMapSlot> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(Self::FORMAT)
            .extent(vk::Extent3D {
                width: Self::RESOLUTION,
                height: Self::RESOLUTION,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `device` is valid.
        let image = unsafe { device.create_image(&image_info, None) }
            .context("failed to create shadow map VkImage")?;
        // SAFETY: `image` belongs to `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name: &format!("shadow_map_{slot}"),
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up `image`.
                unsafe { device.destroy_image(image, None) };
                return Err(anyhow!("failed to allocate shadow map VRAM: {err}"));
            }
        };

        // SAFETY: `allocation` satisfies `image` requirements.
        if let Err(err) =
            unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: Clean up `image`.
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("failed to bind shadow map VRAM: {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(Self::FORMAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        // SAFETY: `image` is bound to valid `D32_SFLOAT` memory.
        let view = unsafe { device.create_image_view(&view_info, None) }
            .context("failed to create shadow map VkImageView")?;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&dsl));

        // SAFETY: `pool` and `dsl` are valid.
        let descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .context("failed to allocate shadow map VkDescriptorSet")?[0];

        let img_info = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        let write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));

        // SAFETY: `descriptor_set`, `view`, and `sampler` are valid.
        unsafe {
            device.update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        Ok(ShadowMapSlot {
            image,
            view,
            descriptor_set,
            allocation: Some(allocation),
        })
    }

    /// Destroys shadow maps, allocations, descriptor pool/layout, sampler, and shadow pipeline.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed before calling.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle; free VRAM allocations before destroying parent handles.
        unsafe {
            for mut slot in self.maps.drain(..) {
                device.destroy_image_view(slot.view, None);
                if let Some(alloc) = slot.allocation.take() {
                    let _ = allocator.free(alloc);
                }
                device.destroy_image(slot.image, None);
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

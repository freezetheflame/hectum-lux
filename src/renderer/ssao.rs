use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::depth::DepthTarget;
use crate::renderer::pipeline::load_shader_module;

/// Push constants for `shaders/ssao.comp` (`96` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SsaoPushConstants {
    pub proj: [[f32; 4]; 4],
    pub unproj: [f32; 4],
    pub params: [f32; 4],
}

// SAFETY: `SsaoPushConstants` is `#[repr(C)]` containing 24 `f32`s (`96` bytes, zero padding).
unsafe impl Zeroable for SsaoPushConstants {}
// SAFETY: All bit patterns are valid for `f32` arrays.
unsafe impl Pod for SsaoPushConstants {}

struct AoImage {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// Manages camera Depth Pre-Pass + Compute Hemisphere SSAO + Depth-Aware Bilateral Blur.
pub struct SsaoSystem {
    pub depth_prepass_pipeline: vk::Pipeline,
    pub depth_prepass_layout: vk::PipelineLayout,

    ssao_comp_pipeline: vk::Pipeline,
    pub ssao_comp_layout: vk::PipelineLayout,
    ssao_dsl: vk::DescriptorSetLayout,
    pub ssao_set: vk::DescriptorSet,

    blur_comp_pipeline: vk::Pipeline,
    pub blur_comp_layout: vk::PipelineLayout,
    blur_dsl: vk::DescriptorSetLayout,
    pub blur_set: vk::DescriptorSet,

    pub runtime_dsl: vk::DescriptorSetLayout,
    pub runtime_set: vk::DescriptorSet,

    descriptor_pool: vk::DescriptorPool,
    depth_sampler: vk::Sampler,
    ao_sampler: vk::Sampler,

    raw_ao: AoImage,
    blurred_ao: AoImage,
    pub extent: vk::Extent2D,
}

impl SsaoSystem {
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        depth_view: vk::ImageView,
        shadow_push_layout: vk::PipelineLayout,
    ) -> Result<Self> {
        // Depth textures (`D32_SFLOAT`) MUST use `NEAREST` when sampled without depth-compare:
        // prevents VUID-04553 AND avoids interpolating foreground/sky depths into mid-air ghosts!
        let depth_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);

        let ao_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);

        // SAFETY: `device` is valid.
        let depth_sampler = unsafe { device.create_sampler(&depth_sampler_info, None) }?;
        // SAFETY: `device` is valid.
        let ao_sampler = unsafe { device.create_sampler(&ao_sampler_info, None) }?;

        let depth_prepass_pipeline =
            Self::create_camera_depth_prepass_pipeline(device, shadow_push_layout)?;

        // 1. Descriptor Set Layouts (`ssao`, `blur`, and Fragment `runtime_dsl`).
        let ssao_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: `device` is valid.
        let ssao_dsl = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ssao_bindings),
                None,
            )
        }?;

        let blur_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: `device` is valid.
        let blur_dsl = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&blur_bindings),
                None,
            )
        }?;

        let runtime_binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        // SAFETY: `device` is valid.
        let runtime_dsl = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(std::slice::from_ref(&runtime_binding)),
                None,
            )
        }?;

        let (ssao_comp_pipeline, ssao_comp_layout) = Self::create_compute_pipeline(
            device,
            "ssao.comp.spv",
            ssao_dsl,
            std::mem::size_of::<SsaoPushConstants>() as u32,
        )?;
        let (blur_comp_pipeline, blur_comp_layout) =
            Self::create_compute_pipeline(device, "ssao_blur.comp.spv", blur_dsl, 0)?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 2,
            },
        ];
        // SAFETY: `device` is valid.
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(3)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;

        let set_layouts = [ssao_dsl, blur_dsl, runtime_dsl];
        // SAFETY: `descriptor_pool` and `set_layouts` are valid.
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }?;
        let ssao_set = sets[0];
        let blur_set = sets[1];
        let runtime_set = sets[2];

        let raw_ao = Self::create_ao_image(
            device,
            allocator,
            "ssao_raw_r8",
            extent,
            vk::Format::R8_UNORM,
        )?;
        let blurred_ao = Self::create_ao_image(
            device,
            allocator,
            "ssao_blurred_rg16f",
            extent,
            vk::Format::R16G16_SFLOAT,
        )?;

        let sys = Self {
            depth_prepass_pipeline,
            depth_prepass_layout: shadow_push_layout,
            ssao_comp_pipeline,
            ssao_comp_layout,
            ssao_dsl,
            ssao_set,
            blur_comp_pipeline,
            blur_comp_layout,
            blur_dsl,
            blur_set,
            runtime_dsl,
            runtime_set,
            descriptor_pool,
            depth_sampler,
            ao_sampler,
            raw_ao,
            blurred_ao,
            extent,
        };
        sys.write_descriptors(device, depth_view);
        Ok(sys)
    }

    pub fn resize(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        depth_view: vk::ImageView,
    ) -> Result<()> {
        // SAFETY: Caller waited for `device_wait_idle()`.
        unsafe {
            Self::destroy_ao_image(device, allocator, &mut self.raw_ao);
            Self::destroy_ao_image(device, allocator, &mut self.blurred_ao);
        }
        self.raw_ao = Self::create_ao_image(
            device,
            allocator,
            "ssao_raw_r8",
            extent,
            vk::Format::R8_UNORM,
        )?;
        self.blurred_ao = Self::create_ao_image(
            device,
            allocator,
            "ssao_blurred_rg16f",
            extent,
            vk::Format::R16G16_SFLOAT,
        )?;
        self.extent = extent;
        self.write_descriptors(device, depth_view);
        Ok(())
    }

    /// Records Compute SSAO + Bilateral Blur after the camera Depth Pre-Pass has written `depth_image`.
    pub fn record_compute_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        depth_image: vk::Image,
        pcs: &SsaoPushConstants,
    ) {
        let color_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let depth_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        // Transition depth -> SHADER_READ_ONLY_OPTIMAL, raw_ao & blurred_ao -> GENERAL
        let pre_ssao = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(depth_image)
                .subresource_range(depth_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.raw_ao.image)
                .subresource_range(color_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.blurred_ao.image)
                .subresource_range(color_sub),
        ];

        // Between `ssao.comp` and `ssao_blur.comp`: `raw_ao` GENERAL -> SHADER_READ_ONLY_OPTIMAL
        let raw_to_read = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(self.raw_ao.image)
            .subresource_range(color_sub);

        // After `ssao_blur.comp`: `blurred_ao` GENERAL -> FRAGMENT SHADER_READ_ONLY_OPTIMAL,
        // and `depth_image` SHADER_READ_ONLY_OPTIMAL -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL for Pass 1!
        let post_blur = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(self.blurred_ao.image)
                .subresource_range(color_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(depth_image)
                .subresource_range(depth_sub),
        ];

        let gx = self.extent.width.div_ceil(8);
        let gy = self.extent.height.div_ceil(8);

        // SAFETY: `cmd` is recording; descriptor sets and images are valid.
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pre_ssao),
            );

            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ssao_comp_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.ssao_comp_layout,
                0,
                std::slice::from_ref(&self.ssao_set),
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.ssao_comp_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(pcs),
            );
            device.cmd_dispatch(cmd, gx, gy, 1);

            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&raw_to_read)),
            );

            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.blur_comp_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.blur_comp_layout,
                0,
                std::slice::from_ref(&self.blur_set),
                &[],
            );
            device.cmd_dispatch(cmd, gx, gy, 1);

            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&post_blur),
            );
        }
    }

    fn write_descriptors(&self, device: &ash::Device, depth_view: vk::ImageView) {
        let depth_info = vk::DescriptorImageInfo::default()
            .sampler(self.depth_sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let raw_storage_info = vk::DescriptorImageInfo::default()
            .image_view(self.raw_ao.view)
            .image_layout(vk::ImageLayout::GENERAL);
        let raw_sampled_info = vk::DescriptorImageInfo::default()
            .sampler(self.ao_sampler)
            .image_view(self.raw_ao.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let blur_storage_info = vk::DescriptorImageInfo::default()
            .image_view(self.blurred_ao.view)
            .image_layout(vk::ImageLayout::GENERAL);
        let blur_sampled_info = vk::DescriptorImageInfo::default()
            .sampler(self.ao_sampler)
            .image_view(self.blurred_ao.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.ssao_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&depth_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.ssao_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&raw_storage_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&depth_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&raw_sampled_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&blur_storage_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.runtime_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&blur_sampled_info)),
        ];

        // SAFETY: All sets, views, and sampler are valid.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }
    }

    fn create_camera_depth_prepass_pipeline(
        device: &ash::Device,
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline> {
        let vert_module = load_shader_module(device, "shadow.vert.spv")?;

        let res = {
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

            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .line_width(1.0)
                .cull_mode(vk::CullModeFlags::BACK)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);

            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(DepthTarget::FORMAT);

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

            // SAFETY: Valid pointers and `layout`.
            match unsafe {
                device.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipeline_info),
                    None,
                )
            } {
                Ok(pipes) => Ok(pipes[0]),
                Err((_, err)) => Err(err).context("failed to compile camera depth prepass pipeline"),
            }
        };

        // SAFETY: `vert_module` no longer needed.
        unsafe {
            device.destroy_shader_module(vert_module, None);
        }
        res
    }

    fn create_compute_pipeline(
        device: &ash::Device,
        spv_name: &str,
        dsl: vk::DescriptorSetLayout,
        push_bytes: u32,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout)> {
        let module = load_shader_module(device, spv_name)?;
        let res = (|| -> Result<(vk::Pipeline, vk::PipelineLayout)> {
            let pc_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: push_bytes,
            };
            let mut layout_info =
                vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&dsl));
            if push_bytes > 0 {
                layout_info =
                    layout_info.push_constant_ranges(std::slice::from_ref(&pc_range));
            }
            // SAFETY: Valid device and dsl.
            let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            // SAFETY: Valid stage and layout.
            let pipe = match unsafe {
                device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&info),
                    None,
                )
            } {
                Ok(p) => p[0],
                Err((_, err)) => {
                    // SAFETY: Clean up `layout`.
                    unsafe { device.destroy_pipeline_layout(layout, None) };
                    return Err(err).context("failed to compile SSAO compute pipeline");
                }
            };
            Ok((pipe, layout))
        })();
        // SAFETY: `module` no longer needed.
        unsafe {
            device.destroy_shader_module(module, None);
        }
        res
    }

    fn create_ao_image(
        device: &ash::Device,
        allocator: &mut Allocator,
        name: &str,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<AoImage> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `device` is valid.
        let image = unsafe { device.create_image(&info, None) }?;
        // SAFETY: `image` belongs to `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };

        let alloc = match allocator.allocate(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up `image`.
                unsafe { device.destroy_image(image, None) };
                return Err(anyhow!("failed to allocate '{name}': {err}"));
            }
        };

        // SAFETY: `alloc` satisfies `image` requirements.
        if let Err(err) =
            unsafe { device.bind_image_memory(image, alloc.memory(), alloc.offset()) }
        {
            let _ = allocator.free(alloc);
            // SAFETY: Clean up `image`.
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("failed to bind '{name}': {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound.
        let view = unsafe { device.create_image_view(&view_info, None) }?;

        Ok(AoImage {
            image,
            view,
            allocation: Some(alloc),
        })
    }

    unsafe fn destroy_ao_image(
        device: &ash::Device,
        allocator: &mut Allocator,
        img: &mut AoImage,
    ) {
        // SAFETY: Caller guarantees GPU idle.
        unsafe {
            if img.view != vk::ImageView::null() {
                device.destroy_image_view(img.view, None);
                img.view = vk::ImageView::null();
            }
            if let Some(alloc) = img.allocation.take() {
                let _ = allocator.free(alloc);
            }
            if img.image != vk::Image::null() {
                device.destroy_image(img.image, None);
                img.image = vk::Image::null();
            }
        }
    }

    /// Destroys SSAO images, pipelines, descriptor pool/layouts, and sampler.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed before calling.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle. Note `depth_prepass_layout` is borrowed from `ShadowSystem`, not owned here!
        unsafe {
            Self::destroy_ao_image(device, allocator, &mut self.raw_ao);
            Self::destroy_ao_image(device, allocator, &mut self.blurred_ao);
            device.destroy_pipeline(self.depth_prepass_pipeline, None);
            device.destroy_pipeline(self.ssao_comp_pipeline, None);
            device.destroy_pipeline_layout(self.ssao_comp_layout, None);
            device.destroy_pipeline(self.blur_comp_pipeline, None);
            device.destroy_pipeline_layout(self.blur_comp_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.ssao_dsl, None);
            device.destroy_descriptor_set_layout(self.blur_dsl, None);
            device.destroy_descriptor_set_layout(self.runtime_dsl, None);
            device.destroy_sampler(self.depth_sampler, None);
            device.destroy_sampler(self.ao_sampler, None);
        }
    }
}

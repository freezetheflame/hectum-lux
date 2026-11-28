use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::pipeline::load_shader_module;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PostPushConstants {
    params: [f32; 4],
}

// SAFETY: `PostPushConstants` is `#[repr(C)]` containing solely `[f32; 4]` (`16` bytes, zero padding).
unsafe impl Zeroable for PostPushConstants {}
// SAFETY: All bit patterns are valid for `f32` arrays.
unsafe impl Pod for PostPushConstants {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct TonemapPushConstants {
    params: [f32; 4],
    lens_params: [f32; 4],
    style_params: [f32; 4],
}

// SAFETY: `TonemapPushConstants` is `#[repr(C)]` containing solely `[f32; 4]` arrays (`48` bytes, zero padding).
unsafe impl Zeroable for TonemapPushConstants {}
// SAFETY: All bit patterns are valid for `f32` arrays.
unsafe impl Pod for TonemapPushConstants {}

struct Rgba16Image {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
    extent: vk::Extent2D,
}

impl Rgba16Image {
    fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        name: &str,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        Self::new_with_samples(
            device,
            allocator,
            name,
            extent,
            usage,
            vk::SampleCountFlags::TYPE_1,
        )
    }

    fn new_with_samples(
        device: &ash::Device,
        allocator: &mut Allocator,
        name: &str,
        extent: vk::Extent2D,
        usage: vk::ImageUsageFlags,
        samples: vk::SampleCountFlags,
    ) -> Result<Self> {
        let safe_extent = vk::Extent2D {
            width: extent.width.max(1),
            height: extent.height.max(1),
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(PostProcessSystem::HDR_FORMAT)
            .extent(vk::Extent3D {
                width: safe_extent.width,
                height: safe_extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `device` is valid.
        let image = unsafe { device.create_image(&info, None) }
            .with_context(|| format!("failed to create HDR VkImage '{name}'"))?;
        // SAFETY: `image` belongs to `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: Clean up unbound image.
                unsafe { device.destroy_image(image, None) };
                return Err(anyhow!("failed to allocate HDR image '{name}': {err}"));
            }
        };

        // SAFETY: `allocation` satisfies `image` requirements.
        if let Err(err) =
            unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: Clean up image.
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("failed to bind HDR image '{name}': {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(PostProcessSystem::HDR_FORMAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                let _ = allocator.free(allocation);
                // SAFETY: Clean up image.
                unsafe { device.destroy_image(image, None) };
                return Err(err).with_context(|| format!("failed to create view for '{name}'"));
            }
        };

        Ok(Self {
            image,
            view,
            allocation: Some(allocation),
            extent: safe_extent,
        })
    }

    unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: Caller guarantees GPU idle.
        unsafe {
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
                self.view = vk::ImageView::null();
            }
            if let Some(alloc) = self.allocation.take() {
                let _ = allocator.free(alloc);
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
                self.image = vk::Image::null();
            }
        }
    }
}

/// Real-Time HDR (`R16G16B16A16_SFLOAT`) + 4x MSAA Resolve + Compute Gaussian Bloom + ACES/GT Tonemap pipeline.
pub struct PostProcessSystem {
    hdr_scene: Rgba16Image,
    hdr_msaa: Rgba16Image,
    bloom_a: Rgba16Image,
    bloom_b: Rgba16Image,
    sampler: vk::Sampler,
    depth_sampler: vk::Sampler,
    descriptor_pool: vk::DescriptorPool,
    compute_dsl: vk::DescriptorSetLayout,
    tonemap_dsl: vk::DescriptorSetLayout,
    extract_set: vk::DescriptorSet,
    blur_h_set: vk::DescriptorSet,
    blur_v_set: vk::DescriptorSet,
    tonemap_set: vk::DescriptorSet,
    compute_layout: vk::PipelineLayout,
    extract_pipeline: vk::Pipeline,
    blur_pipeline: vk::Pipeline,
    tonemap_layout: vk::PipelineLayout,
    tonemap_pipeline: vk::Pipeline,
}

impl PostProcessSystem {
    pub const HDR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        swapchain_format: vk::Format,
        depth_view: vk::ImageView,
    ) -> Result<Self> {
        let half_extent = vk::Extent2D {
            width: (extent.width / 2).max(1),
            height: (extent.height / 2).max(1),
        };

        let hdr_scene = Rgba16Image::new(
            device,
            allocator,
            "hdr_scene_target",
            extent,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE,
        )?;
        let hdr_msaa = Rgba16Image::new_with_samples(
            device,
            allocator,
            "hdr_scene_msaa4x",
            extent,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::SampleCountFlags::TYPE_4,
        )?;
        let bloom_a = Rgba16Image::new(
            device,
            allocator,
            "bloom_ping",
            half_extent,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let bloom_b = Rgba16Image::new(
            device,
            allocator,
            "bloom_pong",
            half_extent,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: `device` is valid.
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }?;

        let depth_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: `device` is valid; NEAREST filter satisfies `D32_SFLOAT` sampling without compare.
        let depth_sampler = unsafe { device.create_sampler(&depth_sampler_info, None) }?;

        let compute_bindings = [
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
        let compute_dsl = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&compute_bindings),
                None,
            )
        }?;

        let tonemap_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        // SAFETY: `device` is valid.
        let tonemap_dsl = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&tonemap_bindings),
                None,
            )
        }?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 6,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 3,
            },
        ];
        // SAFETY: `device` is valid.
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;

        let dsls = [compute_dsl, compute_dsl, compute_dsl, tonemap_dsl];
        // SAFETY: `descriptor_pool` has capacity for 4 sets.
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&dsls),
            )
        }?;
        let extract_set = sets[0];
        let blur_h_set = sets[1];
        let blur_v_set = sets[2];
        let tonemap_set = sets[3];

        let compute_push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<PostPushConstants>() as u32,
        };
        // SAFETY: `device` and `compute_dsl` are valid.
        let compute_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&compute_dsl))
                    .push_constant_ranges(std::slice::from_ref(&compute_push)),
                None,
            )
        }?;

        let extract_pipeline = create_compute_pipeline(device, compute_layout, "bloom_extract.comp.spv")?;
        let blur_pipeline = create_compute_pipeline(device, compute_layout, "bloom_blur.comp.spv")?;

        let tonemap_push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<TonemapPushConstants>() as u32,
        };
        // SAFETY: `device` and `tonemap_dsl` are valid.
        let tonemap_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&tonemap_dsl))
                    .push_constant_ranges(std::slice::from_ref(&tonemap_push)),
                None,
            )
        }?;
        let tonemap_pipeline = create_tonemap_pipeline(device, tonemap_layout, swapchain_format)?;

        let system = Self {
            hdr_scene,
            hdr_msaa,
            bloom_a,
            bloom_b,
            sampler,
            depth_sampler,
            descriptor_pool,
            compute_dsl,
            tonemap_dsl,
            extract_set,
            blur_h_set,
            blur_v_set,
            tonemap_set,
            compute_layout,
            extract_pipeline,
            blur_pipeline,
            tonemap_layout,
            tonemap_pipeline,
        };
        system.update_descriptors(device, depth_view);

        log::info!(
            "Initialized PostProcessSystem: {}x{} R16G16B16A16_SFLOAT HDR + {}x{} Compute Bloom + ACES Tonemap",
            extent.width,
            extent.height,
            half_extent.width,
            half_extent.height
        );
        Ok(system)
    }

    pub fn hdr_image(&self) -> vk::Image {
        self.hdr_scene.image
    }

    pub fn hdr_view(&self) -> vk::ImageView {
        self.hdr_scene.view
    }

    pub fn hdr_msaa_image(&self) -> vk::Image {
        self.hdr_msaa.image
    }

    pub fn hdr_msaa_view(&self) -> vk::ImageView {
        self.hdr_msaa.view
    }

    fn update_descriptors(&self, device: &ash::Device, depth_view: vk::ImageView) {
        let hdr_sample = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.hdr_scene.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let bloom_a_sample = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.bloom_a.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let bloom_b_sample = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.bloom_b.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let depth_sample = vk::DescriptorImageInfo::default()
            .sampler(self.depth_sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let bloom_a_store = vk::DescriptorImageInfo::default()
            .image_view(self.bloom_a.view)
            .image_layout(vk::ImageLayout::GENERAL);
        let bloom_b_store = vk::DescriptorImageInfo::default()
            .image_view(self.bloom_b.view)
            .image_layout(vk::ImageLayout::GENERAL);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.extract_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&hdr_sample)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.extract_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&bloom_a_store)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_h_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&bloom_a_sample)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_h_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&bloom_b_store)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_v_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&bloom_b_sample)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.blur_v_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&bloom_a_store)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.tonemap_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&hdr_sample)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.tonemap_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&bloom_a_sample)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.tonemap_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&depth_sample)),
        ];

        // SAFETY: All image views and descriptor sets are valid.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }
    }

    pub fn resize(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        depth_view: vk::ImageView,
    ) -> Result<()> {
        let half_extent = vk::Extent2D {
            width: (extent.width / 2).max(1),
            height: (extent.height / 2).max(1),
        };
        // SAFETY: Caller waited for `device_wait_idle()`.
        unsafe {
            self.hdr_scene.destroy(device, allocator);
            self.hdr_msaa.destroy(device, allocator);
            self.bloom_a.destroy(device, allocator);
            self.bloom_b.destroy(device, allocator);
        }
        self.hdr_scene = Rgba16Image::new(
            device,
            allocator,
            "hdr_scene_target",
            extent,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE,
        )?;
        self.hdr_msaa = Rgba16Image::new_with_samples(
            device,
            allocator,
            "hdr_scene_msaa4x",
            extent,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::SampleCountFlags::TYPE_4,
        )?;
        self.bloom_a = Rgba16Image::new(
            device,
            allocator,
            "bloom_ping",
            half_extent,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        self.bloom_b = Rgba16Image::new(
            device,
            allocator,
            "bloom_pong",
            half_extent,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        self.update_descriptors(device, depth_view);
        Ok(())
    }

    pub fn recreate_tonemap_pipeline(
        &mut self,
        device: &ash::Device,
        swapchain_format: vk::Format,
    ) -> Result<()> {
        // SAFETY: Caller guarantees GPU idle.
        unsafe {
            device.destroy_pipeline(self.tonemap_pipeline, None);
        }
        self.tonemap_pipeline =
            create_tonemap_pipeline(device, self.tonemap_layout, swapchain_format)?;
        Ok(())
    }

    /// Runs Compute Bloom Extract -> 2× Separable Gaussian Blur -> ACES Filmic Tonemap into `swapchain_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_bloom_and_tonemap(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        swapchain_image: vk::Image,
        swapchain_view: vk::ImageView,
        swapchain_extent: vk::Extent2D,
        depth_image: vk::Image,
        hdr_from_compute: bool,
        bloom_enabled: bool,
        bloom_threshold: f32,
        bloom_intensity: f32,
        exposure: f32,
        vignette: f32,
        dof_strength: f32,
        dof_focus_dist: f32,
        debug_mode: f32,
        anime_tonemap: bool,
    ) {
        let color_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let bw = self.bloom_a.extent.width;
        let bh = self.bloom_a.extent.height;
        let gx = bw.div_ceil(8);
        let gy = bh.div_ceil(8);

        let run_bloom = bloom_enabled && debug_mode < 0.5;
        let (hdr_src_stage, hdr_src_access, hdr_old_layout) = if hdr_from_compute {
            (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::ImageLayout::GENERAL,
            )
        } else {
            (
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )
        };

        // SAFETY: `cmd` is recording; `hdr_scene` just finished either raster or compute path tracing.
        unsafe {
            let start_barriers = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(hdr_src_stage)
                    .src_access_mask(hdr_src_access)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    )
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(hdr_old_layout)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.hdr_scene.image)
                    .subresource_range(color_sub),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(self.bloom_a.image)
                    .subresource_range(color_sub),
            ];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&start_barriers),
            );

            if run_bloom {
                // 1. Soft-Knee Bright Extract (HDR -> half-res bloom_a)
                let extract_pcs = PostPushConstants {
                    params: [bloom_threshold, 0.55, 0.0, 0.0],
                };
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.extract_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.compute_layout,
                    0,
                    std::slice::from_ref(&self.extract_set),
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.compute_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&extract_pcs),
                );
                device.cmd_dispatch(cmd, gx, gy, 1);

                // 2. Two iterations of Separable 9-tap Gaussian Blur (bloom_a <-> bloom_b)
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.blur_pipeline,
                );
                let inv_bw = 1.0 / bw.max(1) as f32;
                let inv_bh = 1.0 / bh.max(1) as f32;

                for iter in 0..2 {
                    let spread = if iter == 0 { 1.0 } else { 1.8 };
                    let to_h = [
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(self.bloom_a.image)
                            .subresource_range(color_sub),
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(vk::AccessFlags2::NONE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .image(self.bloom_b.image)
                            .subresource_range(color_sub),
                    ];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_h),
                    );

                    let h_pcs = PostPushConstants {
                        params: [inv_bw * spread, 0.0, 0.0, 0.0],
                    };
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.compute_layout,
                        0,
                        std::slice::from_ref(&self.blur_h_set),
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.compute_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&h_pcs),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    let to_v = [
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(self.bloom_b.image)
                            .subresource_range(color_sub),
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .image(self.bloom_a.image)
                            .subresource_range(color_sub),
                    ];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_v),
                    );

                    let v_pcs = PostPushConstants {
                        params: [0.0, inv_bh * spread, 0.0, 0.0],
                    };
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.compute_layout,
                        0,
                        std::slice::from_ref(&self.blur_v_set),
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.compute_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&v_pcs),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);
                }
            }

            // 3. Transition bloom_a -> SHADER_READ_ONLY_OPTIMAL, swapchain -> COLOR_ATTACHMENT_OPTIMAL,
            //    and (in raster mode) depth_image -> SHADER_READ_ONLY_OPTIMAL for Depth-of-Field!
            let depth_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let mut end_barriers = vec![
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.bloom_a.image)
                    .subresource_range(color_sub),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(swapchain_image)
                    .subresource_range(color_sub),
            ];
            let (depth_src_stage, depth_src_access, depth_old_layout) = if hdr_from_compute {
                (
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::ImageLayout::UNDEFINED,
                )
            } else {
                (
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                )
            };
            end_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(depth_src_stage)
                    .src_access_mask(depth_src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(depth_old_layout)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(depth_image)
                    .subresource_range(depth_sub),
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&end_barriers),
            );

            // 4. Full-screen ACES Filmic Tonemap + DoF + Vignette Pass -> Swapchain (`B8G8R8A8_SRGB`)
            let color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(swapchain_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE);

            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: swapchain_extent,
            };
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: swapchain_extent.width as f32,
                height: swapchain_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let rendering_info = vk::RenderingInfo::default()
                .render_area(scissor)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_attachment));

            device.cmd_begin_rendering(cmd, &rendering_info);
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_layout,
                0,
                std::slice::from_ref(&self.tonemap_set),
                &[],
            );
            device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));

            let tone_pcs = TonemapPushConstants {
                params: [
                    exposure,
                    bloom_intensity,
                    if run_bloom { 1.0 } else { 0.0 },
                    debug_mode,
                ],
                lens_params: [
                    vignette,
                    dof_strength,
                    dof_focus_dist,
                    if hdr_from_compute { 0.0 } else { 1.0 },
                ],
                style_params: [if anime_tonemap { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            };
            device.cmd_push_constants(
                cmd,
                self.tonemap_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&tone_pcs),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }

    /// Destroys all post-process pipelines, descriptors, samplers, and HDR/bloom images.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle.
        unsafe {
            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline_layout(self.tonemap_layout, None);
            device.destroy_pipeline(self.blur_pipeline, None);
            device.destroy_pipeline(self.extract_pipeline, None);
            device.destroy_pipeline_layout(self.compute_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.tonemap_dsl, None);
            device.destroy_descriptor_set_layout(self.compute_dsl, None);
            device.destroy_sampler(self.depth_sampler, None);
            device.destroy_sampler(self.sampler, None);
            self.bloom_b.destroy(device, allocator);
            self.bloom_a.destroy(device, allocator);
            self.hdr_msaa.destroy(device, allocator);
            self.hdr_scene.destroy(device, allocator);
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv_name: &str,
) -> Result<vk::Pipeline> {
    let module = load_shader_module(device, spv_name)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: `module` and `layout` are valid.
    let res = unsafe {
        device.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    };
    // SAFETY: Module no longer needed after compilation.
    unsafe { device.destroy_shader_module(module, None) };
    match res {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, err)) => Err(err).with_context(|| format!("failed to compile '{spv_name}'")),
    }
}

fn create_tonemap_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    swapchain_format: vk::Format,
) -> Result<vk::Pipeline> {
    let vert = load_shader_module(device, "tonemap.vert.spv")?;
    let frag = match load_shader_module(device, "tonemap.frag.spv") {
        Ok(m) => m,
        Err(err) => {
            // SAFETY: Clean up vertex module on error.
            unsafe { device.destroy_shader_module(vert, None) };
            return Err(err);
        }
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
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
        .cull_mode(vk::CullModeFlags::NONE);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let color_blend_att = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_att));
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(std::slice::from_ref(&swapchain_format));

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering);

    // SAFETY: All create-info pointers are valid.
    let res = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    };
    // SAFETY: Modules no longer needed after compilation.
    unsafe {
        device.destroy_shader_module(frag, None);
        device.destroy_shader_module(vert, None);
    }

    match res {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, err)) => Err(err).context("failed to compile tonemap VkPipeline"),
    }
}

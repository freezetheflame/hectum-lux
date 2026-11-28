use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::buffer::GpuBuffer;
use crate::renderer::context::VulkanContext;
use crate::renderer::depth::DepthTarget;
use crate::renderer::pipeline::load_shader_module;
use crate::scene::EnvironmentPreset;
use crate::scene::hdr_loader::load_radiance_hdr;

/// Push constants for `skybox.vert` + `skybox.frag` (`96` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SkyboxPushConstants {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub env_params: [f32; 4],
}

// SAFETY: `SkyboxPushConstants` is `#[repr(C)]` containing 24 `f32`s (`96` bytes, zero padding).
unsafe impl Zeroable for SkyboxPushConstants {}
// SAFETY: All bit patterns are valid for `f32` arrays.
unsafe impl Pod for SkyboxPushConstants {}

struct GpuImage {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// Manages Vulkan 1.3 Compute-baked Split-Sum IBL resources (`Irradiance Cubemap`, 7-Mip
/// `Prefiltered Specular Cubemap`, `2D BRDF LUT`) and the Early-Z HDR Skybox graphics pipeline.
pub struct IblSystem {
    pub runtime_dsl: vk::DescriptorSetLayout,
    pub runtime_set: vk::DescriptorSet,
    runtime_pool: vk::DescriptorPool,

    pub skybox_pipeline: vk::Pipeline,
    pub skybox_pipeline_msaa: vk::Pipeline,
    pub skybox_layout: vk::PipelineLayout,

    irradiance_comp_pipeline: vk::Pipeline,
    irradiance_comp_layout: vk::PipelineLayout,
    prefilter_comp_pipeline: vk::Pipeline,
    prefilter_comp_layout: vk::PipelineLayout,
    bake_env_dsl: vk::DescriptorSetLayout,

    cubemap_sampler: vk::Sampler,
    lut_sampler: vk::Sampler,

    brdf_lut: GpuImage,
    irradiance_cube: GpuImage,
    prefiltered_cube: GpuImage,

    active_preset: Option<EnvironmentPreset>,
}

impl IblSystem {
    const BRDF_LUT_SIZE: u32 = 256;
    const IRRADIANCE_SIZE: u32 = 64;
    const PREFILTER_BASE_SIZE: u32 = 512;
    pub const PREFILTER_MIP_LEVELS: u32 = 7; // 512, 256, 128, 64, 32, 16, 8

    pub fn new(
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        color_format: vk::Format,
    ) -> Result<Self> {
        let cubemap_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(Self::PREFILTER_MIP_LEVELS as f32);

        // SAFETY: `ctx.device` is valid.
        let cubemap_sampler = unsafe { ctx.device.create_sampler(&cubemap_sampler_info, None) }
            .context("failed to create IBL cubemap VkSampler")?;

        let lut_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);

        // SAFETY: `ctx.device` is valid.
        let lut_sampler = unsafe { ctx.device.create_sampler(&lut_sampler_info, None) }
            .context("failed to create BRDF LUT VkSampler")?;

        // 1. Allocate persistent GPU IBL textures (`BRDF LUT`, `Irradiance Cube`, `Prefiltered Cube`).
        let brdf_lut = Self::create_image_2d_or_cube(
            &ctx.device,
            allocator,
            "ibl_brdf_lut_rg16f",
            vk::Format::R16G16_SFLOAT,
            Self::BRDF_LUT_SIZE,
            Self::BRDF_LUT_SIZE,
            1,
            false,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;

        let irradiance_cube = Self::create_image_2d_or_cube(
            &ctx.device,
            allocator,
            "ibl_irradiance_cube_rgba16f",
            vk::Format::R16G16B16A16_SFLOAT,
            Self::IRRADIANCE_SIZE,
            Self::IRRADIANCE_SIZE,
            1,
            true,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;

        let prefiltered_cube = Self::create_image_2d_or_cube(
            &ctx.device,
            allocator,
            "ibl_prefiltered_cube_rgba16f",
            vk::Format::R16G16B16A16_SFLOAT,
            Self::PREFILTER_BASE_SIZE,
            Self::PREFILTER_BASE_SIZE,
            Self::PREFILTER_MIP_LEVELS,
            true,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;

        // 2. Bake the environment-independent 2D Split-Sum BRDF LUT once via Compute Shader!
        Self::bake_brdf_lut_once(ctx, brdf_lut.image, brdf_lut.view)?;

        // 3. Create reusable Compute pipelines for HDRI -> Irradiance & Prefiltered Cubemap baking.
        let bake_bindings = [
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
        // SAFETY: `ctx.device` is valid.
        let bake_env_dsl = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bake_bindings),
                None,
            )
        }?;

        let (irradiance_comp_pipeline, irradiance_comp_layout) =
            Self::create_compute_pipeline(&ctx.device, "ibl_irradiance.comp.spv", bake_env_dsl, 0)?;
        let (prefilter_comp_pipeline, prefilter_comp_layout) =
            Self::create_compute_pipeline(&ctx.device, "ibl_prefilter.comp.spv", bake_env_dsl, 4)?;

        // 4. Create runtime Fragment Descriptor Set (`binding 0 = irradiance`, `1 = prefiltered`, `2 = brdf_lut`).
        let runtime_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        // SAFETY: `ctx.device` is valid.
        let runtime_dsl = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&runtime_bindings),
                None,
            )
        }?;

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 3,
        };
        // SAFETY: `ctx.device` is valid.
        let runtime_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(std::slice::from_ref(&pool_size)),
                None,
            )
        }?;

        // SAFETY: `runtime_pool` and `runtime_dsl` are valid.
        let runtime_set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(runtime_pool)
                    .set_layouts(std::slice::from_ref(&runtime_dsl)),
            )
        }?[0];

        let info_irr = vk::DescriptorImageInfo::default()
            .sampler(cubemap_sampler)
            .image_view(irradiance_cube.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let info_pref = vk::DescriptorImageInfo::default()
            .sampler(cubemap_sampler)
            .image_view(prefiltered_cube.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let info_lut = vk::DescriptorImageInfo::default()
            .sampler(lut_sampler)
            .image_view(brdf_lut.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(runtime_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&info_irr)),
            vk::WriteDescriptorSet::default()
                .dst_set(runtime_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&info_pref)),
            vk::WriteDescriptorSet::default()
                .dst_set(runtime_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&info_lut)),
        ];
        // SAFETY: All views and samplers are valid.
        unsafe {
            ctx.device.update_descriptor_sets(&writes, &[]);
        }

        let (skybox_pipeline, skybox_pipeline_msaa, skybox_layout) =
            Self::create_skybox_pipelines(&ctx.device, runtime_dsl, color_format)?;

        Ok(Self {
            runtime_dsl,
            runtime_set,
            runtime_pool,
            skybox_pipeline,
            skybox_pipeline_msaa,
            skybox_layout,
            irradiance_comp_pipeline,
            irradiance_comp_layout,
            prefilter_comp_pipeline,
            prefilter_comp_layout,
            bake_env_dsl,
            cubemap_sampler,
            lut_sampler,
            brdf_lut,
            irradiance_cube,
            prefiltered_cube,
            active_preset: None,
        })
    }

    pub fn active_preset(&self) -> Option<EnvironmentPreset> {
        self.active_preset
    }

    /// Loads `preset`'s `.hdr` panorama, uploads it as an `RGBA16F` equirectangular texture, and
    /// dispatches Vulkan 1.3 Compute Shaders to bake the Irradiance & 7-Mip GGX Prefiltered Cubemaps!
    pub fn ensure_environment_baked(
        &mut self,
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        preset: EnvironmentPreset,
    ) -> Result<()> {
        if self.active_preset == Some(preset) {
            return Ok(());
        }

        // Wait for any in-flight frames sampling the cubemaps before re-baking in place!
        // SAFETY: Valid logical device.
        unsafe {
            ctx.device.device_wait_idle()?;
        }

        let hdr = load_radiance_hdr(preset.hdr_file())?;
        let mut rgba16f_words: Vec<u16> = Vec::with_capacity(hdr.pixels_rgba32f.len() * 4);
        for &[r, g, b, a] in &hdr.pixels_rgba32f {
            rgba16f_words.push(f32_to_f16(r));
            rgba16f_words.push(f32_to_f16(g));
            rgba16f_words.push(f32_to_f16(b));
            rgba16f_words.push(f32_to_f16(a));
        }

        let mut staging = GpuBuffer::new(
            &ctx.device,
            allocator,
            "hdr_equirect_staging",
            (rgba16f_words.len() * std::mem::size_of::<u16>()) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        )?;
        staging.write_slice(&rgba16f_words)?;

        let eq_mips = (hdr.width.max(hdr.height) as f32).log2().floor() as u32 + 1;

        let mut equirect = Self::create_image_2d_or_cube(
            &ctx.device,
            allocator,
            "hdr_equirect_source",
            vk::Format::R16G16B16A16_SFLOAT,
            hdr.width,
            hdr.height,
            eq_mips,
            false,
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::SAMPLED,
        )?;

        // Equirectangular panorama wraps 360° horizontally with full trilinear mip chain for PDF GGX!
        let equirect_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(eq_mips as f32);
        // SAFETY: `ctx.device` is valid.
        let equirect_sampler = unsafe { ctx.device.create_sampler(&equirect_sampler_info, None) }?;

        // Temporary `2D_ARRAY` storage views for `irradiance_cube` + each mip of `prefiltered_cube`.
        let irr_storage_view =
            Self::create_cube_storage_array_view(&ctx.device, self.irradiance_cube.image, 0)?;
        let mut pref_storage_views = Vec::with_capacity(Self::PREFILTER_MIP_LEVELS as usize);
        for mip in 0..Self::PREFILTER_MIP_LEVELS {
            pref_storage_views.push(Self::create_cube_storage_array_view(
                &ctx.device,
                self.prefiltered_cube.image,
                mip,
            )?);
        }

        let set_count = 1 + Self::PREFILTER_MIP_LEVELS;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: set_count,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: set_count,
            },
        ];
        // SAFETY: `ctx.device` is valid.
        let bake_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(set_count)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;

        let layouts = vec![self.bake_env_dsl; set_count as usize];
        // SAFETY: `bake_pool` and `layouts` are valid.
        let bake_sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(bake_pool)
                    .set_layouts(&layouts),
            )
        }?;

        let eq_info = vk::DescriptorImageInfo::default()
            .sampler(equirect_sampler)
            .image_view(equirect.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        // Bind set 0 for Irradiance, sets 1..=PREFILTER_MIP_LEVELS for Prefilter mips
        let irr_out_info = vk::DescriptorImageInfo::default()
            .image_view(irr_storage_view)
            .image_layout(vk::ImageLayout::GENERAL);

        let mut writes = vec![
            vk::WriteDescriptorSet::default()
                .dst_set(bake_sets[0])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&eq_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(bake_sets[0])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&irr_out_info)),
        ];

        let pref_out_infos: Vec<vk::DescriptorImageInfo> = pref_storage_views
            .iter()
            .map(|&v| {
                vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();

        for (mip, out_info) in pref_out_infos.iter().enumerate() {
            let set = bake_sets[1 + mip];
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&eq_info)),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(out_info)),
            );
        }
        // SAFETY: Descriptor sets and views are valid.
        unsafe {
            ctx.device.update_descriptor_sets(&writes, &[]);
        }

        // Record & submit one-shot upload + Compute IBL convolution command buffer!
        // SAFETY: `ctx.device` is valid.
        let cmd_pool = unsafe {
            ctx.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        // SAFETY: `ctx.device` is valid.
        let fence = unsafe { ctx.device.create_fence(&vk::FenceCreateInfo::default(), None) }?;

        let bake_res = (|| -> Result<()> {
            // SAFETY: `cmd_pool` is valid.
            let cmd = unsafe {
                ctx.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0];

            let eq_mip0_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let eq_all_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: eq_mips,
                base_array_layer: 0,
                layer_count: 1,
            };
            let irr_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 6,
            };
            let pref_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: Self::PREFILTER_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: 6,
            };

            let eq_to_dst = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(equirect.image)
                .subresource_range(eq_mip0_sub);

            let copy_region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: hdr.width,
                    height: hdr.height,
                    depth: 1,
                });

            let pre_compute_barriers = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COPY)
                    .src_access_mask(
                        vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(equirect.image)
                    .subresource_range(eq_all_sub),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(self.irradiance_cube.image)
                    .subresource_range(irr_sub),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(self.prefiltered_cube.image)
                    .subresource_range(pref_sub),
            ];

            let post_compute_barriers = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.irradiance_cube.image)
                    .subresource_range(irr_sub),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.prefiltered_cube.image)
                    .subresource_range(pref_sub),
            ];

            // SAFETY: All handles, descriptor sets, and barriers are valid.
            unsafe {
                ctx.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;

                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&eq_to_dst)),
                );
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.vk_buffer(),
                    equirect.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&copy_region),
                );

                // Generate hardware-filtered mipmap pyramid on `equirect.image` (`0..eq_mips`)!
                let mut mip_w = hdr.width as i32;
                let mut mip_h = hdr.height as i32;
                for mip in 1..eq_mips {
                    let next_w = (mip_w / 2).max(1);
                    let next_h = (mip_h / 2).max(1);
                    let mip_barriers = [
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT,
                            )
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .image(equirect.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: mip - 1,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                            .src_access_mask(vk::AccessFlags2::NONE)
                            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(equirect.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: mip,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                    ];
                    ctx.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&mip_barriers),
                    );

                    let blit = vk::ImageBlit::default()
                        .src_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D {
                                x: mip_w,
                                y: mip_h,
                                z: 1,
                            },
                        ])
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: mip - 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D {
                                x: next_w,
                                y: next_h,
                                z: 1,
                            },
                        ])
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: 1,
                        });

                    ctx.device.cmd_blit_image(
                        cmd,
                        equirect.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        equirect.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        std::slice::from_ref(&blit),
                        vk::Filter::LINEAR,
                    );
                    mip_w = next_w;
                    mip_h = next_h;
                }

                // Transition last mip `(eq_mips - 1)` from `TRANSFER_DST` -> `TRANSFER_SRC` so all mips match!
                let last_mip_to_src = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(equirect.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: eq_mips - 1,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&last_mip_to_src)),
                );

                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre_compute_barriers),
                );

                // 1. Dispatch Diffuse Irradiance Convolution (`64x64x6` in 8x8x1 workgroups)
                ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.irradiance_comp_pipeline,
                );
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.irradiance_comp_layout,
                    0,
                    std::slice::from_ref(&bake_sets[0]),
                    &[],
                );
                let irr_groups = Self::IRRADIANCE_SIZE.div_ceil(8);
                ctx.device.cmd_dispatch(cmd, irr_groups, irr_groups, 6);

                // 2. Dispatch Specular GGX Prefilter Convolution across Mips 0..7
                ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.prefilter_comp_pipeline,
                );
                for mip in 0..Self::PREFILTER_MIP_LEVELS {
                    let mip_dim = (Self::PREFILTER_BASE_SIZE >> mip).max(1);
                    let roughness = mip as f32 / (Self::PREFILTER_MIP_LEVELS - 1) as f32;
                    ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.prefilter_comp_layout,
                        0,
                        std::slice::from_ref(&bake_sets[1 + mip as usize]),
                        &[],
                    );
                    ctx.device.cmd_push_constants(
                        cmd,
                        self.prefilter_comp_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&roughness),
                    );
                    let groups = mip_dim.div_ceil(8);
                    ctx.device.cmd_dispatch(cmd, groups, groups, 6);
                }

                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&post_compute_barriers),
                );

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

        // Clean up all temporary baking resources immediately!
        // SAFETY: `fence` waited (or failed prior to submit).
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_command_pool(cmd_pool, None);
            ctx.device.destroy_descriptor_pool(bake_pool, None);
            for view in pref_storage_views {
                ctx.device.destroy_image_view(view, None);
            }
            ctx.device.destroy_image_view(irr_storage_view, None);
            ctx.device.destroy_sampler(equirect_sampler, None);
            Self::destroy_gpu_image(&ctx.device, allocator, &mut equirect);
            staging.destroy(&ctx.device, allocator);
        }

        bake_res?;
        self.active_preset = Some(preset);
        log::info!(
            "Compute-baked Split-Sum IBL cubemaps for HDRI '{}' (64x64 irradiance + 512x512 7-mip GGX)",
            preset.label()
        );
        Ok(())
    }

    fn bake_brdf_lut_once(
        ctx: &VulkanContext,
        lut_image: vk::Image,
        lut_view: vk::ImageView,
    ) -> Result<()> {
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE);
        // SAFETY: `ctx.device` is valid.
        let dsl = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(std::slice::from_ref(&binding)),
                None,
            )
        }?;

        let (pipeline, layout) =
            Self::create_compute_pipeline(&ctx.device, "ibl_brdf_lut.comp.spv", dsl, 0)?;

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 1,
        };
        // SAFETY: `ctx.device` is valid.
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(std::slice::from_ref(&pool_size)),
                None,
            )
        }?;
        // SAFETY: `pool` and `dsl` are valid.
        let set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(std::slice::from_ref(&dsl)),
            )
        }?[0];

        let img_info = vk::DescriptorImageInfo::default()
            .image_view(lut_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&img_info));
        // SAFETY: `set` and `lut_view` are valid.
        unsafe {
            ctx.device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        // SAFETY: `ctx.device` is valid.
        let cmd_pool = unsafe {
            ctx.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        // SAFETY: `ctx.device` is valid.
        let fence = unsafe { ctx.device.create_fence(&vk::FenceCreateInfo::default(), None) }?;

        let res = (|| -> Result<()> {
            // SAFETY: `cmd_pool` is valid.
            let cmd = unsafe {
                ctx.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0];

            let sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_general = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(lut_image)
                .subresource_range(sub);

            let to_sampled = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(lut_image)
                .subresource_range(sub);

            // SAFETY: Valid handles and command state.
            unsafe {
                ctx.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&to_general)),
                );
                ctx.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    std::slice::from_ref(&set),
                    &[],
                );
                let groups = Self::BRDF_LUT_SIZE.div_ceil(16);
                ctx.device.cmd_dispatch(cmd, groups, groups, 1);
                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&to_sampled)),
                );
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

        // SAFETY: `fence` signaled.
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_command_pool(cmd_pool, None);
            ctx.device.destroy_descriptor_pool(pool, None);
            ctx.device.destroy_pipeline(pipeline, None);
            ctx.device.destroy_pipeline_layout(layout, None);
            ctx.device.destroy_descriptor_set_layout(dsl, None);
        }

        res
    }

    fn create_compute_pipeline(
        device: &ash::Device,
        spv_name: &str,
        dsl: vk::DescriptorSetLayout,
        push_constant_bytes: u32,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout)> {
        let module = load_shader_module(device, spv_name)?;

        let res = (|| -> Result<(vk::Pipeline, vk::PipelineLayout)> {
            let pc_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: push_constant_bytes,
            };
            let mut layout_info =
                vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&dsl));
            if push_constant_bytes > 0 {
                layout_info =
                    layout_info.push_constant_ranges(std::slice::from_ref(&pc_range));
            }
            // SAFETY: `device` and `dsl` are valid.
            let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }?;

            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");

            let create_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);

            // SAFETY: Valid compute shader stage and layout.
            let pipeline = match unsafe {
                device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&create_info),
                    None,
                )
            } {
                Ok(pipes) => pipes[0],
                Err((_, err)) => {
                    // SAFETY: Clean up `layout`.
                    unsafe { device.destroy_pipeline_layout(layout, None) };
                    return Err(err).context("failed to compile VkPipeline (compute)");
                }
            };
            Ok((pipeline, layout))
        })();

        // SAFETY: `module` no longer needed.
        unsafe {
            device.destroy_shader_module(module, None);
        }
        res
    }

    fn create_skybox_pipelines(
        device: &ash::Device,
        runtime_dsl: vk::DescriptorSetLayout,
        color_format: vk::Format,
    ) -> Result<(vk::Pipeline, vk::Pipeline, vk::PipelineLayout)> {
        let vert_module = load_shader_module(device, "skybox.vert.spv")?;
        let frag_module = match load_shader_module(device, "skybox.frag.spv") {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: Clean up `vert_module`.
                unsafe { device.destroy_shader_module(vert_module, None) };
                return Err(err);
            }
        };

        let res = (|| -> Result<(vk::Pipeline, vk::Pipeline, vk::PipelineLayout)> {
            let pc_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                size: std::mem::size_of::<SkyboxPushConstants>() as u32,
            };
            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&runtime_dsl))
                .push_constant_ranges(std::slice::from_ref(&pc_range));

            // SAFETY: Valid device and descriptor set layout.
            let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }?;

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
                .cull_mode(vk::CullModeFlags::NONE);

            let multisampling_1x = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let multisampling_4x = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_4);

            // Early-Z tested at `z = 1.0` (`LESS_OR_EQUAL`), `depth_write = false`!
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

            let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(false);
            let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
                .attachments(std::slice::from_ref(&blend_attachment));

            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(std::slice::from_ref(&color_format))
                .depth_attachment_format(DepthTarget::FORMAT);

            let pipeline_info_1x = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling_1x)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&color_blending)
                .dynamic_state(&dynamic_state)
                .layout(layout)
                .push_next(&mut rendering_info);

            let mut rendering_info_4x = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(std::slice::from_ref(&color_format))
                .depth_attachment_format(DepthTarget::FORMAT);
            let pipeline_info_4x = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling_4x)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&color_blending)
                .dynamic_state(&dynamic_state)
                .layout(layout)
                .push_next(&mut rendering_info_4x);

            let infos = [pipeline_info_1x, pipeline_info_4x];
            // SAFETY: Valid pointers and Dynamic Rendering attachments.
            let (pipe_1x, pipe_4x) = match unsafe {
                device.create_graphics_pipelines(vk::PipelineCache::null(), &infos, None)
            } {
                Ok(pipes) => (pipes[0], pipes[1]),
                Err((_, err)) => {
                    // SAFETY: Clean up `layout`.
                    unsafe { device.destroy_pipeline_layout(layout, None) };
                    return Err(err).context("failed to compile skybox VkPipeline");
                }
            };
            Ok((pipe_1x, pipe_4x, layout))
        })();

        // SAFETY: Shader modules no longer needed.
        unsafe {
            device.destroy_shader_module(frag_module, None);
            device.destroy_shader_module(vert_module, None);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn create_image_2d_or_cube(
        device: &ash::Device,
        allocator: &mut Allocator,
        name: &str,
        format: vk::Format,
        width: u32,
        height: u32,
        mip_levels: u32,
        is_cube: bool,
        usage: vk::ImageUsageFlags,
    ) -> Result<GpuImage> {
        let layers = if is_cube { 6 } else { 1 };
        let flags = if is_cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };

        let image_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `device` is valid.
        let image = unsafe { device.create_image(&image_info, None) }?;
        // SAFETY: `image` belongs to `device`.
        let reqs = unsafe { device.get_image_memory_requirements(image) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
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

        // SAFETY: `allocation` satisfies `image` requirements.
        if let Err(err) =
            unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: Clean up `image`.
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("failed to bind '{name}' memory: {err}"));
        }

        let view_type = if is_cube {
            vk::ImageViewType::CUBE
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: layers,
            });

        // SAFETY: `image` is bound.
        let view = unsafe { device.create_image_view(&view_info, None) }?;

        Ok(GpuImage {
            image,
            view,
            allocation: Some(allocation),
        })
    }

    fn create_cube_storage_array_view(
        device: &ash::Device,
        cube_image: vk::Image,
        mip_level: u32,
    ) -> Result<vk::ImageView> {
        let info = vk::ImageViewCreateInfo::default()
            .image(cube_image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: mip_level,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 6,
            });
        // SAFETY: `cube_image` was created with `STORAGE` usage and 6 layers.
        Ok(unsafe { device.create_image_view(&info, None) }?)
    }

    unsafe fn destroy_gpu_image(
        device: &ash::Device,
        allocator: &mut Allocator,
        img: &mut GpuImage,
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

    /// Destroys all IBL cubemaps, LUT, samplers, descriptor layouts/pools, and pipelines.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed before calling.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle; free allocations before destroying parent handles.
        unsafe {
            Self::destroy_gpu_image(device, allocator, &mut self.brdf_lut);
            Self::destroy_gpu_image(device, allocator, &mut self.irradiance_cube);
            Self::destroy_gpu_image(device, allocator, &mut self.prefiltered_cube);

            device.destroy_pipeline(self.skybox_pipeline, None);
            device.destroy_pipeline(self.skybox_pipeline_msaa, None);
            device.destroy_pipeline_layout(self.skybox_layout, None);
            device.destroy_pipeline(self.irradiance_comp_pipeline, None);
            device.destroy_pipeline_layout(self.irradiance_comp_layout, None);
            device.destroy_pipeline(self.prefilter_comp_pipeline, None);
            device.destroy_pipeline_layout(self.prefilter_comp_layout, None);

            device.destroy_descriptor_pool(self.runtime_pool, None);
            device.destroy_descriptor_set_layout(self.runtime_dsl, None);
            device.destroy_descriptor_set_layout(self.bake_env_dsl, None);
            device.destroy_sampler(self.cubemap_sampler, None);
            device.destroy_sampler(self.lut_sampler, None);
        }
    }
}

/// Converts a finite non-negative `f32` (`[0.0..65504.0]`) to IEEE 754 `binary16` (`f16` bits).
#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let v = val.clamp(0.0, 65_504.0);
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp <= 112 {
        // Subnormal or zero in f16
        if exp < 102 {
            return 0;
        }
        let shift = 113 - exp;
        let sub_mant = (mant | 0x0080_0000) >> (shift + 13);
        return sub_mant as u16;
    }

    let f16_exp = ((exp - 127 + 15) as u32).min(30);
    let f16_mant = (mant + 0x0000_1000) >> 13; // Round to nearest
    if f16_mant >= 0x0400 {
        (((f16_exp + 1).min(30)) << 10) as u16
    } else {
        ((f16_exp << 10) | f16_mant) as u16
    }
}

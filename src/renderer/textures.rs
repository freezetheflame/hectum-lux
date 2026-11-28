use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::buffer::GpuBuffer;
use crate::renderer::context::VulkanContext;

struct UploadedTexture {
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

/// Vulkan 1.2 Bindless Texture Array (`set = 3, binding = 0`: `sampler2D u_bindless_textures[]`).
///
/// Allows an entire architectural scene like Sponza (70+ PBR textures) to render with ZERO
/// descriptor set switches — each material simply indexes this array via `nonuniformEXT(tex_id)`!
pub struct BindlessTexturePool {
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub descriptor_set: vk::DescriptorSet,
    descriptor_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    textures: Vec<UploadedTexture>,
}

impl BindlessTexturePool {
    pub const MAX_TEXTURES: u32 = 512;
    pub const NO_TEXTURE: u32 = u32::MAX;

    pub fn new(device: &ash::Device) -> Result<Self> {
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .anisotropy_enable(true)
            .max_anisotropy(16.0)
            .min_lod(0.0)
            .max_lod(12.0);

        // SAFETY: `device` has `sampler_anisotropy` enabled.
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .context("failed to create 16x anisotropic bindless VkSampler")?;

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(Self::MAX_TEXTURES)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE);

        let binding_flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(std::slice::from_ref(&binding))
            .push_next(&mut flags_info);

        // SAFETY: Vulkan 1.2 descriptor indexing features are enabled on `device`.
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .context("failed to create bindless VkDescriptorSetLayout")?;

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: Self::MAX_TEXTURES,
        };
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));

        // SAFETY: `device` is valid.
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .context("failed to create bindless VkDescriptorPool")?;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&descriptor_set_layout));

        // SAFETY: `descriptor_pool` and `descriptor_set_layout` are valid.
        let descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .context("failed to allocate bindless VkDescriptorSet")?[0];

        Ok(Self {
            descriptor_set_layout,
            descriptor_set,
            descriptor_pool,
            sampler,
            textures: Vec::new(),
        })
    }

    /// Uploads an `RGBA8` texture to GDDR6X VRAM, generates full hardware mipmaps via `cmd_blit_image`,
    /// registers it in the bindless descriptor array, and returns its `u32` bindless handle.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_rgba8(
        &mut self,
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        name: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
        srgb: bool,
    ) -> Result<u32> {
        let slot_index = self.textures.len() as u32;
        if slot_index >= Self::MAX_TEXTURES {
            bail!("bindless texture pool exceeded {} slots", Self::MAX_TEXTURES);
        }

        let format = if srgb {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let mip_levels = (width.max(height).max(1) as f32).log2().floor() as u32 + 1;

        let mut staging = GpuBuffer::new(
            &ctx.device,
            allocator,
            &format!("{name}_staging"),
            rgba.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        )?;
        staging.write_slice(rgba)?;

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `ctx.device` is valid.
        let image = unsafe { ctx.device.create_image(&image_info, None) }?;
        // SAFETY: `image` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up staging and image.
                unsafe {
                    staging.destroy(&ctx.device, allocator);
                    ctx.device.destroy_image(image, None);
                }
                return Err(anyhow!("failed to allocate texture '{name}': {err}"));
            }
        };

        // SAFETY: `allocation` satisfies `image` requirements.
        if let Err(err) =
            unsafe { ctx.device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: Clean up staging and image.
            unsafe {
                staging.destroy(&ctx.device, allocator);
                ctx.device.destroy_image(image, None);
            }
            return Err(anyhow!("failed to bind texture '{name}': {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound.
        let view = unsafe { ctx.device.create_image_view(&view_info, None) }?;

        // Upload mip 0 + generate hardware mipmaps via `cmd_blit_image`
        let upload_res =
            Self::upload_and_generate_mipmaps(ctx, staging.vk_buffer(), image, width, height, mip_levels);

        // SAFETY: `upload_and_generate_mipmaps` waited on fence (or failed before submit).
        unsafe {
            staging.destroy(&ctx.device, allocator);
        }

        if let Err(err) = upload_res {
            // SAFETY: Clean up failed texture.
            unsafe {
                ctx.device.destroy_image_view(view, None);
                let _ = allocator.free(allocation);
                ctx.device.destroy_image(image, None);
            }
            return Err(err);
        }

        let img_info = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(0)
            .dst_array_element(slot_index)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));

        // SAFETY: `descriptor_set` has `UPDATE_AFTER_BIND` and `slot_index < MAX_TEXTURES`.
        unsafe {
            ctx.device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        self.textures.push(UploadedTexture {
            image,
            view,
            allocation: Some(allocation),
        });

        Ok(slot_index)
    }

    fn upload_and_generate_mipmaps(
        ctx: &VulkanContext,
        staging_buf: vk::Buffer,
        image: vk::Image,
        width: u32,
        height: u32,
        mip_levels: u32,
    ) -> Result<()> {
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

            let mip0_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_dst = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(image)
                .subresource_range(mip0_sub);

            let copy_region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: width.max(1),
                    height: height.max(1),
                    depth: 1,
                });

            // SAFETY: Valid recording handles.
            unsafe {
                ctx.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;

                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&to_dst)),
                );
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging_buf,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&copy_region),
                );

                let mut mip_w = width.max(1) as i32;
                let mut mip_h = height.max(1) as i32;

                for mip in 1..mip_levels {
                    let next_w = (mip_w / 2).max(1);
                    let next_h = (mip_h / 2).max(1);
                    let barriers = [
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT,
                            )
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .image(image)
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
                            .image(image)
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
                        &vk::DependencyInfo::default().image_memory_barriers(&barriers),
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
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        std::slice::from_ref(&blit),
                        vk::Filter::LINEAR,
                    );

                    // Transition finished `mip - 1` straight to `SHADER_READ_ONLY_OPTIMAL`.
                    let prev_to_read = vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::BLIT)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: mip - 1,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    ctx.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default()
                            .image_memory_barriers(std::slice::from_ref(&prev_to_read)),
                    );

                    mip_w = next_w;
                    mip_h = next_h;
                }

                // Transition the final mip level (`mip_levels - 1`) to `SHADER_READ_ONLY_OPTIMAL`.
                let last_to_read = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(
                        vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT,
                    )
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: mip_levels - 1,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&last_to_read)),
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
        }
        res
    }

    /// Destroys all uploaded textures, allocations, descriptor pool/layout, and sampler.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed before calling.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle; free allocations before destroying parent handles.
        unsafe {
            for mut tex in self.textures.drain(..) {
                device.destroy_image_view(tex.view, None);
                if let Some(alloc) = tex.allocation.take() {
                    let _ = allocator.free(alloc);
                }
                device.destroy_image(tex.image, None);
            }
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}

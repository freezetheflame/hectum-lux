use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

/// Host-visible staging buffer managed by `gpu-allocator` for capturing a Swapchain frame to PNG.
pub struct PendingScreenshot {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    extent: vk::Extent2D,
    format: vk::Format,
}

impl PendingScreenshot {
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<Self> {
        let byte_size = u64::from(extent.width) * u64::from(extent.height) * 4;

        let buffer_info = vk::BufferCreateInfo::default()
            .size(byte_size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: `device` is valid and `byte_size > 0`.
        let buffer = unsafe { device.create_buffer(&buffer_info, None) }
            .context("failed to create screenshot readback VkBuffer")?;

        // SAFETY: `buffer` was just created on `device`.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name: "screenshot_readback_buffer",
            requirements,
            location: MemoryLocation::GpuToCpu,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: `buffer` is unreferenced and destroyed on error path.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(anyhow!("gpu-allocator failed to allocate readback buffer: {err}"));
            }
        };

        // SAFETY: `allocation` satisfies `buffer`'s memory requirements and belongs to `device`.
        if let Err(err) = unsafe {
            device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
        } {
            let _ = allocator.free(allocation);
            // SAFETY: `buffer` is destroyed before returning error.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(anyhow!("failed to bind screenshot readback buffer memory: {err}"));
        }

        Ok(Self {
            buffer,
            allocation: Some(allocation),
            extent,
            format,
        })
    }

    /// Records Synchronization2 barriers (`COLOR_ATTACHMENT_OPTIMAL -> TRANSFER_SRC_OPTIMAL ->
    /// PRESENT_SRC_KHR`) and copies `src_image` into the host-visible staging buffer.
    pub fn record_copy_and_transition_to_present(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        src_image: vk::Image,
    ) {
        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let to_transfer_src = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(src_image)
            .subresource_range(subresource_range);

        let dep_to_transfer = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&to_transfer_src));

        let copy_region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            });

        let to_present = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(src_image)
            .subresource_range(subresource_range);

        let dep_to_present =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_present));

        // SAFETY: `cmd` is in the recording state, `src_image` is in `COLOR_ATTACHMENT_OPTIMAL`,
        // and `self.buffer` is bound to a valid `TRANSFER_DST` allocation large enough for `extent`.
        unsafe {
            device.cmd_pipeline_barrier2(cmd, &dep_to_transfer);
            device.cmd_copy_image_to_buffer(
                cmd,
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.buffer,
                std::slice::from_ref(&copy_region),
            );
            device.cmd_pipeline_barrier2(cmd, &dep_to_present);
        }
    }

    /// Writes the captured buffer to a PNG file. Must be called AFTER waiting on the submission fence.
    pub fn save_to_png(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create screenshot directory '{}'", parent.display())
                })?;
            }
        }

        let allocation = self
            .allocation
            .as_ref()
            .ok_or_else(|| anyhow!("screenshot allocation missing"))?;
        let mapped = allocation
            .mapped_slice()
            .ok_or_else(|| anyhow!("screenshot GpuToCpu buffer is not host-mapped"))?;

        let pixel_count = (self.extent.width as usize) * (self.extent.height as usize);
        let expected_bytes = pixel_count * 4;
        let raw_bytes = &mapped[..expected_bytes];

        let is_bgra = matches!(
            self.format,
            vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
        );
        let is_linear_unorm = matches!(
            self.format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
        );

        let mut rgba = Vec::with_capacity(expected_bytes);
        for &[c0, c1, c2, c3] in raw_bytes.as_chunks::<4>().0 {
            let (mut r, mut g, mut b, a) = if is_bgra {
                (c2, c1, c0, c3)
            } else {
                (c0, c1, c2, c3)
            };

            if is_linear_unorm {
                r = linear_u8_to_srgb_u8(r);
                g = linear_u8_to_srgb_u8(g);
                b = linear_u8_to_srgb_u8(b);
            }

            rgba.extend_from_slice(&[r, g, b, a]);
        }

        image::save_buffer_with_format(
            path,
            &rgba,
            self.extent.width,
            self.extent.height,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .with_context(|| format!("failed to encode PNG screenshot '{}'", path.display()))?;

        log::info!(
            "Saved screenshot ({}x{}) to '{}'",
            self.extent.width,
            self.extent.height,
            path.display()
        );
        Ok(())
    }

    /// Frees the `gpu-allocator` block and destroys the `VkBuffer`.
    ///
    /// # Safety
    /// Caller must ensure the GPU has finished accessing `self.buffer` (e.g. fence signaled).
    pub unsafe fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        if let Some(alloc) = self.allocation.take() {
            if let Err(err) = allocator.free(alloc) {
                log::error!("failed to free screenshot readback allocation: {err}");
            }
        }
        // SAFETY: GPU work referencing `self.buffer` has completed and its memory was freed.
        unsafe {
            device.destroy_buffer(self.buffer, None);
        }
    }
}

fn linear_u8_to_srgb_u8(value: u8) -> u8 {
    let c = f32::from(value) / 255.0;
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

use anyhow::{Context, Result, anyhow};
use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

/// 32-bit floating-point Z-buffer (`VK_FORMAT_D32_SFLOAT`) allocated via `gpu-allocator`.
pub struct DepthTarget {
    pub image: vk::Image,
    pub view: vk::ImageView,
    allocation: Option<Allocation>,
}

impl DepthTarget {
    pub const FORMAT: vk::Format = vk::Format::D32_SFLOAT;

    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
    ) -> Result<Self> {
        Self::new_with_samples(device, allocator, extent, vk::SampleCountFlags::TYPE_1)
    }

    pub fn new_with_samples(
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        samples: vk::SampleCountFlags,
    ) -> Result<Self> {
        let format = Self::FORMAT;
        let usage = if samples == vk::SampleCountFlags::TYPE_1 {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
        } else {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        };
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: `device` is valid and `extent` dimensions are >= 1.
        let image = unsafe { device.create_image(&image_info, None) }
            .context("failed to create D32_SFLOAT depth VkImage")?;

        // SAFETY: `image` was just created on `device`.
        let requirements = unsafe { device.get_image_memory_requirements(image) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name: "depth_buffer_d32_sfloat",
            requirements,
            location: MemoryLocation::GpuOnly,
            linear: false, // OPTIMAL tiled GPU depth image
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: `image` is unreferenced and cleaned up on failure.
                unsafe { device.destroy_image(image, None) };
                return Err(anyhow!("gpu-allocator failed to allocate depth image: {err}"));
            }
        };

        // SAFETY: `allocation` satisfies `image`'s requirements on `device`.
        if let Err(err) =
            unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: `image` is cleaned up before propagating error.
            unsafe { device.destroy_image(image, None) };
            return Err(anyhow!("failed to bind depth image memory: {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        // SAFETY: `image` is bound to valid `D32_SFLOAT` memory.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                let _ = allocator.free(allocation);
                // SAFETY: `image` is cleaned up before propagating error.
                unsafe { device.destroy_image(image, None) };
                return Err(err).context("failed to create depth VkImageView");
            }
        };

        Ok(Self {
            image,
            view,
            allocation: Some(allocation),
        })
    }

    pub fn recreate(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
    ) -> Result<()> {
        self.recreate_with_samples(device, allocator, extent, vk::SampleCountFlags::TYPE_1)
    }

    pub fn recreate_with_samples(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        samples: vk::SampleCountFlags,
    ) -> Result<()> {
        // SAFETY: Caller waited for `device_wait_idle()` before swapchain/depth recreation.
        unsafe {
            self.destroy(device, allocator);
        }
        *self = Self::new_with_samples(device, allocator, extent, samples)?;
        Ok(())
    }

    /// Frees the depth allocation and destroys the `VkImageView` and `VkImage`.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed and no GPU commands use this depth buffer.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        // SAFETY: GPU is idle; destroy view first, free allocation, then destroy image.
        unsafe {
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
                self.view = vk::ImageView::null();
            }
            if let Some(alloc) = self.allocation.take() {
                if let Err(err) = allocator.free(alloc) {
                    log::error!("failed to free depth buffer allocation: {err}");
                }
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
                self.image = vk::Image::null();
            }
        }
    }
}

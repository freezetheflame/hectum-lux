use anyhow::{Context, Result, bail};
use ash::vk;

use crate::renderer::context::VulkanContext;

/// Manages `VkSwapchainKHR`, its presentable images, and 2D color attachment image views.
pub struct SwapchainState {
    pub swapchain_loader: ash::khr::swapchain::Device,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub image_views: Vec<vk::ImageView>,
}

impl SwapchainState {
    pub fn new(ctx: &VulkanContext, width: u32, height: u32) -> Result<Self> {
        let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
        Self::create_internal(ctx, swapchain_loader, width, height, vk::SwapchainKHR::null())
    }

    pub fn recreate(&mut self, ctx: &VulkanContext, width: u32, height: u32) -> Result<()> {
        // Destroy old image views first; pass `self.swapchain` as `old_swapchain` so the driver
        // can smoothly recycle presentation resources, then destroy the retired handle.
        // SAFETY: Caller waited for `device_wait_idle()` before recreating the swapchain.
        unsafe {
            for view in self.image_views.drain(..) {
                ctx.device.destroy_image_view(view, None);
            }
        }

        let old_swapchain = self.swapchain;
        let loader = self.swapchain_loader.clone();
        let next = Self::create_internal(ctx, loader, width, height, old_swapchain)?;

        // SAFETY: `old_swapchain` is retired and no swapchain images from it are in flight.
        unsafe {
            self.swapchain_loader.destroy_swapchain(old_swapchain, None);
        }

        *self = next;
        Ok(())
    }

    fn create_internal(
        ctx: &VulkanContext,
        swapchain_loader: ash::khr::swapchain::Device,
        width: u32,
        height: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<Self> {
        // SAFETY: `ctx.physical_device` and `ctx.surface` are valid handles.
        let capabilities = unsafe {
            ctx.surface_loader
                .get_physical_device_surface_capabilities(ctx.physical_device, ctx.surface)
        }
        .context("failed to query surface capabilities")?;

        // SAFETY: `ctx.physical_device` and `ctx.surface` are valid handles.
        let formats = unsafe {
            ctx.surface_loader
                .get_physical_device_surface_formats(ctx.physical_device, ctx.surface)
        }
        .context("failed to query surface formats")?;

        // SAFETY: `ctx.physical_device` and `ctx.surface` are valid handles.
        let present_modes = unsafe {
            ctx.surface_loader
                .get_physical_device_surface_present_modes(ctx.physical_device, ctx.surface)
        }
        .context("failed to query surface present modes")?;

        if formats.is_empty() || present_modes.is_empty() {
            bail!("surface reported zero formats or zero present modes");
        }

        let surface_format = Self::choose_surface_format(&formats);
        let present_mode = Self::choose_present_mode(&present_modes);
        let extent = Self::choose_extent(&capabilities, width, height);

        let required_usage =
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        if !capabilities.supported_usage_flags.contains(required_usage) {
            bail!(
                "surface does not support required swapchain usage flags \
                 (COLOR_ATTACHMENT | TRANSFER_SRC); supported = {:?}",
                capabilities.supported_usage_flags
            );
        }

        let mut image_count = (capabilities.min_image_count + 1).max(3);
        if capabilities.max_image_count > 0 && image_count > capabilities.max_image_count {
            image_count = capabilities.max_image_count;
        }

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(ctx.surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(required_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(capabilities.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        // SAFETY: `create_info` uses capabilities verified against `ctx.surface`.
        let swapchain = unsafe { swapchain_loader.create_swapchain(&create_info, None) }
            .context("failed to create VkSwapchainKHR")?;

        // SAFETY: `swapchain` was just created cleanly.
        let images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
            .context("failed to retrieve swapchain images")?;

        let mut image_views = Vec::with_capacity(images.len());
        for &image in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(surface_format.format)
                .components(vk::ComponentMapping {
                    r: vk::ComponentSwizzle::IDENTITY,
                    g: vk::ComponentSwizzle::IDENTITY,
                    b: vk::ComponentSwizzle::IDENTITY,
                    a: vk::ComponentSwizzle::IDENTITY,
                })
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });

            // SAFETY: `image` is a valid swapchain image matching `surface_format.format`.
            let view = unsafe { ctx.device.create_image_view(&view_info, None) }
                .context("failed to create swapchain VkImageView")?;
            image_views.push(view);
        }

        log::info!(
            "Swapchain ready: {}x{}, format = {:?} ({:?}), present_mode = {:?}, images = {}",
            extent.width,
            extent.height,
            surface_format.format,
            surface_format.color_space,
            present_mode,
            images.len()
        );

        Ok(Self {
            swapchain_loader,
            swapchain,
            format: surface_format.format,
            extent,
            images,
            image_views,
        })
    }

    fn choose_surface_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
        for preferred in [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB] {
            if let Some(&fmt) = formats.iter().find(|f| {
                f.format == preferred && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            }) {
                return fmt;
            }
        }
        formats[0]
    }

    fn choose_present_mode(modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
        if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        }
    }

    fn choose_extent(
        caps: &vk::SurfaceCapabilitiesKHR,
        width: u32,
        height: u32,
    ) -> vk::Extent2D {
        if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        }
    }

    /// Destroys swapchain image views and the swapchain itself.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed and no swapchain images are active.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Caller guarantees GPU idle and valid `device`.
        unsafe {
            for view in self.image_views.drain(..) {
                device.destroy_image_view(view, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
        }
    }
}

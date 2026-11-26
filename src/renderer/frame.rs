use anyhow::{Context, Result};
use ash::vk;

/// Maximum number of CPU frames allowed to be recorded/in-flight concurrently.
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

/// Per-frame-in-flight command recording and CPU/GPU synchronization primitives.
pub struct FrameData {
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub image_available_semaphore: vk::Semaphore,
    pub in_flight_fence: vk::Fence,
}

/// Manages per-frame-in-flight slots and per-swapchain-image `render_finished` semaphores.
///
/// Why `render_finished_semaphores` is indexed by `swapchain_image_index` instead of `frame_index`:
/// `in_flight_fence` only proves the GPU finished executing the command buffer, NOT that the
/// presentation engine finished reading `render_finished_semaphore` in `vkQueuePresentKHR`.
/// Allocating one `render_finished` semaphore per swapchain image guarantees the semaphore is only
/// reused after `vkAcquireNextImageKHR` hands that exact image back to us.
pub struct FrameSync {
    pub frames: Vec<FrameData>,
    pub render_finished_semaphores: Vec<vk::Semaphore>,
    pub current_frame: usize,
}

impl FrameSync {
    pub fn new(
        device: &ash::Device,
        queue_family_index: u32,
        swapchain_image_count: usize,
    ) -> Result<Self> {
        let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);

        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

            // SAFETY: `device` and `queue_family_index` are valid.
            let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
                .context("failed to create per-frame VkCommandPool")?;

            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);

            // SAFETY: `command_pool` was just created on `device`.
            let command_buffer = unsafe { device.allocate_command_buffers(&alloc_info) }
                .context("failed to allocate primary VkCommandBuffer")?[0];

            let sem_info = vk::SemaphoreCreateInfo::default();
            // SAFETY: `device` is valid.
            let image_available_semaphore = unsafe { device.create_semaphore(&sem_info, None) }
                .context("failed to create image_available VkSemaphore")?;

            let fence_info =
                vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            // SAFETY: `device` is valid.
            let in_flight_fence = unsafe { device.create_fence(&fence_info, None) }
                .context("failed to create in_flight VkFence")?;

            frames.push(FrameData {
                command_pool,
                command_buffer,
                image_available_semaphore,
                in_flight_fence,
            });
        }

        let render_finished_semaphores =
            Self::create_present_semaphores(device, swapchain_image_count)?;

        Ok(Self {
            frames,
            render_finished_semaphores,
            current_frame: 0,
        })
    }

    pub fn recreate_present_semaphores(
        &mut self,
        device: &ash::Device,
        swapchain_image_count: usize,
    ) -> Result<()> {
        // SAFETY: Caller waited for `device_wait_idle()` before swapchain recreation.
        unsafe {
            for sem in self.render_finished_semaphores.drain(..) {
                device.destroy_semaphore(sem, None);
            }
        }
        self.render_finished_semaphores =
            Self::create_present_semaphores(device, swapchain_image_count)?;
        Ok(())
    }

    fn create_present_semaphores(
        device: &ash::Device,
        count: usize,
    ) -> Result<Vec<vk::Semaphore>> {
        let sem_info = vk::SemaphoreCreateInfo::default();
        let mut semaphores = Vec::with_capacity(count);
        for _ in 0..count {
            // SAFETY: `device` is valid.
            let sem = unsafe { device.create_semaphore(&sem_info, None) }
                .context("failed to create render_finished VkSemaphore")?;
            semaphores.push(sem);
        }
        Ok(semaphores)
    }

    /// Destroys all command pools, semaphores, and fences.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed before calling.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: GPU is idle and `device` owns all handles below.
        unsafe {
            for sem in self.render_finished_semaphores.drain(..) {
                device.destroy_semaphore(sem, None);
            }
            for frame in self.frames.drain(..) {
                device.destroy_fence(frame.in_flight_fence, None);
                device.destroy_semaphore(frame.image_available_semaphore, None);
                device.destroy_command_pool(frame.command_pool, None);
            }
        }
    }
}

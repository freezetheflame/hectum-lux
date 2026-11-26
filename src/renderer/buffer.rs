use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use bytemuck::Pod;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::context::VulkanContext;

/// Safe wrapper around a `VkBuffer` and its `gpu-allocator` memory block, plus optional 64-bit BDA.
pub struct GpuBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    size: vk::DeviceSize,
    device_address: Option<vk::DeviceAddress>,
}

impl GpuBuffer {
    /// Allocates a `VkBuffer` at `location` via `gpu-allocator`.
    ///
    /// If `usage` includes `SHADER_DEVICE_ADDRESS`, queries and caches its 64-bit GPU pointer.
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        name: &str,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<Self> {
        if size == 0 {
            bail!("cannot create zero-sized VkBuffer '{name}'");
        }

        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: `device` is valid and `size > 0`.
        let buffer = unsafe { device.create_buffer(&create_info, None) }
            .with_context(|| format!("failed to create VkBuffer '{name}'"))?;

        // SAFETY: `buffer` belongs to `device`.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };

        let allocation = match allocator.allocate(&AllocationCreateDesc {
            name,
            requirements,
            location,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        }) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: `buffer` is unreferenced and cleaned up on allocation failure.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(anyhow!(
                    "gpu-allocator failed to allocate buffer '{name}': {err}"
                ));
            }
        };

        // SAFETY: `allocation` satisfies `buffer`'s memory requirements on `device`.
        if let Err(err) =
            unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            // SAFETY: `buffer` is cleaned up before returning error.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(anyhow!("failed to bind memory for buffer '{name}': {err}"));
        }

        let device_address = if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
            let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to memory from
            // an `Allocator` created with `buffer_device_address = true`.
            Some(unsafe { device.get_buffer_device_address(&addr_info) })
        } else {
            None
        };

        Ok(Self {
            buffer,
            allocation: Some(allocation),
            size,
            device_address,
        })
    }

    /// Uploads a typed `Pod` slice into fast GPU-local VRAM (`MemoryLocation::GpuOnly`) using a
    /// temporary `CpuToGpu` staging buffer and a one-shot `vkCmdCopyBuffer` transfer.
    pub fn new_device_local_from_slice<T: Pod>(
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        name: &str,
        data: &[T],
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            bail!("cannot upload empty slice to GPU buffer '{name}'");
        }
        let byte_size = bytes.len() as vk::DeviceSize;

        // 1. Create CPU-writable staging buffer and memcpy data into mapped PCIe memory.
        let staging_name = format!("{name}_staging");
        let mut staging = Self::new(
            &ctx.device,
            allocator,
            &staging_name,
            byte_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        )?;

        {
            let mapped = staging
                .allocation
                .as_mut()
                .and_then(|alloc| alloc.mapped_slice_mut())
                .ok_or_else(|| anyhow!("staging buffer '{staging_name}' is not host-mapped"))?;
            mapped[..bytes.len()].copy_from_slice(bytes);
        }

        // 2. Create fast GPU-only destination buffer in dedicated VRAM.
        let mut gpu_buffer = match Self::new(
            &ctx.device,
            allocator,
            name,
            byte_size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        ) {
            Ok(buf) => buf,
            Err(err) => {
                // SAFETY: `staging` was never submitted to any GPU queue.
                unsafe { staging.destroy(&ctx.device, allocator) };
                return Err(err);
            }
        };

        // 3. Record and submit a transient DMA copy + Synchronization2 memory barrier.
        let copy_res = Self::execute_buffer_copy(ctx, staging.buffer, gpu_buffer.buffer, byte_size);

        // SAFETY: `execute_buffer_copy` waits on a fence before returning (or fails before submit),
        // so `staging` is guaranteed idle and safe to free immediately.
        unsafe {
            staging.destroy(&ctx.device, allocator);
        }

        if let Err(err) = copy_res {
            // SAFETY: Transfer either failed before submit or finished waiting on fence.
            unsafe { gpu_buffer.destroy(&ctx.device, allocator) };
            return Err(err);
        }

        Ok(gpu_buffer)
    }

    fn execute_buffer_copy(
        ctx: &VulkanContext,
        src_buffer: vk::Buffer,
        dst_buffer: vk::Buffer,
        size: vk::DeviceSize,
    ) -> Result<()> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.queue_family_index)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);

        // SAFETY: `ctx.device` and `ctx.queue_family_index` are valid.
        let cmd_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .context("failed to create transient upload command pool")?;

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `ctx.device` is valid.
        let fence = match unsafe { ctx.device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: `cmd_pool` is unused.
                unsafe { ctx.device.destroy_command_pool(cmd_pool, None) };
                return Err(err).context("failed to create upload fence");
            }
        };

        let run_result = (|| -> Result<()> {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);

            // SAFETY: `cmd_pool` belongs to `ctx.device`.
            let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }
                .context("failed to allocate upload command buffer")?[0];

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

            let region = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(size);

            // Flush DMA `TRANSFER_WRITE` and make bytes visible to `SHADER_READ` stages.
            let buffer_barrier = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .buffer(dst_buffer)
                .offset(0)
                .size(size);

            let dep_info = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&buffer_barrier));

            // SAFETY: `cmd`, `src_buffer`, and `dst_buffer` are valid and >= `size` bytes.
            unsafe {
                ctx.device
                    .begin_command_buffer(cmd, &begin_info)
                    .context("failed to begin upload command buffer")?;
                ctx.device
                    .cmd_copy_buffer(cmd, src_buffer, dst_buffer, std::slice::from_ref(&region));
                ctx.device.cmd_pipeline_barrier2(cmd, &dep_info);
                ctx.device
                    .end_command_buffer(cmd)
                    .context("failed to end upload command buffer")?;
            }

            let cmd_submit = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
            let submit_info = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_submit));

            // SAFETY: `cmd` finished recording and `fence` is unsignaled.
            unsafe {
                ctx.device
                    .queue_submit2(
                        ctx.graphics_queue,
                        std::slice::from_ref(&submit_info),
                        fence,
                    )
                    .context("failed to submit buffer upload via vkQueueSubmit2")?;
                ctx.device
                    .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
                    .context("failed waiting for buffer upload fence")?;
            }
            Ok(())
        })();

        // SAFETY: Either `queue_submit2` was never reached or `wait_for_fences` completed.
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.destroy_command_pool(cmd_pool, None);
        }

        run_result
    }

    pub fn device_address(&self) -> Result<vk::DeviceAddress> {
        self.device_address.ok_or_else(|| {
            anyhow!("buffer was not created with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT")
        })
    }

    pub fn vk_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    pub fn size(&self) -> vk::DeviceSize {
        self.size
    }

    /// Writes a `Pod` slice into the beginning of a host-visible (`CpuToGpu`) buffer.
    pub fn write_slice<T: Pod>(&mut self, data: &[T]) -> Result<()> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.len() as vk::DeviceSize > self.size {
            bail!(
                "write_slice overflow ({} bytes > buffer capacity {} bytes)",
                bytes.len(),
                self.size
            );
        }
        let mapped = self
            .allocation
            .as_mut()
            .and_then(|alloc| alloc.mapped_slice_mut())
            .ok_or_else(|| anyhow!("target GpuBuffer is not host-mapped"))?;
        mapped[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Frees the `gpu-allocator` memory block and destroys the `VkBuffer`.
    ///
    /// # Safety
    /// Caller must ensure no in-flight GPU commands reference `self.buffer`.
    pub unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        if let Some(alloc) = self.allocation.take() {
            if let Err(err) = allocator.free(alloc) {
                log::error!("failed to free GpuBuffer allocation: {err}");
            }
        }
        if self.buffer != vk::Buffer::null() {
            // SAFETY: GPU is idle with respect to `self.buffer` and its allocation is freed.
            unsafe {
                device.destroy_buffer(self.buffer, None);
            }
            self.buffer = vk::Buffer::null();
        }
    }
}

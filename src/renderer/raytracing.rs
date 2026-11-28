use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::renderer::buffer::GpuBuffer;
use crate::renderer::context::VulkanContext;
use crate::renderer::pipeline::load_shader_module;
use crate::scene::mesh::MeshVertex;

/// Per-instance geometry & material metadata read by `pathtrace.comp` via BDA (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuRtInstance {
    pub vertex_addr: vk::DeviceAddress,
    pub index_addr: vk::DeviceAddress,
    pub base_color_metallic: [f32; 4],
    /// `x = roughness, y = is_grid, z = emissive, w = gltf_mat_idx (<0 studio)`.
    pub material_params: [f32; 4],
    /// `x = clearcoat, y = clearcoat_roughness, z = 0, w = 0`.
    pub clearcoat_params: [f32; 4],
}

// SAFETY: `GpuRtInstance` is `#[repr(C)]` containing solely `u64`s and `f32` arrays (`64` bytes, zero padding).
unsafe impl Zeroable for GpuRtInstance {}
// SAFETY: All bit patterns are valid for `u64`/`f32`.
unsafe impl Pod for GpuRtInstance {}

/// Push constants for `pathtrace.comp` (`96` bytes <= 128B universal Vulkan minimum).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PtPushConstants {
    pub scene_addr: vk::DeviceAddress,
    pub instances_addr: vk::DeviceAddress,
    pub inv_view_proj: [[f32; 4]; 4],
    /// `x = accum_frame_index, y = max_bounces, z = sun_angular_radius, w = unused`.
    pub pt_params: [f32; 4],
}

// SAFETY: `PtPushConstants` is `#[repr(C)]` containing solely `u64`s and `f32` arrays (`96` bytes, zero padding).
unsafe impl Zeroable for PtPushConstants {}
// SAFETY: All bit patterns are valid.
unsafe impl Pod for PtPushConstants {}

/// Owns a single hardware Bottom-Level Acceleration Structure (BLAS) for one mesh.
pub struct GpuBlas {
    pub handle: vk::AccelerationStructureKHR,
    pub device_address: vk::DeviceAddress,
    buffer: GpuBuffer,
}

impl GpuBlas {
    /// Builds a hardware triangle BLAS on the RTX RT Cores via `vkCmdBuildAccelerationStructuresKHR`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        name: &str,
        vertex_addr: vk::DeviceAddress,
        vertex_count: u32,
        index_addr: vk::DeviceAddress,
        triangle_count: u32,
        opaque: bool,
    ) -> Result<Self> {
        let accel = ctx
            .accel_struct_loader
            .as_ref()
            .ok_or_else(|| anyhow!("hardware ray tracing not available on this GPU"))?;

        let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vertex_addr,
            })
            .vertex_stride(std::mem::size_of::<MeshVertex>() as vk::DeviceSize)
            .max_vertex(vertex_count.saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR {
                device_address: index_addr,
            });

        let geom_flags = if opaque {
            vk::GeometryFlagsKHR::OPAQUE
        } else {
            vk::GeometryFlagsKHR::empty()
        };
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(geom_flags)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(std::slice::from_ref(&geometry));

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: `build_info` and `triangle_count` are valid.
        unsafe {
            accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[triangle_count],
                &mut sizes,
            );
        }

        let buffer = GpuBuffer::new(
            &ctx.device,
            allocator,
            &format!("blas_{name}"),
            sizes.acceleration_structure_size.max(256),
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::GpuOnly,
        )?;

        let as_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.vk_buffer())
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        // SAFETY: `buffer` has `ACCELERATION_STRUCTURE_STORAGE_KHR` and sufficient size.
        let handle = unsafe { accel.create_acceleration_structure(&as_info, None) }
            .with_context(|| format!("failed to create BLAS '{name}'"))?;

        // Allocate 256-byte aligned scratch buffer for hardware BVH construction.
        let mut scratch = GpuBuffer::new(
            &ctx.device,
            allocator,
            &format!("blas_scratch_{name}"),
            sizes.build_scratch_size + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::GpuOnly,
        )?;
        let scratch_addr = align_up_256(scratch.device_address()?);

        let build_info_exec = build_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_addr,
            });
        let range_info = vk::AccelerationStructureBuildRangeInfoKHR {
            primitive_count: triangle_count,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };

        let build_res = submit_as_build(ctx, accel, &build_info_exec, &range_info);

        // SAFETY: `submit_as_build` waited on fence.
        unsafe {
            scratch.destroy(&ctx.device, allocator);
        }

        if let Err(err) = build_res {
            let mut b = buffer;
            // SAFETY: Clean up failed BLAS.
            unsafe {
                accel.destroy_acceleration_structure(handle, None);
                b.destroy(&ctx.device, allocator);
            }
            return Err(err);
        }

        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        // SAFETY: `handle` is built and valid.
        let device_address = unsafe { accel.get_acceleration_structure_device_address(&addr_info) };

        Ok(Self {
            handle,
            device_address,
            buffer,
        })
    }

    /// Destroys the BLAS handle and backing GPU buffer.
    ///
    /// # Safety
    /// Caller must ensure GPU is idle.
    pub unsafe fn destroy(
        &mut self,
        ctx: &VulkanContext,
        allocator: &mut Allocator,
    ) {
        // SAFETY: GPU is idle.
        unsafe {
            if let Some(ref accel) = ctx.accel_struct_loader {
                if self.handle != vk::AccelerationStructureKHR::null() {
                    accel.destroy_acceleration_structure(self.handle, None);
                    self.handle = vk::AccelerationStructureKHR::null();
                }
            }
            self.buffer.destroy(&ctx.device, allocator);
        }
    }
}

/// CPU-side description of one scene instance to place into the hardware TLAS.
pub struct RtInstanceInput {
    pub blas_addr: vk::DeviceAddress,
    pub transform: Mat4,
    pub opaque: bool,
    pub gpu_instance: GpuRtInstance,
}

/// Hardware Ray Tracing & Progressive Monte Carlo Path Tracing subsystem (`VK_KHR_ray_query`).
pub struct RayTracingSystem {
    pub rt_set_layout: vk::DescriptorSetLayout,
    pub rt_set: vk::DescriptorSet,
    pt_set_layout: vk::DescriptorSetLayout,
    pt_set: vk::DescriptorSet,
    descriptor_pool: vk::DescriptorPool,
    pt_pipeline_layout: vk::PipelineLayout,
    pt_pipeline: vk::Pipeline,
    accum_image: vk::Image,
    accum_view: vk::ImageView,
    accum_alloc: Option<Allocation>,
    extent: vk::Extent2D,
    tlas: Option<vk::AccelerationStructureKHR>,
    tlas_buffer: Option<GpuBuffer>,
    instances_buffer: Option<GpuBuffer>,
    instances_addr: vk::DeviceAddress,
    pub accum_frame_count: u32,
}

impl RayTracingSystem {
    pub fn new(
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        hdr_view: vk::ImageView,
        ibl_dsl: vk::DescriptorSetLayout,
        bindless_dsl: vk::DescriptorSetLayout,
    ) -> Result<Self> {
        let rt_binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        // SAFETY: `ctx.device` is valid.
        let rt_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(std::slice::from_ref(&rt_binding)),
                None,
            )
        }?;

        let pt_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: `ctx.device` is valid.
        let pt_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&pt_bindings),
                None,
            )
        }?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 2,
            },
        ];
        // SAFETY: `ctx.device` is valid.
        let descriptor_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;

        let layouts = [rt_set_layout, pt_set_layout];
        // SAFETY: `descriptor_pool` has capacity for 2 sets.
        let sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )
        }?;
        let rt_set = sets[0];
        let pt_set = sets[1];

        let pt_push = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<PtPushConstants>() as u32,
        };
        let pt_dsls = [pt_set_layout, ibl_dsl, bindless_dsl];
        // SAFETY: All layouts are valid.
        let pt_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&pt_dsls)
                    .push_constant_ranges(std::slice::from_ref(&pt_push)),
                None,
            )
        }?;

        let pt_module = load_shader_module(&ctx.device, "pathtrace.comp.spv")?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(pt_module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pt_pipeline_layout);
        // SAFETY: `pt_module` and `pt_pipeline_layout` are valid.
        let pipe_res = unsafe {
            ctx.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&pipe_info),
                None,
            )
        };
        // SAFETY: Module no longer needed.
        unsafe { ctx.device.destroy_shader_module(pt_module, None) };
        let pt_pipeline = match pipe_res {
            Ok(p) => p[0],
            Err((_, err)) => {
                return Err(err).context("failed to compile pathtrace.comp VkPipeline");
            }
        };

        let (accum_image, accum_view, accum_alloc) =
            create_accum_image(&ctx.device, allocator, extent)?;

        let system = Self {
            rt_set_layout,
            rt_set,
            pt_set_layout,
            pt_set,
            descriptor_pool,
            pt_pipeline_layout,
            pt_pipeline,
            accum_image,
            accum_view,
            accum_alloc: Some(accum_alloc),
            extent,
            tlas: None,
            tlas_buffer: None,
            instances_buffer: None,
            instances_addr: 0,
            accum_frame_count: 0,
        };
        system.update_image_descriptors(&ctx.device, hdr_view);

        log::info!(
            "Initialized RayTracingSystem: VK_KHR_ray_query + {}x{} RGBA32F Path Tracing accumulator",
            extent.width,
            extent.height
        );
        Ok(system)
    }

    pub fn has_tlas(&self) -> bool {
        self.tlas.is_some()
    }

    pub fn reset_accumulation(&mut self) {
        self.accum_frame_count = 0;
    }

    fn update_image_descriptors(&self, device: &ash::Device, hdr_view: vk::ImageView) {
        let accum_info = vk::DescriptorImageInfo::default()
            .image_view(self.accum_view)
            .image_layout(vk::ImageLayout::GENERAL);
        let hdr_info = vk::DescriptorImageInfo::default()
            .image_view(hdr_view)
            .image_layout(vk::ImageLayout::GENERAL);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.pt_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&accum_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.pt_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&hdr_info)),
        ];
        // SAFETY: `pt_set`, `accum_view`, and `hdr_view` are valid.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }
    }

    fn update_tlas_descriptors(&self, device: &ash::Device, tlas: vk::AccelerationStructureKHR) {
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(std::slice::from_ref(&tlas));
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.rt_set)
                .dst_binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write),
        ];
        // SAFETY: `tlas` and `rt_set` are valid.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }

        let mut as_write_pt = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(std::slice::from_ref(&tlas));
        let writes_pt = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.pt_set)
                .dst_binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write_pt),
        ];
        // SAFETY: `tlas` and `pt_set` are valid.
        unsafe {
            device.update_descriptor_sets(&writes_pt, &[]);
        }
    }

    pub fn resize(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
        hdr_view: vk::ImageView,
    ) -> Result<()> {
        // SAFETY: Caller waited for `device_wait_idle()`.
        unsafe {
            if self.accum_view != vk::ImageView::null() {
                device.destroy_image_view(self.accum_view, None);
            }
            if let Some(alloc) = self.accum_alloc.take() {
                let _ = allocator.free(alloc);
            }
            if self.accum_image != vk::Image::null() {
                device.destroy_image(self.accum_image, None);
            }
        }
        let (img, view, alloc) = create_accum_image(device, allocator, extent)?;
        self.accum_image = img;
        self.accum_view = view;
        self.accum_alloc = Some(alloc);
        self.extent = extent;
        self.accum_frame_count = 0;
        self.update_image_descriptors(device, hdr_view);
        Ok(())
    }

    /// Rebuilds the hardware Top-Level Acceleration Structure (TLAS) from all active scene instances.
    pub fn rebuild_tlas(
        &mut self,
        ctx: &VulkanContext,
        allocator: &mut Allocator,
        inputs: &[RtInstanceInput],
    ) -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        let accel = ctx
            .accel_struct_loader
            .as_ref()
            .ok_or_else(|| anyhow!("hardware ray tracing not available"))?;

        // SAFETY: Wait idle before replacing TLAS & instances buffer.
        unsafe {
            ctx.device.device_wait_idle()?;
            if let Some(old_tlas) = self.tlas.take() {
                accel.destroy_acceleration_structure(old_tlas, None);
            }
            if let Some(mut buf) = self.tlas_buffer.take() {
                buf.destroy(&ctx.device, allocator);
            }
            if let Some(mut buf) = self.instances_buffer.take() {
                buf.destroy(&ctx.device, allocator);
            }
        }

        let mut vk_instances = Vec::with_capacity(inputs.len());
        let mut gpu_instances = Vec::with_capacity(inputs.len());

        for (idx, item) in inputs.iter().enumerate() {
            let cols = item.transform.to_cols_array_2d();
            let matrix = vk::TransformMatrixKHR {
                matrix: [
                    cols[0][0], cols[1][0], cols[2][0], cols[3][0],
                    cols[0][1], cols[1][1], cols[2][1], cols[3][1],
                    cols[0][2], cols[1][2], cols[2][2], cols[3][2],
                ],
            };
            let flags = if item.opaque {
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                    | vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE
            } else {
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                    | vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE
            };
            vk_instances.push(vk::AccelerationStructureInstanceKHR {
                transform: matrix,
                instance_custom_index_and_mask: vk::Packed24_8::new(idx as u32, 0xFF),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    flags.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: item.blas_addr,
                },
            });
            gpu_instances.push(item.gpu_instance);
        }

        // Upload `VkAccelerationStructureInstanceKHR[]` to GPU
        let inst_bytes = unsafe {
            std::slice::from_raw_parts(
                vk_instances.as_ptr().cast::<u8>(),
                std::mem::size_of_val(vk_instances.as_slice()),
            )
        };
        let mut vk_inst_buf = GpuBuffer::new(
            &ctx.device,
            allocator,
            "tlas_vk_instances",
            inst_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::CpuToGpu,
        )?;
        vk_inst_buf.write_slice(inst_bytes)?;
        let vk_inst_addr = vk_inst_buf.device_address()?;

        let instances_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: vk_inst_addr,
            });
        let geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: instances_data,
            });

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(std::slice::from_ref(&geometry));

        let instance_count = vk_instances.len() as u32;
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: `build_info` is valid.
        unsafe {
            accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[instance_count],
                &mut sizes,
            );
        }

        let tlas_buf = GpuBuffer::new(
            &ctx.device,
            allocator,
            "tlas_storage",
            sizes.acceleration_structure_size.max(256),
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::GpuOnly,
        )?;
        let as_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(tlas_buf.vk_buffer())
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        // SAFETY: `tlas_buf` is valid.
        let tlas_handle = unsafe { accel.create_acceleration_structure(&as_info, None) }
            .context("failed to create TLAS")?;

        let mut scratch = GpuBuffer::new(
            &ctx.device,
            allocator,
            "tlas_scratch",
            sizes.build_scratch_size + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::GpuOnly,
        )?;
        let scratch_addr = align_up_256(scratch.device_address()?);

        let build_info_exec = build_info
            .dst_acceleration_structure(tlas_handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_addr,
            });
        let range_info = vk::AccelerationStructureBuildRangeInfoKHR {
            primitive_count: instance_count,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };

        let build_res = submit_as_build(ctx, accel, &build_info_exec, &range_info);

        // SAFETY: `submit_as_build` waited on fence.
        unsafe {
            scratch.destroy(&ctx.device, allocator);
            vk_inst_buf.destroy(&ctx.device, allocator);
        }
        build_res?;

        let instances_buffer = GpuBuffer::new_device_local_from_slice(
            ctx,
            allocator,
            "rt_gpu_instances_bda",
            &gpu_instances,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let instances_addr = instances_buffer.device_address()?;

        self.tlas = Some(tlas_handle);
        self.tlas_buffer = Some(tlas_buf);
        self.instances_buffer = Some(instances_buffer);
        self.instances_addr = instances_addr;
        self.update_tlas_descriptors(&ctx.device, tlas_handle);
        self.accum_frame_count = 0;

        Ok(())
    }

    /// Dispatches one progressive sample per pixel of `pathtrace.comp` into `accum_image` + `hdr_image`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_pathtrace_pass(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        hdr_image: vk::Image,
        ibl_set: vk::DescriptorSet,
        bindless_set: vk::DescriptorSet,
        scene_addr: vk::DeviceAddress,
        inv_view_proj: Mat4,
        max_bounces: u32,
    ) {
        if self.tlas.is_none() || self.instances_addr == 0 {
            return;
        }
        let color_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let accum_old_layout = if self.accum_frame_count == 0 {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::GENERAL
        };

        let barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                )
                .old_layout(accum_old_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.accum_image)
                .subresource_range(color_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(hdr_image)
                .subresource_range(color_sub),
        ];

        let pcs = PtPushConstants {
            scene_addr,
            instances_addr: self.instances_addr,
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            pt_params: [
                self.accum_frame_count as f32,
                max_bounces.clamp(1, 6) as f32,
                0.018, // Soft physical sun disc angular radius (~1°)
                0.0,
            ],
        };

        let sets = [self.pt_set, ibl_set, bindless_set];
        let gx = self.extent.width.div_ceil(8);
        let gy = self.extent.height.div_ceil(8);

        // SAFETY: `cmd` is recording; TLAS, images, and descriptor sets are valid.
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pt_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pt_pipeline_layout,
                0,
                &sets,
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.pt_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pcs),
            );
            device.cmd_dispatch(cmd, gx, gy, 1);
        }

        self.accum_frame_count = self.accum_frame_count.saturating_add(1);
    }

    /// Destroys all acceleration structures, buffers, accumulation image, and compute pipeline.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed.
    pub unsafe fn destroy(&mut self, ctx: &VulkanContext, allocator: &mut Allocator) {
        // SAFETY: GPU is idle.
        unsafe {
            if let Some(ref accel) = ctx.accel_struct_loader {
                if let Some(tlas) = self.tlas.take() {
                    accel.destroy_acceleration_structure(tlas, None);
                }
            }
            if let Some(mut buf) = self.tlas_buffer.take() {
                buf.destroy(&ctx.device, allocator);
            }
            if let Some(mut buf) = self.instances_buffer.take() {
                buf.destroy(&ctx.device, allocator);
            }
            if self.accum_view != vk::ImageView::null() {
                ctx.device.destroy_image_view(self.accum_view, None);
                self.accum_view = vk::ImageView::null();
            }
            if let Some(alloc) = self.accum_alloc.take() {
                let _ = allocator.free(alloc);
            }
            if self.accum_image != vk::Image::null() {
                ctx.device.destroy_image(self.accum_image, None);
                self.accum_image = vk::Image::null();
            }
            ctx.device.destroy_pipeline(self.pt_pipeline, None);
            ctx.device.destroy_pipeline_layout(self.pt_pipeline_layout, None);
            ctx.device.destroy_descriptor_pool(self.descriptor_pool, None);
            ctx.device
                .destroy_descriptor_set_layout(self.pt_set_layout, None);
            ctx.device
                .destroy_descriptor_set_layout(self.rt_set_layout, None);
        }
    }
}

fn align_up_256(addr: u64) -> u64 {
    (addr + 255) & !255
}

fn submit_as_build(
    ctx: &VulkanContext,
    accel: &ash::khr::acceleration_structure::Device,
    build_info: &vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    range_info: &vk::AccelerationStructureBuildRangeInfoKHR,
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

        // SAFETY: Recording one-time AS build command buffer.
        unsafe {
            ctx.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            accel.cmd_build_acceleration_structures(
                cmd,
                std::slice::from_ref(build_info),
                &[std::slice::from_ref(range_info)],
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

fn create_accum_image(
    device: &ash::Device,
    allocator: &mut Allocator,
    extent: vk::Extent2D,
) -> Result<(vk::Image, vk::ImageView, Allocation)> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R32G32B32A32_SFLOAT)
        .extent(vk::Extent3D {
            width: extent.width.max(1),
            height: extent.height.max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::STORAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    // SAFETY: `device` is valid.
    let image = unsafe { device.create_image(&info, None) }?;
    // SAFETY: `image` belongs to `device`.
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let allocation = allocator
        .allocate(&AllocationCreateDesc {
            name: "pt_accum_rgba32f",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })
        .map_err(|e| anyhow!("failed to allocate path tracing accum image: {e}"))?;
    // SAFETY: `allocation` satisfies `image` requirements.
    unsafe {
        device.bind_image_memory(image, allocation.memory(), allocation.offset())?;
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R32G32B32A32_SFLOAT)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` is bound.
    let view = unsafe { device.create_image_view(&view_info, None) }?;
    Ok((image, view, allocation))
}

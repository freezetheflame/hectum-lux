use std::env;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::renderer::depth::DepthTarget;

/// Frame-global camera, sun shadow matrix, and studio lighting uniform block via BDA (`224` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SceneGpuData {
    pub view_proj: [[f32; 4]; 4],
    pub light_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_ambient: [f32; 4],
    pub ground_ambient: [f32; 4],
    pub render_params: [f32; 4],
}

// SAFETY: `SceneGpuData` is `#[repr(C)]` containing solely `f32` arrays (`224` bytes, zero padding).
unsafe impl Zeroable for SceneGpuData {}
// SAFETY: All bit patterns are valid for `f32` arrays with zero padding.
unsafe impl Pod for SceneGpuData {}

/// Per-object draw packet sent via `vkCmdPushConstants` (`112` bytes <= 128-byte Vulkan minimum).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MeshPushConstants {
    pub scene_data_addr: vk::DeviceAddress,
    pub vertex_buffer_addr: vk::DeviceAddress,
    pub model: [[f32; 4]; 4],
    pub base_color_metallic: [f32; 4],
    pub material_params: [f32; 4],
}

// SAFETY: `MeshPushConstants` is `#[repr(C)]`: two `u64`s (`16`B) + 24 `f32`s (`96`B) = `112` bytes, zero padding.
unsafe impl Zeroable for MeshPushConstants {}
// SAFETY: All fields are `u64` / `f32` with zero inter-field or trailing struct padding.
unsafe impl Pod for MeshPushConstants {}

/// Owns a compiled Vulkan 1.3 Dynamic Rendering `VkPipeline` and its `VkPipelineLayout`.
pub struct GraphicsPipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

impl GraphicsPipeline {
    /// Compiles the 3D lit mesh pipeline (`mesh3d.vert.spv` + `mesh3d.frag.spv`) binding `shadow_set_layout`.
    pub fn new_mesh3d(
        device: &ash::Device,
        color_attachment_format: vk::Format,
        shadow_set_layout: vk::DescriptorSetLayout,
    ) -> Result<Self> {
        let vert_module = load_shader_module(device, "mesh3d.vert.spv")?;
        let frag_module = match load_shader_module(device, "mesh3d.frag.spv") {
            Ok(module) => module,
            Err(err) => {
                // SAFETY: `vert_module` is unreferenced and destroyed before propagating error.
                unsafe { device.destroy_shader_module(vert_module, None) };
                return Err(err);
            }
        };

        let build_res = Self::build_mesh3d_pipeline(
            device,
            vert_module,
            frag_module,
            color_attachment_format,
            shadow_set_layout,
        );

        // SAFETY: `VkShaderModule`s are no longer needed once `VkPipeline` compilation finishes.
        unsafe {
            device.destroy_shader_module(frag_module, None);
            device.destroy_shader_module(vert_module, None);
        }

        build_res
    }

    fn build_mesh3d_pipeline(
        device: &ash::Device,
        vert_module: vk::ShaderModule,
        frag_module: vk::ShaderModule,
        color_attachment_format: vk::Format,
        shadow_set_layout: vk::DescriptorSetLayout,
    ) -> Result<Self> {
        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<MeshPushConstants>() as u32,
        };

        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&shadow_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_constant_range));

        // SAFETY: `device` and `layout_info` are valid.
        let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .context("failed to create 3D mesh VkPipelineLayout")?;

        let shader_stages = [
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
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
            .primitive_restart_enable(false);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(vk::PolygonMode::FILL)
            .line_width(1.0)
            .cull_mode(vk::CullModeFlags::BACK)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(false);

        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .sample_shading_enable(false)
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL)
            .depth_bounds_test_enable(false)
            .stencil_test_enable(false);

        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false);

        let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .attachments(std::slice::from_ref(&color_blend_attachment));

        let mut pipeline_rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(std::slice::from_ref(&color_attachment_format))
            .depth_attachment_format(DepthTarget::FORMAT);

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blending)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .push_next(&mut pipeline_rendering);

        // SAFETY: All stage modules, `layout`, and dynamic rendering create-info pointers are valid.
        let pipeline = match unsafe {
            device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&pipeline_info),
                None,
            )
        } {
            Ok(pipelines) => pipelines[0],
            Err((_, err)) => {
                // SAFETY: Clean up `layout` before returning pipeline compilation error.
                unsafe { device.destroy_pipeline_layout(layout, None) };
                return Err(err).context("failed to compile 3D mesh VkPipeline");
            }
        };

        log::info!(
            "Compiled 3D Dynamic Rendering pipeline (color = {:?}, depth = {:?}, shadow PCF bound)",
            color_attachment_format,
            DepthTarget::FORMAT
        );

        Ok(Self { pipeline, layout })
    }

    /// Destroys the graphics pipeline and its layout.
    ///
    /// # Safety
    /// Caller must ensure no in-flight command buffers are using this pipeline.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Caller guarantees GPU idle and valid `device`.
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.layout, None);
                self.layout = vk::PipelineLayout::null();
            }
        }
    }
}

pub fn load_shader_module(device: &ash::Device, spv_file_name: &str) -> Result<vk::ShaderModule> {
    let path = resolve_shader_path(spv_file_name)?;
    let raw_bytes = fs::read(&path)
        .with_context(|| format!("failed to read SPIR-V file '{}'", path.display()))?;

    let words = ash::util::read_spv(&mut Cursor::new(&raw_bytes))
        .with_context(|| format!("invalid SPIR-V binary '{}'", path.display()))?;

    let create_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `words` is a valid, 4-byte-aligned SPIR-V word slice.
    unsafe { device.create_shader_module(&create_info, None) }
        .with_context(|| format!("failed to create VkShaderModule for '{}'", path.display()))
}

fn resolve_shader_path(spv_file_name: &str) -> Result<PathBuf> {
    let workspace_candidate = Path::new("target").join("shaders").join(spv_file_name);
    if workspace_candidate.exists() {
        return Ok(workspace_candidate);
    }

    if let Ok(exe_path) = env::current_exe() {
        if let Some(target_dir) = exe_path.parent().and_then(Path::parent) {
            let exe_candidate = target_dir.join("shaders").join(spv_file_name);
            if exe_candidate.exists() {
                return Ok(exe_candidate);
            }
        }
    }

    bail!("could not locate compiled SPIR-V shader '{spv_file_name}' under 'target/shaders/'");
}

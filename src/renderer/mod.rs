pub mod buffer;
pub mod context;
pub mod depth;
pub mod frame;
pub mod ibl;
pub mod pipeline;
pub mod postprocess;
pub mod raytracing;
pub mod screenshot;
pub mod shadow;
pub mod ssao;
pub mod swapchain;
pub mod textures;
pub mod ui;

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::mem::ManuallyDrop;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ash::vk;
use glam::{Mat4, Quat, Vec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use thiserror::Error;

use crate::renderer::buffer::GpuBuffer;
use crate::renderer::context::VulkanContext;
use crate::renderer::depth::DepthTarget;
use crate::renderer::frame::{FrameSync, MAX_FRAMES_IN_FLIGHT};
use crate::renderer::ibl::{IblSystem, SkyboxPushConstants};
use crate::renderer::pipeline::{
    GpuMaterial, GpuPointLight, GraphicsPipeline, MAX_POINT_LIGHTS, MeshPushConstants, SceneGpuData,
};
use crate::renderer::postprocess::PostProcessSystem;
use crate::renderer::raytracing::{GpuBlas, GpuRtInstance, RayTracingSystem, RtInstanceInput};
use crate::renderer::screenshot::PendingScreenshot;
use crate::renderer::shadow::{ShadowPushConstants, ShadowSystem};
use crate::renderer::ssao::{SsaoPushConstants, SsaoSystem};
use crate::renderer::swapchain::SwapchainState;
use crate::renderer::textures::BindlessTexturePool;
use crate::renderer::ui::EguiRenderer;
use crate::scene::SceneConfig;
use crate::scene::culling::{Aabb, Frustum};
use crate::scene::gltf_loader::load_gltf_scene;
use crate::scene::mesh::{CpuMesh, MeshVertex, PrimitiveKind};
use crate::scene::skinning::{SkeletonData, VertexSkinWeights, apply_linear_blend_skinning};

#[derive(Debug, Error)]
pub enum RendererError {
    #[error(
        "Vulkan Validation Layer reported {count} error(s)/warning(s); \
         treated as a hard failure per project rules"
    )]
    ValidationFailure { count: usize },
}

struct GpuMesh {
    vertex_buffer: GpuBuffer,
    vertex_addr: vk::DeviceAddress,
    index_buffer: GpuBuffer,
    index_addr: vk::DeviceAddress,
    index_count: u32,
    blas: Option<GpuBlas>,
}

struct GpuGltfPrimitive {
    mesh: GpuMesh,
    transform: Mat4,
    world_aabb: Aabb,
    material_index: u32,
    opaque: bool,
    rest_vertices: Option<Vec<MeshVertex>>,
    skin_index: Option<usize>,
    skin_weights: Option<Vec<VertexSkinWeights>>,
}

struct GpuGltfScene {
    source_path: String,
    primitives: Vec<GpuGltfPrimitive>,
    materials_buffer: GpuBuffer,
    materials_addr: vk::DeviceAddress,
    skeleton: Option<SkeletonData>,
    is_vrm0: bool,
    last_pose_hash: u64,
    total_triangles: u32,
}

pub struct UiFramePayload<'a> {
    pub textures_delta: &'a egui::TexturesDelta,
    pub clipped_primitives: &'a [egui::ClippedPrimitive],
    pub pixels_per_point: f32,
}

/// High-level safe Vulkan 1.3 3D + Hardware Ray Tracing / Path Tracing + Bindless glTF + HDR Bloom + IBL + SSAO + UI renderer.
pub struct Renderer {
    mesh_pipeline: GraphicsPipeline,
    mesh_pipeline_msaa: GraphicsPipeline,
    gltf_pipeline: GraphicsPipeline,
    gltf_pipeline_msaa: GraphicsPipeline,
    outline_pipeline: GraphicsPipeline,
    outline_pipeline_msaa: GraphicsPipeline,
    rt: RayTracingSystem,
    postprocess: PostProcessSystem,
    textures: BindlessTexturePool,
    gltf_scene: Option<GpuGltfScene>,
    char_gltf: Option<GpuGltfScene>,
    ssao: SsaoSystem,
    ibl: IblSystem,
    shadow: ShadowSystem,
    egui_renderer: EguiRenderer,
    meshes: HashMap<PrimitiveKind, GpuMesh>,
    scene_buffers: Vec<GpuBuffer>,
    depth: DepthTarget,
    msaa_depth: DepthTarget,
    swapchain: SwapchainState,
    render_extent: vk::Extent2D,
    last_render_scale: f32,
    frame_sync: FrameSync,
    allocator: ManuallyDrop<Allocator>,
    ctx: VulkanContext,
    framebuffer_resized: bool,
    rendered_frames: u64,
    last_cull_stats: Option<(u32, u32)>,
    last_tlas_hash: u64,
    last_pt_state_hash: u64,
}

impl Renderer {
    pub fn new(
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let mut ctx = VulkanContext::new(display_handle, window_handle)?;

        let mut allocator = match Allocator::new(&AllocatorCreateDesc {
            instance: ctx.instance.clone(),
            device: ctx.device.clone(),
            physical_device: ctx.physical_device,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        }) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: No child resources exist yet.
                unsafe { ctx.destroy() };
                return Err(anyhow!("failed to initialize gpu-allocator: {err}"));
            }
        };

        struct InitializedSubsystems {
            swapchain: SwapchainState,
            depth: DepthTarget,
            msaa_depth: DepthTarget,
            frame_sync: FrameSync,
            scene_buffers: Vec<GpuBuffer>,
            shadow: ShadowSystem,
            ibl: IblSystem,
            ssao: SsaoSystem,
            textures: BindlessTexturePool,
            postprocess: PostProcessSystem,
            rt: RayTracingSystem,
            mesh_pipeline: GraphicsPipeline,
            mesh_pipeline_msaa: GraphicsPipeline,
            gltf_pipeline: GraphicsPipeline,
            gltf_pipeline_msaa: GraphicsPipeline,
            outline_pipeline: GraphicsPipeline,
            outline_pipeline_msaa: GraphicsPipeline,
            egui_renderer: EguiRenderer,
        }

        let init_result = (|| -> Result<InitializedSubsystems> {
            let swapchain = SwapchainState::new(&ctx, width, height)?;
            let depth = DepthTarget::new(&ctx.device, &mut allocator, swapchain.extent)?;
            let msaa_depth = DepthTarget::new_with_samples(
                &ctx.device,
                &mut allocator,
                swapchain.extent,
                vk::SampleCountFlags::TYPE_4,
            )?;
            let frame_sync =
                FrameSync::new(&ctx.device, ctx.queue_family_index, swapchain.images.len())?;

            let mut scene_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
            for slot in 0..MAX_FRAMES_IN_FLIGHT {
                let buf = GpuBuffer::new(
                    &ctx.device,
                    &mut allocator,
                    &format!("scene_gpu_data_{slot}"),
                    std::mem::size_of::<SceneGpuData>() as vk::DeviceSize,
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    MemoryLocation::CpuToGpu,
                )?;
                scene_buffers.push(buf);
            }

            let shadow = ShadowSystem::new(&ctx.device, &mut allocator)?;
            let ibl = IblSystem::new(&ctx, &mut allocator, PostProcessSystem::HDR_FORMAT)?;
            let ssao = SsaoSystem::new(
                &ctx.device,
                &mut allocator,
                swapchain.extent,
                depth.view,
                shadow.pipeline_layout,
            )?;
            let textures = BindlessTexturePool::new(&ctx.device)?;
            let postprocess = PostProcessSystem::new(
                &ctx.device,
                &mut allocator,
                swapchain.extent,
                swapchain.format,
                depth.view,
            )?;
            let rt = RayTracingSystem::new(
                &ctx,
                &mut allocator,
                swapchain.extent,
                postprocess.hdr_view(),
                ibl.runtime_dsl,
                textures.descriptor_set_layout,
            )?;
            let mesh_pipeline = GraphicsPipeline::new_mesh3d(
                &ctx.device,
                PostProcessSystem::HDR_FORMAT,
                shadow.descriptor_set_layout,
                ibl.runtime_dsl,
                ssao.runtime_dsl,
                textures.descriptor_set_layout,
                rt.rt_set_layout,
                vk::CullModeFlags::BACK,
                vk::SampleCountFlags::TYPE_1,
            )?;
            let mesh_pipeline_msaa = GraphicsPipeline::new_mesh3d(
                &ctx.device,
                PostProcessSystem::HDR_FORMAT,
                shadow.descriptor_set_layout,
                ibl.runtime_dsl,
                ssao.runtime_dsl,
                textures.descriptor_set_layout,
                rt.rt_set_layout,
                vk::CullModeFlags::BACK,
                vk::SampleCountFlags::TYPE_4,
            )?;
            let gltf_pipeline = GraphicsPipeline::new_mesh3d(
                &ctx.device,
                PostProcessSystem::HDR_FORMAT,
                shadow.descriptor_set_layout,
                ibl.runtime_dsl,
                ssao.runtime_dsl,
                textures.descriptor_set_layout,
                rt.rt_set_layout,
                vk::CullModeFlags::NONE,
                vk::SampleCountFlags::TYPE_1,
            )?;
            let gltf_pipeline_msaa = GraphicsPipeline::new_mesh3d(
                &ctx.device,
                PostProcessSystem::HDR_FORMAT,
                shadow.descriptor_set_layout,
                ibl.runtime_dsl,
                ssao.runtime_dsl,
                textures.descriptor_set_layout,
                rt.rt_set_layout,
                vk::CullModeFlags::NONE,
                vk::SampleCountFlags::TYPE_4,
            )?;
            let outline_pipeline = GraphicsPipeline::new_outline(
                &ctx.device,
                PostProcessSystem::HDR_FORMAT,
                shadow.descriptor_set_layout,
                ibl.runtime_dsl,
                ssao.runtime_dsl,
                textures.descriptor_set_layout,
                rt.rt_set_layout,
                vk::SampleCountFlags::TYPE_1,
            )?;
            let outline_pipeline_msaa = GraphicsPipeline::new_outline(
                &ctx.device,
                PostProcessSystem::HDR_FORMAT,
                shadow.descriptor_set_layout,
                ibl.runtime_dsl,
                ssao.runtime_dsl,
                textures.descriptor_set_layout,
                rt.rt_set_layout,
                vk::SampleCountFlags::TYPE_4,
            )?;
            let egui_renderer = EguiRenderer::new(&ctx, &mut allocator, swapchain.format)?;

            Ok(InitializedSubsystems {
                swapchain,
                depth,
                msaa_depth,
                frame_sync,
                scene_buffers,
                shadow,
                ibl,
                ssao,
                textures,
                postprocess,
                rt,
                mesh_pipeline,
                mesh_pipeline_msaa,
                gltf_pipeline,
                gltf_pipeline_msaa,
                outline_pipeline,
                outline_pipeline_msaa,
                egui_renderer,
            })
        })();

        match init_result {
            Ok(sub) => {
                let render_extent = sub.swapchain.extent;
                Ok(Self {
                    mesh_pipeline: sub.mesh_pipeline,
                    mesh_pipeline_msaa: sub.mesh_pipeline_msaa,
                    gltf_pipeline: sub.gltf_pipeline,
                    gltf_pipeline_msaa: sub.gltf_pipeline_msaa,
                    outline_pipeline: sub.outline_pipeline,
                    outline_pipeline_msaa: sub.outline_pipeline_msaa,
                    rt: sub.rt,
                    postprocess: sub.postprocess,
                    textures: sub.textures,
                    gltf_scene: None,
                    char_gltf: None,
                    ssao: sub.ssao,
                    ibl: sub.ibl,
                    shadow: sub.shadow,
                    egui_renderer: sub.egui_renderer,
                    meshes: HashMap::new(),
                    scene_buffers: sub.scene_buffers,
                    depth: sub.depth,
                    msaa_depth: sub.msaa_depth,
                    swapchain: sub.swapchain,
                    render_extent,
                    last_render_scale: 1.0,
                    frame_sync: sub.frame_sync,
                    allocator: ManuallyDrop::new(allocator),
                    ctx,
                    framebuffer_resized: false,
                    rendered_frames: 0,
                    last_cull_stats: None,
                    last_tlas_hash: 0,
                    last_pt_state_hash: 0,
                })
            }
            Err(err) => {
                // SAFETY: Initialization aborted; clean up device and instance.
                unsafe {
                    let _ = ctx.device.device_wait_idle();
                }
                drop(allocator);
                // SAFETY: Allocator dropped before `ctx.destroy()`.
                unsafe { ctx.destroy() };
                Err(err)
            }
        }
    }

    pub fn gpu_name(&self) -> &str {
        &self.ctx.device_name
    }

    pub fn notify_resized(&mut self) {
        self.framebuffer_resized = true;
    }

    pub fn rendered_frames(&self) -> u64 {
        self.rendered_frames
    }

    pub fn cull_stats(&self) -> Option<(u32, u32)> {
        self.last_cull_stats
    }

    pub fn pathtrace_samples(&self) -> u32 {
        self.rt.accum_frame_count
    }

    pub fn has_active_skeleton(&self, scene: &SceneConfig) -> bool {
        self.active_char_gltf(scene)
            .is_some_and(|g| g.skeleton.is_some())
            || self
                .active_gltf_scene(scene)
                .is_some_and(|g| g.skeleton.is_some())
    }

    fn active_gltf_scene(&self, scene: &SceneConfig) -> Option<&GpuGltfScene> {
        let path = scene.gltf_scene_path.as_deref()?;
        self.gltf_scene.as_ref().filter(|g| g.source_path == path)
    }

    fn active_char_gltf(&self, scene: &SceneConfig) -> Option<&GpuGltfScene> {
        let path = scene.character_gltf_path.as_deref()?;
        self.char_gltf.as_ref().filter(|g| g.source_path == path)
    }

    pub fn active_triangle_count(&self, scene: &SceneConfig) -> u32 {
        let studio_tris: u32 = scene
            .objects
            .iter()
            .filter(|o| o.visible)
            .filter_map(|o| self.meshes.get(&o.primitive))
            .map(|m| m.index_count / 3)
            .sum();
        let env_tris = self
            .active_gltf_scene(scene)
            .map_or(0, |g| g.total_triangles);
        let char_tris = self
            .active_char_gltf(scene)
            .map_or(0, |g| g.total_triangles);
        studio_tris + env_tris + char_tris
    }

    fn upload_gltf_to_gpu(&mut self, path: &str) -> Result<GpuGltfScene> {
        let loaded = load_gltf_scene(path)?;
        let mut gpu_tex_ids = Vec::with_capacity(loaded.textures.len());
        for tex in &loaded.textures {
            let slot = self.textures.upload_rgba8(
                &self.ctx,
                &mut self.allocator,
                &tex.name,
                tex.width,
                tex.height,
                &tex.rgba,
                tex.srgb,
            )?;
            gpu_tex_ids.push(slot);
        }

        let map_tex = |opt: Option<usize>| -> u32 {
            opt.and_then(|i| gpu_tex_ids.get(i).copied())
                .unwrap_or(BindlessTexturePool::NO_TEXTURE)
        };

        let gpu_materials: Vec<GpuMaterial> = loaded
            .materials
            .iter()
            .map(|m| GpuMaterial {
                base_color_factor: m.base_color_factor,
                mr_ao_emissive: [
                    m.metallic_factor,
                    m.roughness_factor,
                    m.alpha_cutoff,
                    m.material_class,
                ],
                tex_indices: [
                    map_tex(m.albedo_tex),
                    map_tex(m.normal_tex),
                    map_tex(m.metallic_roughness_tex),
                    map_tex(m.occlusion_tex),
                ],
            })
            .collect();

        let materials_buffer = GpuBuffer::new_device_local_from_slice(
            &self.ctx,
            &mut self.allocator,
            "gltf_materials_bda",
            &gpu_materials,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let materials_addr = materials_buffer.device_address()?;

        let rt_buf_flags = if self.ctx.ray_tracing_supported {
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            vk::BufferUsageFlags::empty()
        };

        let mut primitives = Vec::with_capacity(loaded.primitives.len());
        for (idx, prim) in loaded.primitives.into_iter().enumerate() {
            let vertex_count = prim.mesh.vertices.len() as u32;
            let is_skinned = prim.skin_index.is_some() && prim.skin_weights.is_some();
            let vertex_buffer = if is_skinned {
                let mut vb = GpuBuffer::new(
                    &self.ctx.device,
                    &mut self.allocator,
                    &format!("gltf_skinned_vb_{idx}"),
                    std::mem::size_of_val(prim.mesh.vertices.as_slice()) as vk::DeviceSize,
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | rt_buf_flags,
                    MemoryLocation::CpuToGpu,
                )?;
                vb.write_slice(&prim.mesh.vertices)?;
                vb
            } else {
                GpuBuffer::new_device_local_from_slice(
                    &self.ctx,
                    &mut self.allocator,
                    &format!("gltf_vb_{idx}"),
                    &prim.mesh.vertices,
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | rt_buf_flags,
                )?
            };
            let vertex_addr = vertex_buffer.device_address()?;
            let index_buffer = GpuBuffer::new_device_local_from_slice(
                &self.ctx,
                &mut self.allocator,
                &format!("gltf_ib_{idx}"),
                &prim.mesh.indices,
                vk::BufferUsageFlags::INDEX_BUFFER | rt_buf_flags,
            )?;
            let index_addr = if self.ctx.ray_tracing_supported {
                index_buffer.device_address()?
            } else {
                0
            };
            let index_count = prim.mesh.indices.len() as u32;
            let opaque = loaded
                .materials
                .get(prim.material_index)
                .is_none_or(|m| m.alpha_cutoff <= 0.0);
            let blas = if self.ctx.ray_tracing_supported && index_count >= 3 {
                Some(GpuBlas::build(
                    &self.ctx,
                    &mut self.allocator,
                    &format!("gltf_{idx}"),
                    vertex_addr,
                    vertex_count,
                    index_addr,
                    index_count / 3,
                    opaque,
                )?)
            } else {
                None
            };
            primitives.push(GpuGltfPrimitive {
                mesh: GpuMesh {
                    vertex_buffer,
                    vertex_addr,
                    index_buffer,
                    index_addr,
                    index_count,
                    blas,
                },
                transform: prim.transform,
                world_aabb: prim.world_aabb,
                material_index: prim.material_index as u32,
                opaque,
                rest_vertices: if is_skinned {
                    Some(prim.mesh.vertices)
                } else {
                    None
                },
                skin_index: prim.skin_index,
                skin_weights: prim.skin_weights,
            });
        }

        log::info!(
            "Uploaded glTF '{}' to GPU ({} textures in Bindless Set 3, {} materials via BDA, {} meshes)",
            path,
            gpu_tex_ids.len(),
            gpu_materials.len(),
            primitives.len()
        );

        Ok(GpuGltfScene {
            source_path: path.to_owned(),
            primitives,
            materials_buffer,
            materials_addr,
            skeleton: loaded.skeleton,
            is_vrm0: loaded.is_vrm0,
            last_pose_hash: 0,
            total_triangles: loaded.total_triangles,
        })
    }

    fn destroy_gltf_scene(&mut self, mut old: GpuGltfScene) {
        // SAFETY: Caller waited for `device_wait_idle()`.
        unsafe {
            old.materials_buffer
                .destroy(&self.ctx.device, &mut self.allocator);
            for mut p in old.primitives.drain(..) {
                if let Some(mut blas) = p.mesh.blas.take() {
                    blas.destroy(&self.ctx, &mut self.allocator);
                }
                p.mesh
                    .vertex_buffer
                    .destroy(&self.ctx.device, &mut self.allocator);
                p.mesh
                    .index_buffer
                    .destroy(&self.ctx.device, &mut self.allocator);
            }
        }
    }

    fn ensure_gltf_scene_loaded(&mut self, scene: &SceneConfig) -> Result<()> {
        if let Some(ref path) = scene.gltf_scene_path {
            if !self
                .gltf_scene
                .as_ref()
                .is_some_and(|g| g.source_path == *path)
            {
                // SAFETY: Wait idle before releasing any previously uploaded environment glTF.
                unsafe { self.ctx.device.device_wait_idle()? };
                if let Some(old) = self.gltf_scene.take() {
                    self.destroy_gltf_scene(old);
                }
                self.gltf_scene = Some(self.upload_gltf_to_gpu(path)?);
            }
        }
        if let Some(ref path) = scene.character_gltf_path {
            if !self
                .char_gltf
                .as_ref()
                .is_some_and(|g| g.source_path == *path)
            {
                // SAFETY: Wait idle before releasing any previously uploaded character glTF.
                unsafe { self.ctx.device.device_wait_idle()? };
                if let Some(old) = self.char_gltf.take() {
                    self.destroy_gltf_scene(old);
                }
                self.char_gltf = Some(self.upload_gltf_to_gpu(path)?);
            }
        }
        Ok(())
    }

    fn ensure_gltf_pose_updated(&mut self, scene: &SceneConfig) -> Result<()> {
        let mut hasher = DefaultHasher::new();
        scene.pose.preset.hash(&mut hasher);
        scene.pose.head_yaw_deg.to_bits().hash(&mut hasher);
        scene.pose.head_pitch_deg.to_bits().hash(&mut hasher);
        scene.pose.arm_relax_deg.to_bits().hash(&mut hasher);
        scene.pose.torso_twist_deg.to_bits().hash(&mut hasher);
        let pose_hash = hasher.finish();

        for (slot_opt, active_path) in [
            (&mut self.char_gltf, scene.character_gltf_path.as_deref()),
            (&mut self.gltf_scene, scene.gltf_scene_path.as_deref()),
        ] {
            let Some(expected_path) = active_path else {
                continue;
            };
            let Some(gltf) = slot_opt.as_mut() else {
                continue;
            };
            if gltf.source_path != expected_path || gltf.last_pose_hash == pose_hash {
                continue;
            }
            let Some(ref skeleton) = gltf.skeleton else {
                continue;
            };

            // SAFETY: Wait for GPU idle before rewriting skinned vertex buffers & rebuilding BLASes.
            unsafe {
                self.ctx.device.device_wait_idle()?;
            }

            let joint_palettes = skeleton.evaluate_skin_matrices(&scene.pose);
            let mut skinned_scratch = Vec::new();

            for (idx, prim) in gltf.primitives.iter_mut().enumerate() {
                let (Some(rest), Some(skin_idx), Some(weights)) = (
                    prim.rest_vertices.as_deref(),
                    prim.skin_index,
                    prim.skin_weights.as_deref(),
                ) else {
                    continue;
                };
                let Some(joints) = joint_palettes.get(skin_idx) else {
                    continue;
                };

                apply_linear_blend_skinning(rest, weights, joints, &mut skinned_scratch);
                prim.mesh.vertex_buffer.write_slice(&skinned_scratch)?;
                prim.world_aabb = Aabb::from_points(
                    skinned_scratch
                        .iter()
                        .map(|v| Vec3::from_array(v.position)),
                );

                if self.ctx.ray_tracing_supported && prim.mesh.index_count >= 3 {
                    if let Some(mut old_blas) = prim.mesh.blas.take() {
                        // SAFETY: GPU is idle.
                        unsafe { old_blas.destroy(&self.ctx, &mut self.allocator) };
                    }
                    prim.mesh.blas = Some(GpuBlas::build(
                        &self.ctx,
                        &mut self.allocator,
                        &format!("gltf_posed_{idx}"),
                        prim.mesh.vertex_addr,
                        skinned_scratch.len() as u32,
                        prim.mesh.index_addr,
                        prim.mesh.index_count / 3,
                        prim.opaque,
                    )?);
                }
            }

            gltf.last_pose_hash = pose_hash;
            self.last_tlas_hash = 0;
        }
        Ok(())
    }

    fn ensure_scene_meshes_uploaded(&mut self, scene: &SceneConfig) -> Result<()> {
        let rt_buf_flags = if self.ctx.ray_tracing_supported {
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            vk::BufferUsageFlags::empty()
        };
        for obj in scene.objects.iter().filter(|o| o.visible) {
            if self.meshes.contains_key(&obj.primitive) {
                continue;
            }
            let kind = obj.primitive;
            let cpu_mesh = CpuMesh::generate(kind)?;
            let label = kind.label();
            let vertex_count = cpu_mesh.vertices.len() as u32;
            let vertex_buffer = GpuBuffer::new_device_local_from_slice(
                &self.ctx,
                &mut self.allocator,
                &format!("mesh_vb_{label}"),
                &cpu_mesh.vertices,
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | rt_buf_flags,
            )?;
            let vertex_addr = vertex_buffer.device_address()?;
            let index_buffer = GpuBuffer::new_device_local_from_slice(
                &self.ctx,
                &mut self.allocator,
                &format!("mesh_ib_{label}"),
                &cpu_mesh.indices,
                vk::BufferUsageFlags::INDEX_BUFFER | rt_buf_flags,
            )?;
            let index_addr = if self.ctx.ray_tracing_supported {
                index_buffer.device_address()?
            } else {
                0
            };
            let index_count = cpu_mesh.indices.len() as u32;
            let blas = if self.ctx.ray_tracing_supported && index_count >= 3 {
                Some(GpuBlas::build(
                    &self.ctx,
                    &mut self.allocator,
                    label,
                    vertex_addr,
                    vertex_count,
                    index_addr,
                    index_count / 3,
                    true,
                )?)
            } else {
                None
            };
            self.meshes.insert(
                kind,
                GpuMesh {
                    vertex_buffer,
                    vertex_addr,
                    index_buffer,
                    index_addr,
                    index_count,
                    blas,
                },
            );
        }
        Ok(())
    }

    fn ensure_tlas_up_to_date(&mut self, scene: &SceneConfig) -> Result<()> {
        if !self.ctx.ray_tracing_supported {
            return Ok(());
        }

        let mut hasher = DefaultHasher::new();
        scene.gltf_scene_path.hash(&mut hasher);
        scene.character_gltf_path.hash(&mut hasher);
        scene.character_position.x.to_bits().hash(&mut hasher);
        scene.character_position.y.to_bits().hash(&mut hasher);
        scene.character_position.z.to_bits().hash(&mut hasher);
        scene.character_yaw_deg.to_bits().hash(&mut hasher);
        for obj in scene.objects.iter().filter(|o| o.visible) {
            (obj.primitive as u32).hash(&mut hasher);
            for f in obj.model_matrix().to_cols_array() {
                f.to_bits().hash(&mut hasher);
            }
            for f in obj.base_color {
                f.to_bits().hash(&mut hasher);
            }
            obj.metallic.to_bits().hash(&mut hasher);
            obj.roughness.to_bits().hash(&mut hasher);
            obj.emissive.to_bits().hash(&mut hasher);
        }
        let tlas_hash = hasher.finish();

        if self.rt.has_tlas() && tlas_hash == self.last_tlas_hash {
            return Ok(());
        }

        let mut inputs = Vec::new();
        for obj in scene.objects.iter().filter(|o| o.visible) {
            let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                continue;
            };
            let Some(ref blas) = gpu_mesh.blas else {
                continue;
            };
            inputs.push(RtInstanceInput {
                blas_addr: blas.device_address,
                transform: obj.model_matrix(),
                opaque: true,
                gpu_instance: GpuRtInstance {
                    vertex_addr: gpu_mesh.vertex_addr,
                    index_addr: gpu_mesh.index_addr,
                    base_color_metallic: [
                        obj.base_color[0],
                        obj.base_color[1],
                        obj.base_color[2],
                        obj.metallic,
                    ],
                    material_params: [
                        obj.roughness,
                        if obj.is_ground_grid { 1.0 } else { 0.0 },
                        obj.emissive,
                        -1.0,
                    ],
                    clearcoat_params: [obj.clearcoat, 0.06, 0.0, 0.0],
                },
            });
        }

        if let Some(gltf) = self.active_gltf_scene(scene) {
            for prim in &gltf.primitives {
                let Some(ref blas) = prim.mesh.blas else {
                    continue;
                };
                inputs.push(RtInstanceInput {
                    blas_addr: blas.device_address,
                    transform: prim.transform,
                    opaque: prim.opaque,
                    gpu_instance: GpuRtInstance {
                        vertex_addr: prim.mesh.vertex_addr,
                        index_addr: prim.mesh.index_addr,
                        base_color_metallic: [1.0, 1.0, 1.0, 0.0],
                        material_params: [0.6, 0.0, 0.0, prim.material_index as f32],
                        clearcoat_params: [0.0, 0.06, 0.0, 0.0],
                    },
                });
            }
        }

        if let Some(char_g) = self.active_char_gltf(scene) {
            let vrm0_turn = if char_g.is_vrm0 { 180.0_f32 } else { 0.0_f32 };
            let char_world = Mat4::from_rotation_translation(
                Quat::from_rotation_y((scene.character_yaw_deg + vrm0_turn).to_radians()),
                scene.character_position,
            );
            for prim in &char_g.primitives {
                let Some(ref blas) = prim.mesh.blas else {
                    continue;
                };
                inputs.push(RtInstanceInput {
                    blas_addr: blas.device_address,
                    transform: char_world * prim.transform,
                    opaque: prim.opaque,
                    gpu_instance: GpuRtInstance {
                        vertex_addr: prim.mesh.vertex_addr,
                        index_addr: prim.mesh.index_addr,
                        base_color_metallic: [1.0, 1.0, 1.0, 0.0],
                        material_params: [0.6, 0.0, 0.0, prim.material_index as f32],
                        clearcoat_params: [0.0, 0.06, 1.0, 0.0], // z=1.0 -> char_materials!
                    },
                });
            }
        }

        if !inputs.is_empty() {
            self.rt
                .rebuild_tlas(&self.ctx, &mut self.allocator, &inputs)?;
            self.last_tlas_hash = tlas_hash;
        }
        Ok(())
    }

    /// Executes:
    /// 1. Pass 0A: Sun Shadow Map (`2048x2048` D32_SFLOAT)
    /// 2. Pass 0B: Camera Depth Pre-Pass -> Compute Hemisphere SSAO + Bilateral Blur
    /// 3. Pass 1 : 3D PBR + Split-Sum IBL + Clearcoat + Specular AA + Specular Occlusion + Skybox
    /// 4. Pass 2 : Modern Dark-Glass Studio UI
    pub fn draw_frame(
        &mut self,
        window_width: u32,
        window_height: u32,
        scene: &SceneConfig,
        elapsed_sec: f32,
        ui_payload: Option<UiFramePayload<'_>>,
        capture_screenshot: Option<&Path>,
    ) -> Result<()> {
        if window_width == 0 || window_height == 0 {
            return Ok(());
        }

        if self.ibl.active_preset() != Some(scene.environment.preset) {
            self.ibl.ensure_environment_baked(
                &self.ctx,
                &mut self.allocator,
                scene.environment.preset,
            )?;
        }

        self.ensure_scene_meshes_uploaded(scene)?;
        self.ensure_gltf_scene_loaded(scene)?;
        self.ensure_gltf_pose_updated(scene)?;
        self.ensure_tlas_up_to_date(scene)?;

        if let Some(ref ui) = ui_payload {
            if !ui.textures_delta.set.is_empty() || !ui.textures_delta.free.is_empty() {
                self.egui_renderer.apply_textures_delta(
                    &self.ctx,
                    &mut self.allocator,
                    ui.textures_delta,
                )?;
            }
        }

        let frame_idx = self.frame_sync.current_frame;
        let in_flight_fence = self.frame_sync.frames[frame_idx].in_flight_fence;
        let image_available_sem = self.frame_sync.frames[frame_idx].image_available_semaphore;
        let cmd = self.frame_sync.frames[frame_idx].command_buffer;

        // SAFETY: `in_flight_fence` belongs to `self.ctx.device`.
        unsafe {
            self.ctx
                .device
                .wait_for_fences(std::slice::from_ref(&in_flight_fence), true, u64::MAX)
                .context("failed waiting on in_flight_fence")?;
        }

        // SAFETY: `image_available_sem` is unsignaled.
        let acquire_result = unsafe {
            self.swapchain.swapchain_loader.acquire_next_image(
                self.swapchain.swapchain,
                u64::MAX,
                image_available_sem,
                vk::Fence::null(),
            )
        };

        // Apply dynamic Render Scale (1.0x / 1.25x / 1.5x SSAA super-sampling) cleanly before acquiring swapchain!
        let scale = scene.post_process.render_scale.clamp(0.75, 2.0);
        let desired_render_extent = vk::Extent2D {
            width: ((self.swapchain.extent.width as f32 * scale).round() as u32).max(1),
            height: ((self.swapchain.extent.height as f32 * scale).round() as u32).max(1),
        };
        if desired_render_extent != self.render_extent {
            self.last_render_scale = scale;
            self.resize_render_targets(desired_render_extent)?;
        }

        let (image_index, acquire_suboptimal) = match acquire_result {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain(window_width, window_height)?;
                return Ok(());
            }
            Err(err) => return Err(err).context("failed to acquire swapchain image"),
        };

        // SAFETY: `in_flight_fence` is signaled and safe to reset.
        unsafe {
            self.ctx
                .device
                .reset_fences(std::slice::from_ref(&in_flight_fence))
                .context("failed to reset in_flight_fence")?;
        }

        let aspect =
            self.swapchain.extent.width as f32 / self.swapchain.extent.height.max(1) as f32;
        let proj_mat = scene.camera.projection_matrix(aspect);
        let view_mat = scene.camera.view_matrix();
        let view_proj_mat = proj_mat * view_mat;
        let inv_view_proj_mat = view_proj_mat.inverse();
        let light_vp_mat = scene.sun.light_view_proj_matrix(scene.camera.target);
        let eye = scene.camera.eye_position();
        let sun_dir = scene.sun.direction_to_sun();
        let env_rot_rad = scene.environment.rotation_deg.to_radians();
        let skybox_blur_lod = scene.environment.skybox_blur.clamp(0.0, 1.0) * 4.2;
        let show_skybox_f = if scene.environment.show_skybox {
            1.0
        } else {
            0.0
        };

        let inv_w = 1.0 / self.render_extent.width.max(1) as f32;
        let inv_h = 1.0 / self.render_extent.height.max(1) as f32;
        let gltf_materials_addr = self
            .active_gltf_scene(scene)
            .map_or(0, |g| g.materials_addr);
        let char_materials_addr = self
            .active_char_gltf(scene)
            .map_or(0, |g| g.materials_addr);
        let vrm0_turn = self
            .active_char_gltf(scene)
            .map_or(0.0_f32, |g| if g.is_vrm0 { 180.0 } else { 0.0 });
        let char_world_mat = Mat4::from_rotation_translation(
            Quat::from_rotation_y((scene.character_yaw_deg + vrm0_turn).to_radians()),
            scene.character_position,
        );

        // Compute CPU AABB Frustum Culling list for the active architectural glTF scene!
        let frustum = Frustum::from_view_proj(view_proj_mat);
        let visible_gltf_indices: Vec<usize> = if let Some(gltf) = self.active_gltf_scene(scene) {
            let total = gltf.primitives.len() as u32;
            let indices: Vec<usize> = gltf
                .primitives
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    !scene.post_process.frustum_culling || frustum.intersects_aabb(p.world_aabb)
                })
                .map(|(i, _)| i)
                .collect();
            self.last_cull_stats = Some((indices.len() as u32, total));
            indices
        } else {
            self.last_cull_stats = None;
            Vec::new()
        };

        // Pack active dynamic Point Lights (with organic fire-brazier flicker!)
        let mut gpu_point_lights = [GpuPointLight::default(); MAX_POINT_LIGHTS];
        let mut active_point_lights = 0usize;
        let pl_scale = scene.post_process.point_light_scale.max(0.0);
        for (idx, pl) in scene.point_lights.iter().filter(|l| l.enabled).enumerate() {
            if active_point_lights >= MAX_POINT_LIGHTS {
                break;
            }
            let flicker_mult = if pl.flicker && scene.animate_scene {
                let phase = idx as f32 * 1.91;
                1.0 + 0.14 * (elapsed_sec * 7.3 + phase).sin()
                    + 0.07 * (elapsed_sec * 17.1 + phase * 2.3).sin()
            } else {
                1.0
            };
            gpu_point_lights[active_point_lights] = GpuPointLight {
                pos_radius: [pl.position.x, pl.position.y, pl.position.z, pl.radius],
                color_intensity: [
                    pl.color[0],
                    pl.color[1],
                    pl.color[2],
                    pl.intensity * pl_scale * flicker_mult,
                ],
            };
            active_point_lights += 1;
        }

        let use_path_tracing = scene.post_process.path_tracing && self.rt.has_tlas();
        let use_rt_shadows =
            !use_path_tracing && scene.post_process.rt_shadows && self.rt.has_tlas();

        // Reset Path Tracing accumulation whenever camera, sun, environment, or scene state changes.
        if use_path_tracing {
            let mut pt_hasher = DefaultHasher::new();
            self.last_tlas_hash.hash(&mut pt_hasher);
            for f in view_proj_mat.to_cols_array() {
                f.to_bits().hash(&mut pt_hasher);
            }
            for f in [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                scene.sun.intensity,
                scene.sun.color[0],
                scene.sun.color[1],
                scene.sun.color[2],
                scene.environment.intensity,
                scene.environment.rotation_deg,
                scene.post_process.point_light_scale,
            ] {
                f.to_bits().hash(&mut pt_hasher);
            }
            scene.environment.preset.hash(&mut pt_hasher);
            scene.post_process.pt_max_bounces.hash(&mut pt_hasher);
            scene.style.shading_style.hash(&mut pt_hasher);
            scene.style.outline_enabled.hash(&mut pt_hasher);
            for f in [
                scene.style.toon_threshold,
                scene.style.toon_feather,
                scene.style.rim_strength,
                scene.style.shadow_tint[0],
                scene.style.shadow_tint[1],
                scene.style.shadow_tint[2],
            ] {
                f.to_bits().hash(&mut pt_hasher);
            }
            let pt_hash = pt_hasher.finish();
            if pt_hash != self.last_pt_state_hash {
                self.rt.reset_accumulation();
                self.last_pt_state_hash = pt_hash;
            }
        } else {
            self.rt.reset_accumulation();
            self.last_pt_state_hash = 0;
        }

        let scene_gpu = SceneGpuData {
            view_proj: view_proj_mat.to_cols_array_2d(),
            light_view_proj: light_vp_mat.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, scene.sun.intensity],
            sun_color: [
                scene.sun.color[0],
                scene.sun.color[1],
                scene.sun.color[2],
                1.0,
            ],
            sky_ambient: [
                scene.sky_ambient[0],
                scene.sky_ambient[1],
                scene.sky_ambient[2],
                1.0,
            ],
            ground_ambient: [
                scene.ground_ambient[0],
                scene.ground_ambient[1],
                scene.ground_ambient[2],
                1.0,
            ],
            render_params: [
                scene.sun.shadow_softness,
                if scene.sun.cast_shadows { 1.0 } else { 0.0 },
                scene.debug_view.shader_id(),
                scene.environment.intensity,
            ],
            ibl_params: [
                env_rot_rad,
                skybox_blur_lod,
                show_skybox_f,
                scene.environment.specular_aa,
            ],
            screen_params: [
                inv_w,
                inv_h,
                active_point_lights as f32,
                if use_rt_shadows { 1.0 } else { 0.0 },
            ],
            materials_addr: gltf_materials_addr,
            char_materials_addr,
            point_lights: gpu_point_lights,
            style_params: [
                scene.style.shading_style.shader_id(),
                scene.style.toon_threshold,
                scene.style.toon_feather,
                scene.style.rim_strength,
            ],
            shadow_tint_outline: [
                scene.style.shadow_tint[0],
                scene.style.shadow_tint[1],
                scene.style.shadow_tint[2],
                scene.style.outline_width_px * self.last_render_scale,
            ],
            outline_color_pad: [
                scene.style.outline_color[0],
                scene.style.outline_color[1],
                scene.style.outline_color[2],
                if !scene.style.outline_enabled {
                    0.0
                } else if scene.style.soft_face_outline {
                    2.0
                } else {
                    1.0
                },
            ],
        };
        self.scene_buffers[frame_idx].write_slice(std::slice::from_ref(&scene_gpu))?;
        let scene_data_addr = self.scene_buffers[frame_idx].device_address()?;

        let proj_cols = proj_mat.to_cols_array_2d();
        let ssao_pcs = SsaoPushConstants {
            proj: proj_cols,
            unproj: [
                1.0 / proj_cols[0][0],
                1.0 / proj_cols[1][1],
                proj_cols[2][2],
                proj_cols[3][2],
            ],
            params: [
                scene.environment.ssao_radius,
                0.025,
                scene.environment.ssao_strength,
                if scene.environment.ssao_enabled {
                    1.0
                } else {
                    0.0
                },
            ],
        };

        let img_idx = image_index as usize;
        let swapchain_image = self.swapchain.images[img_idx];
        let swapchain_view = self.swapchain.image_views[img_idx];
        let render_finished_sem = self.frame_sync.render_finished_semaphores[img_idx];
        let shadow_slot = &self.shadow.maps[frame_idx];

        let pending_screenshot = if capture_screenshot.is_some() {
            Some(PendingScreenshot::new(
                &self.ctx.device,
                &mut self.allocator,
                self.swapchain.extent,
                self.swapchain.format,
            )?)
        } else {
            None
        };

        // SAFETY: `in_flight_fence` guaranteed prior execution on `cmd` finished.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            self.ctx.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }

        let color_subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let depth_subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        if use_path_tracing {
            // --- HARDWARE PROGRESSIVE PATH TRACING MODE (skips Raster + Shadow Map + SSAO!) ---
            self.rt.record_pathtrace_pass(
                &self.ctx.device,
                cmd,
                self.postprocess.hdr_image(),
                self.ibl.runtime_set,
                self.textures.descriptor_set,
                scene_data_addr,
                inv_view_proj_mat,
                scene.post_process.pt_max_bounces,
            );
        } else {
        // --- PASS 0A: Sun Shadow Map + Camera Depth Pre-Pass ---
        let pre_depth_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(shadow_slot.image)
                .subresource_range(depth_subresource),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(self.depth.image)
                .subresource_range(depth_subresource),
        ];

        let shadow_depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(shadow_slot.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });

        let shadow_extent = vk::Extent2D {
            width: ShadowSystem::RESOLUTION,
            height: ShadowSystem::RESOLUTION,
        };
        let rendering_shadow = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: shadow_extent,
            })
            .layer_count(1)
            .depth_attachment(&shadow_depth_attachment);

        let viewport_shadow = vk::Viewport {
            x: 0.0,
            y: ShadowSystem::RESOLUTION as f32,
            width: ShadowSystem::RESOLUTION as f32,
            height: -(ShadowSystem::RESOLUTION as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor_shadow = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: shadow_extent,
        };

        let viewport_3d = vk::Viewport {
            x: 0.0,
            y: self.render_extent.height as f32,
            width: self.render_extent.width as f32,
            height: -(self.render_extent.height as f32),
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor_3d = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.render_extent,
        };

        let prepass_depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE) // Stored for Compute SSAO!
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });
        let rendering_prepass = vk::RenderingInfo::default()
            .render_area(scissor_3d)
            .layer_count(1)
            .depth_attachment(&prepass_depth_attachment);

        // SAFETY: `cmd` is recording; depth targets are valid.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pre_depth_barriers),
            );

            // 0A: Sun Shadow Map
            self.ctx
                .device
                .cmd_begin_rendering(cmd, &rendering_shadow);
            if scene.sun.cast_shadows {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow.pipeline,
                );
                self.ctx
                    .device
                    .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport_shadow));
                self.ctx
                    .device
                    .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor_shadow));

                for obj in scene
                    .objects
                    .iter()
                    .filter(|o| o.visible && !o.is_ground_grid)
                {
                    let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                        continue;
                    };
                    let shadow_pcs = ShadowPushConstants {
                        vertex_buffer_addr: gpu_mesh.vertex_addr,
                        light_mvp: (light_vp_mat * obj.model_matrix()).to_cols_array_2d(),
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        gpu_mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.shadow.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&shadow_pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
                }
                if let Some(gltf) = self.active_gltf_scene(scene) {
                    for prim in &gltf.primitives {
                        let shadow_pcs = ShadowPushConstants {
                            vertex_buffer_addr: prim.mesh.vertex_addr,
                            light_mvp: (light_vp_mat * prim.transform).to_cols_array_2d(),
                        };
                        self.ctx.device.cmd_bind_index_buffer(
                            cmd,
                            prim.mesh.index_buffer.vk_buffer(),
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.ctx.device.cmd_push_constants(
                            cmd,
                            self.shadow.pipeline_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            bytemuck::bytes_of(&shadow_pcs),
                        );
                        self.ctx.device.cmd_draw_indexed(
                            cmd,
                            prim.mesh.index_count,
                            1,
                            0,
                            0,
                            0,
                        );
                    }
                }
                if let Some(char_g) = self.active_char_gltf(scene) {
                    for prim in &char_g.primitives {
                        let shadow_pcs = ShadowPushConstants {
                            vertex_buffer_addr: prim.mesh.vertex_addr,
                            light_mvp: (light_vp_mat * char_world_mat * prim.transform)
                                .to_cols_array_2d(),
                        };
                        self.ctx.device.cmd_bind_index_buffer(
                            cmd,
                            prim.mesh.index_buffer.vk_buffer(),
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.ctx.device.cmd_push_constants(
                            cmd,
                            self.shadow.pipeline_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            bytemuck::bytes_of(&shadow_pcs),
                        );
                        self.ctx.device.cmd_draw_indexed(
                            cmd,
                            prim.mesh.index_count,
                            1,
                            0,
                            0,
                            0,
                        );
                    }
                }
            }
            self.ctx.device.cmd_end_rendering(cmd);

            // 0B: Camera Depth Pre-Pass for SSAO
            self.ctx
                .device
                .cmd_begin_rendering(cmd, &rendering_prepass);
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.ssao.depth_prepass_pipeline,
            );
            self.ctx
                .device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport_3d));
            self.ctx
                .device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor_3d));

            for obj in scene.objects.iter().filter(|o| o.visible) {
                let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                    continue;
                };
                let cam_pcs = ShadowPushConstants {
                    vertex_buffer_addr: gpu_mesh.vertex_addr,
                    light_mvp: (view_proj_mat * obj.model_matrix()).to_cols_array_2d(),
                };
                self.ctx.device.cmd_bind_index_buffer(
                    cmd,
                    gpu_mesh.index_buffer.vk_buffer(),
                    0,
                    vk::IndexType::UINT32,
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.ssao.depth_prepass_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&cam_pcs),
                );
                self.ctx
                    .device
                    .cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
            }
            if let Some(gltf) = self.active_gltf_scene(scene) {
                for &prim_idx in &visible_gltf_indices {
                    let prim = &gltf.primitives[prim_idx];
                    let cam_pcs = ShadowPushConstants {
                        vertex_buffer_addr: prim.mesh.vertex_addr,
                        light_mvp: (view_proj_mat * prim.transform).to_cols_array_2d(),
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        prim.mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.ssao.depth_prepass_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&cam_pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, prim.mesh.index_count, 1, 0, 0, 0);
                }
            }
            if let Some(char_g) = self.active_char_gltf(scene) {
                for prim in &char_g.primitives {
                    let cam_pcs = ShadowPushConstants {
                        vertex_buffer_addr: prim.mesh.vertex_addr,
                        light_mvp: (view_proj_mat * char_world_mat * prim.transform)
                            .to_cols_array_2d(),
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        prim.mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.ssao.depth_prepass_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&cam_pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, prim.mesh.index_count, 1, 0, 0, 0);
                }
            }
            self.ctx.device.cmd_end_rendering(cmd);
        }

        // 0C: Compute Hemisphere SSAO + Depth-Aware Bilateral Blur!
        self.ssao
            .record_compute_pass(&self.ctx.device, cmd, self.depth.image, &ssao_pcs);

        // --- PASS 1: 3D Lit HDR Scene (`R16G16B16A16_SFLOAT`, optional Hardware 4x MSAA Resolve) + Skybox ---
        let use_msaa = scene.post_process.msaa_4x;
        let active_mesh_pipe = if use_msaa {
            &self.mesh_pipeline_msaa
        } else {
            &self.mesh_pipeline
        };
        let active_gltf_pipe = if use_msaa {
            &self.gltf_pipeline_msaa
        } else {
            &self.gltf_pipeline
        };
        let active_outline_pipe = if use_msaa {
            &self.outline_pipeline_msaa
        } else {
            &self.outline_pipeline
        };
        let active_skybox_pipe = if use_msaa {
            self.ibl.skybox_pipeline_msaa
        } else {
            self.ibl.skybox_pipeline
        };

        let mut pass1_barriers = vec![
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(shadow_slot.image)
                .subresource_range(depth_subresource),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(self.postprocess.hdr_image())
                .subresource_range(color_subresource),
        ];
        if use_msaa {
            pass1_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(self.postprocess.hdr_msaa_image())
                    .subresource_range(color_subresource),
            );
            pass1_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    )
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    )
                    .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .image(self.msaa_depth.image)
                    .subresource_range(depth_subresource),
            );
        }

        let color_attachment = if use_msaa {
            vk::RenderingAttachmentInfo::default()
                .image_view(self.postprocess.hdr_msaa_view())
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(self.postprocess.hdr_view())
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: scene.clear_color_linear,
                    },
                })
        } else {
            vk::RenderingAttachmentInfo::default()
                .image_view(self.postprocess.hdr_view())
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: scene.clear_color_linear,
                    },
                })
        };

        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(if use_msaa {
                self.msaa_depth.view
            } else {
                self.depth.view
            })
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(if use_msaa {
                vk::AttachmentStoreOp::DONT_CARE
            } else {
                vk::AttachmentStoreOp::STORE
            })
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });

        let rendering_3d = vk::RenderingInfo::default()
            .render_area(scissor_3d)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment))
            .depth_attachment(&depth_attachment);

        let sets_3d = [
            shadow_slot.descriptor_set,
            self.ibl.runtime_set,
            self.ssao.runtime_set,
            self.textures.descriptor_set,
            self.rt.rt_set,
        ];

        // SAFETY: `cmd` is recording; shadow, IBL, SSAO, and Bindless textures are in `SHADER_READ_ONLY_OPTIMAL`.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pass1_barriers),
            );
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_3d);

            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                active_mesh_pipe.pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                active_mesh_pipe.layout,
                0,
                &sets_3d,
                &[],
            );
            self.ctx
                .device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport_3d));
            self.ctx
                .device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor_3d));

            for obj in scene.objects.iter().filter(|o| o.visible) {
                let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                    continue;
                };

                let pcs = MeshPushConstants {
                    scene_data_addr,
                    vertex_buffer_addr: gpu_mesh.vertex_addr,
                    model: obj.model_matrix().to_cols_array_2d(),
                    base_color_metallic: [
                        obj.base_color[0],
                        obj.base_color[1],
                        obj.base_color[2],
                        obj.metallic,
                    ],
                    material_params: [
                        obj.roughness,
                        if obj.is_ground_grid { 1.0 } else { 0.0 },
                        obj.emissive,
                        obj.pattern.shader_id(),
                    ],
                    clearcoat_params: [obj.clearcoat, 0.06, -1.0, 0.0],
                };

                self.ctx.device.cmd_bind_index_buffer(
                    cmd,
                    gpu_mesh.index_buffer.vk_buffer(),
                    0,
                    vk::IndexType::UINT32,
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    active_mesh_pipe.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pcs),
                );
                self.ctx
                    .device
                    .cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
            }

            if let Some(gltf) = self.active_gltf_scene(scene) {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_gltf_pipe.pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_gltf_pipe.layout,
                    0,
                    &sets_3d,
                    &[],
                );
                for &prim_idx in &visible_gltf_indices {
                    let prim = &gltf.primitives[prim_idx];
                    let pcs = MeshPushConstants {
                        scene_data_addr,
                        vertex_buffer_addr: prim.mesh.vertex_addr,
                        model: prim.transform.to_cols_array_2d(),
                        base_color_metallic: [1.0, 1.0, 1.0, 0.0],
                        material_params: [0.6, 0.0, 0.0, 0.0],
                        clearcoat_params: [0.0, 0.06, prim.material_index as f32, 0.0],
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        prim.mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.gltf_pipeline.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, prim.mesh.index_count, 1, 0, 0, 0);
                }
            }

            if let Some(char_g) = self.active_char_gltf(scene) {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_gltf_pipe.pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_gltf_pipe.layout,
                    0,
                    &sets_3d,
                    &[],
                );
                for prim in &char_g.primitives {
                    let pcs = MeshPushConstants {
                        scene_data_addr,
                        vertex_buffer_addr: prim.mesh.vertex_addr,
                        model: (char_world_mat * prim.transform).to_cols_array_2d(),
                        base_color_metallic: [1.0, 1.0, 1.0, 0.0],
                        material_params: [0.6, 0.0, 0.0, 0.0],
                        clearcoat_params: [0.0, 0.06, prim.material_index as f32, 1.0],
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        prim.mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.gltf_pipeline.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, prim.mesh.index_count, 1, 0, 0, 0);
                }
            }

            // Inverted-Hull Delicate Lineart Pass (Character & Hero Objects ONLY — never architectural walls,
            // matching real Genshin Impact / Endfield art direction!)
            if scene.style.outline_enabled
                && scene.debug_view == crate::scene::DebugViewMode::LitPbr
            {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_outline_pipe.pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_outline_pipe.layout,
                    0,
                    &sets_3d,
                    &[],
                );
                if scene.character_gltf_path.is_none() {
                for obj in scene
                    .objects
                    .iter()
                    .filter(|o| o.visible && !o.is_ground_grid)
                {
                    let Some(gpu_mesh) = self.meshes.get(&obj.primitive) else {
                        continue;
                    };
                    let pcs = MeshPushConstants {
                        scene_data_addr,
                        vertex_buffer_addr: gpu_mesh.vertex_addr,
                        model: obj.model_matrix().to_cols_array_2d(),
                        base_color_metallic: [
                            obj.base_color[0],
                            obj.base_color[1],
                            obj.base_color[2],
                            obj.metallic,
                        ],
                        material_params: [obj.roughness, 0.0, 0.0, 0.0],
                        clearcoat_params: [0.0, 0.06, -1.0, 0.0],
                    };
                    self.ctx.device.cmd_bind_index_buffer(
                        cmd,
                        gpu_mesh.index_buffer.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.outline_pipeline.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&pcs),
                    );
                    self.ctx
                        .device
                        .cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
                }
                }
                if let Some(char_g) = self.active_char_gltf(scene) {
                    for prim in &char_g.primitives {
                        let pcs = MeshPushConstants {
                            scene_data_addr,
                            vertex_buffer_addr: prim.mesh.vertex_addr,
                            model: (char_world_mat * prim.transform).to_cols_array_2d(),
                            base_color_metallic: [1.0, 1.0, 1.0, 0.0],
                            material_params: [0.6, 0.0, 0.0, 0.0],
                            clearcoat_params: [0.0, 0.06, prim.material_index as f32, 1.0],
                        };
                        self.ctx.device.cmd_bind_index_buffer(
                            cmd,
                            prim.mesh.index_buffer.vk_buffer(),
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.ctx.device.cmd_push_constants(
                            cmd,
                            self.outline_pipeline.layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&pcs),
                        );
                        self.ctx.device.cmd_draw_indexed(
                            cmd,
                            prim.mesh.index_count,
                            1,
                            0,
                            0,
                            0,
                        );
                    }
                }
            }

            if scene.environment.show_skybox {
                let sky_mode = if scene.style.shading_style == crate::scene::ShadingStyle::GenshinToon {
                    2.0
                } else {
                    show_skybox_f
                };
                let skybox_pcs = SkyboxPushConstants {
                    inv_view_proj: inv_view_proj_mat.to_cols_array_2d(),
                    camera_pos: [eye.x, eye.y, eye.z, 1.0],
                    env_params: [
                        scene.environment.intensity,
                        env_rot_rad,
                        skybox_blur_lod,
                        sky_mode,
                    ],
                };
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    active_skybox_pipe,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.ibl.skybox_layout,
                    0,
                    std::slice::from_ref(&self.ibl.runtime_set),
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.ibl.skybox_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&skybox_pcs),
                );
                self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            }

            self.ctx.device.cmd_end_rendering(cmd);
        }
        } // end else (Real-Time Raster Mode)

        // --- PASS 1.5: Compute Gaussian Bloom + Bokeh DoF + Vignette + ACES Tonemap ---
        self.postprocess.record_bloom_and_tonemap(
            &self.ctx.device,
            cmd,
            swapchain_image,
            swapchain_view,
            self.swapchain.extent,
            self.depth.image,
            use_path_tracing,
            scene.post_process.bloom_enabled,
            scene.post_process.bloom_threshold,
            scene.post_process.bloom_intensity,
            scene.post_process.exposure,
            scene.post_process.vignette,
            scene.post_process.dof_strength,
            scene.camera.distance,
            if use_path_tracing {
                0.0
            } else {
                scene.debug_view.shader_id()
            },
            scene.style.shading_style == crate::scene::ShadingStyle::GenshinToon,
        );

        // --- PASS 2: Studio UI Overlay Dynamic Rendering ---
        if let Some(ref ui) = ui_payload {
            if !ui.clipped_primitives.is_empty() {
                let ui_barrier = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(
                        vk::AccessFlags2::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    )
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(swapchain_image)
                    .subresource_range(color_subresource);

                // SAFETY: Synchronizes 3D/skybox color writes before UI alpha-blended reads/writes.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default()
                            .image_memory_barriers(std::slice::from_ref(&ui_barrier)),
                    );
                }

                self.egui_renderer.record_rendering_pass(
                    &self.ctx.device,
                    &mut self.allocator,
                    cmd,
                    frame_idx,
                    swapchain_view,
                    self.swapchain.extent,
                    ui.pixels_per_point,
                    ui.clipped_primitives,
                )?;
            }
        }

        if let Some(ref screenshot) = pending_screenshot {
            screenshot.record_copy_and_transition_to_present(
                &self.ctx.device,
                cmd,
                swapchain_image,
            );
        } else {
            let to_present = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(swapchain_image)
                .subresource_range(color_subresource);

            // SAFETY: `cmd` is recording and `swapchain_image` is in `COLOR_ATTACHMENT_OPTIMAL`.
            unsafe {
                self.ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&to_present)),
                );
            }
        }

        // SAFETY: All Dynamic Rendering scopes have closed cleanly.
        unsafe {
            self.ctx.device.end_command_buffer(cmd)?;
        }

        let wait_sem_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available_sem)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        let cmd_submit_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal_sem_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(render_finished_sem)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);

        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(std::slice::from_ref(&wait_sem_info))
            .command_buffer_infos(std::slice::from_ref(&cmd_submit_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal_sem_info));

        // SAFETY: Semaphores, command buffer, and unsignaled `in_flight_fence` are valid.
        unsafe {
            self.ctx
                .device
                .queue_submit2(
                    self.ctx.graphics_queue,
                    std::slice::from_ref(&submit_info),
                    in_flight_fence,
                )
                .context("failed to submit command buffer via vkQueueSubmit2")?;
        }

        if let (Some(path), Some(screenshot)) = (capture_screenshot, pending_screenshot) {
            // SAFETY: `in_flight_fence` was just submitted to `graphics_queue`.
            unsafe {
                self.ctx
                    .device
                    .wait_for_fences(std::slice::from_ref(&in_flight_fence), true, u64::MAX)?;
            }
            let save_res = screenshot.save_to_png(path);
            // SAFETY: `in_flight_fence` is signaled.
            unsafe {
                screenshot.destroy(&self.ctx.device, &mut self.allocator);
            }
            save_res?;
        }

        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&render_finished_sem))
            .swapchains(std::slice::from_ref(&self.swapchain.swapchain))
            .image_indices(std::slice::from_ref(&image_index));

        // SAFETY: `render_finished_sem` was signaled by `queue_submit2`.
        let present_result = unsafe {
            self.swapchain
                .swapchain_loader
                .queue_present(self.ctx.graphics_queue, &present_info)
        };

        let needs_recreate = match present_result {
            Ok(suboptimal) => suboptimal || acquire_suboptimal || self.framebuffer_resized,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => true,
            Err(err) => return Err(err).context("failed to present swapchain image"),
        };

        if needs_recreate {
            self.framebuffer_resized = false;
            self.recreate_swapchain(window_width, window_height)?;
        }

        self.frame_sync.current_frame = (self.frame_sync.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        self.rendered_frames += 1;

        Ok(())
    }

    fn resize_render_targets(&mut self, extent: vk::Extent2D) -> Result<()> {
        // SAFETY: Wait until all queues are idle before retiring depth, SSAO, HDR, and RT targets.
        unsafe {
            self.ctx.device.device_wait_idle()?;
        }
        self.depth
            .recreate(&self.ctx.device, &mut self.allocator, extent)?;
        self.msaa_depth.recreate_with_samples(
            &self.ctx.device,
            &mut self.allocator,
            extent,
            vk::SampleCountFlags::TYPE_4,
        )?;
        self.ssao.resize(
            &self.ctx.device,
            &mut self.allocator,
            extent,
            self.depth.view,
        )?;
        self.postprocess.resize(
            &self.ctx.device,
            &mut self.allocator,
            extent,
            self.depth.view,
        )?;
        self.rt.resize(
            &self.ctx.device,
            &mut self.allocator,
            extent,
            self.postprocess.hdr_view(),
        )?;
        self.render_extent = extent;
        self.rt.reset_accumulation();
        self.last_pt_state_hash = 0;
        Ok(())
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        // SAFETY: Wait until all queues are idle before retiring swapchain, depth, and SSAO targets.
        unsafe {
            self.ctx.device.device_wait_idle()?;
        }
        let prev_format = self.swapchain.format;
        self.swapchain.recreate(&self.ctx, width, height)?;
        let scaled = vk::Extent2D {
            width: ((self.swapchain.extent.width as f32 * self.last_render_scale).round() as u32)
                .max(1),
            height: ((self.swapchain.extent.height as f32 * self.last_render_scale).round() as u32)
                .max(1),
        };
        self.resize_render_targets(scaled)?;
        self.frame_sync
            .recreate_present_semaphores(&self.ctx.device, self.swapchain.images.len())?;

        if self.swapchain.format != prev_format {
            self.postprocess
                .recreate_tonemap_pipeline(&self.ctx.device, self.swapchain.format)?;
            self.egui_renderer
                .recreate_pipeline(&self.ctx.device, self.swapchain.format)?;
        }
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // SAFETY: `device_wait_idle` ensures no GPU work is active; `ssao` destroyed BEFORE `shadow`
        // (since `ssao` borrows `shadow.pipeline_layout`), and all allocations freed before allocator drop.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.mesh_pipeline.destroy(&self.ctx.device);
            self.mesh_pipeline_msaa.destroy(&self.ctx.device);
            self.gltf_pipeline.destroy(&self.ctx.device);
            self.gltf_pipeline_msaa.destroy(&self.ctx.device);
            self.outline_pipeline.destroy(&self.ctx.device);
            self.outline_pipeline_msaa.destroy(&self.ctx.device);
            self.rt.destroy(&self.ctx, &mut self.allocator);
            self.postprocess
                .destroy(&self.ctx.device, &mut self.allocator);
            if let Some(gltf) = self.gltf_scene.take() {
                self.destroy_gltf_scene(gltf);
            }
            if let Some(char_g) = self.char_gltf.take() {
                self.destroy_gltf_scene(char_g);
            }
            self.textures.destroy(&self.ctx.device, &mut self.allocator);
            self.ssao.destroy(&self.ctx.device, &mut self.allocator);
            self.ibl.destroy(&self.ctx.device, &mut self.allocator);
            self.shadow.destroy(&self.ctx.device, &mut self.allocator);
            self.egui_renderer
                .destroy(&self.ctx.device, &mut self.allocator);
            for (_, mut mesh) in self.meshes.drain() {
                if let Some(mut blas) = mesh.blas.take() {
                    blas.destroy(&self.ctx, &mut self.allocator);
                }
                mesh.vertex_buffer
                    .destroy(&self.ctx.device, &mut self.allocator);
                mesh.index_buffer
                    .destroy(&self.ctx.device, &mut self.allocator);
            }
            for mut buf in self.scene_buffers.drain(..) {
                buf.destroy(&self.ctx.device, &mut self.allocator);
            }
            self.depth.destroy(&self.ctx.device, &mut self.allocator);
            self.msaa_depth
                .destroy(&self.ctx.device, &mut self.allocator);
            self.frame_sync.destroy(&self.ctx.device);
            self.swapchain.destroy(&self.ctx.device);
            ManuallyDrop::drop(&mut self.allocator);
            self.ctx.destroy();
        }
    }
}

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat4, Quat, Vec3};

use crate::scene::culling::Aabb;
use crate::scene::gltf_loader::{
    LoadedGltfMaterial, LoadedGltfPrimitive, LoadedGltfScene, LoadedGltfTexture,
    compute_smooth_tangents,
};
use crate::scene::mesh::{CpuMesh, MeshVertex};
use crate::scene::skinning::{
    HumanoidBone, SkeletonData, SkeletonNode, SkinData, VertexSkinWeights,
};

/// Standard MMD -> Meter conversion (`1 MMD unit ≈ 8 cm = 0.08 m`).
const MMD_TO_METERS: f32 = 0.08;

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        if self.pos + n > self.data.len() {
            bail!("unexpected EOF in PMX file at offset {}", self.pos);
        }
        self.pos += n;
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("unexpected EOF in PMX file at offset {}", self.pos);
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_vec2(&mut self) -> Result<[f32; 2]> {
        Ok([self.read_f32()?, self.read_f32()?])
    }

    fn read_vec3(&mut self) -> Result<[f32; 3]> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    fn read_vec4(&mut self) -> Result<[f32; 4]> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }

    fn read_text(&mut self, encoding: u8) -> Result<String> {
        let byte_len = self.read_i32()?.max(0) as usize;
        let bytes = self.read_bytes(byte_len)?;
        if encoding == 0 {
            let u16s: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(String::from_utf16_lossy(&u16s))
        } else {
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
    }

    fn read_uint_idx(&mut self, size: u8) -> Result<u32> {
        Ok(match size {
            1 => self.read_u8()? as u32,
            2 => self.read_u16()? as u32,
            4 => self.read_i32()? as u32,
            _ => bail!("invalid PMX unsigned index size: {size}"),
        })
    }

    fn read_sint_idx(&mut self, size: u8) -> Result<i32> {
        Ok(match size {
            1 => self.read_u8()? as i8 as i32,
            2 => self.read_u16()? as i16 as i32,
            4 => self.read_i32()?,
            _ => bail!("invalid PMX signed index size: {size}"),
        })
    }
}

/// Maps Japanese / Chinese / English MMD `.pmx` bone names to standard `HumanoidBone` slots.
fn map_mmd_bone_name(name_jp: &str, name_en: &str) -> Option<HumanoidBone> {
    match name_jp.trim() {
        "下半身" | "腰" => return Some(HumanoidBone::Hips),
        "上半身" => return Some(HumanoidBone::Spine),
        "上半身2" => return Some(HumanoidBone::Chest),
        "首" => return Some(HumanoidBone::Neck),
        "頭" | "头" => return Some(HumanoidBone::Head),
        "左肩" => return Some(HumanoidBone::LeftShoulder),
        "左腕" => return Some(HumanoidBone::LeftUpperArm),
        "左ひじ" | "左肘" => return Some(HumanoidBone::LeftLowerArm),
        "左手首" => return Some(HumanoidBone::LeftHand),
        "右肩" => return Some(HumanoidBone::RightShoulder),
        "右腕" => return Some(HumanoidBone::RightUpperArm),
        "右ひじ" | "右肘" => return Some(HumanoidBone::RightLowerArm),
        "右手首" => return Some(HumanoidBone::RightHand),
        "左足" => return Some(HumanoidBone::LeftUpperLeg),
        "左ひざ" | "左膝" => return Some(HumanoidBone::LeftLowerLeg),
        "左足首" => return Some(HumanoidBone::LeftFoot),
        "右足" => return Some(HumanoidBone::RightUpperLeg),
        "右ひざ" | "右膝" => return Some(HumanoidBone::RightLowerLeg),
        "右足首" => return Some(HumanoidBone::RightFoot),
        _ => {}
    }
    HumanoidBone::from_node_name(name_en).or_else(|| HumanoidBone::from_node_name(name_jp))
}

/// Native Pure-Rust MMD `.pmx` (v2.0 / v2.1) loader with automatic sibling `PBR/` 4K Normal/ORM/Metallic
/// discovery and full humanoid skeletal skinning!
pub fn load_pmx_scene(path: &Path) -> Result<LoadedGltfScene> {
    log::info!("Importing native MMD PMX scene '{}'...", path.display());
    let raw = fs::read(path)
        .with_context(|| format!("failed to read PMX file '{}'", path.display()))?;
    let mut r = ByteReader::new(&raw);

    let sig = r.read_bytes(4)?;
    if sig != b"PMX " {
        bail!("'{}' is not a valid PMX binary file", path.display());
    }
    let _version = r.read_f32()?;
    let gcount = r.read_u8()? as usize;
    if gcount < 8 {
        bail!("PMX globals count < 8");
    }
    let globals = r.read_bytes(gcount)?;
    let text_enc = globals[0];
    let add_vec4_count = globals[1] as usize;
    let vtx_idx_size = globals[2];
    let tex_idx_size = globals[3];
    let _mat_idx_size = globals[4];
    let bone_idx_size = globals[5];

    let model_name_jp = r.read_text(text_enc)?;
    let _model_name_en = r.read_text(text_enc)?;
    let _comment_jp = r.read_text(text_enc)?;
    let _comment_en = r.read_text(text_enc)?;

    // 1. Vertices (convert MMD Left-Handed `-Z` front -> Vulkan Right-Handed `+Z` front in meters!)
    let vtx_count = r.read_i32()?.max(0) as usize;
    let mut all_positions = Vec::with_capacity(vtx_count);
    let mut all_normals = Vec::with_capacity(vtx_count);
    let mut all_uvs = Vec::with_capacity(vtx_count);
    let mut all_weights = Vec::with_capacity(vtx_count);

    for _ in 0..vtx_count {
        let p = r.read_vec3()?;
        let n = r.read_vec3()?;
        let uv = r.read_vec2()?;
        r.skip(add_vec4_count * 16)?;

        let wtype = r.read_u8()?;
        let (joints, weights) = match wtype {
            0 => {
                // BDEF1
                let b0 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                ([b0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
            }
            1 => {
                // BDEF2
                let b0 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let b1 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let w0 = r.read_f32()?;
                ([b0, b1, 0, 0], [w0, 1.0 - w0, 0.0, 0.0])
            }
            2 | 4 => {
                // BDEF4 / QDEF
                let b0 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let b1 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let b2 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let b3 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let w0 = r.read_f32()?;
                let w1 = r.read_f32()?;
                let w2 = r.read_f32()?;
                let w3 = r.read_f32()?;
                ([b0, b1, b2, b3], [w0, w1, w2, w3])
            }
            3 => {
                // SDEF (fallback cleanly to BDEF2)
                let b0 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let b1 = r.read_sint_idx(bone_idx_size)?.max(0) as u16;
                let w0 = r.read_f32()?;
                r.skip(36)?; // C, R0, R1
                ([b0, b1, 0, 0], [w0, 1.0 - w0, 0.0, 0.0])
            }
            other => bail!("unsupported PMX vertex weight type: {other}"),
        };
        let _edge_scale = r.read_f32()?;

        // Reflect Z (`z -> -z`) to map MMD LH `-Z` forward -> Vulkan RH `+Z` forward!
        all_positions.push([
            p[0] * MMD_TO_METERS,
            p[1] * MMD_TO_METERS,
            -p[2] * MMD_TO_METERS,
        ]);
        let norm_v = Vec3::new(n[0], n[1], -n[2]).normalize_or(Vec3::Y);
        all_normals.push(norm_v.to_array());
        all_uvs.push(uv);
        all_weights.push(VertexSkinWeights { joints, weights });
    }

    // 2. Surface Indices (MMD CW + Z-reflection -> Vulkan CCW!)
    let idx_count = r.read_i32()?.max(0) as usize;
    let mut all_indices = Vec::with_capacity(idx_count);
    for _ in 0..idx_count {
        all_indices.push(r.read_uint_idx(vtx_idx_size)?);
    }

    // 3. Textures + automatic sibling `PBR/` 4K Normal/ORM/Metallic discovery!
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let pbr_dir = base_dir.join("PBR");

    let tex_count = r.read_i32()?.max(0) as usize;
    let mut pmx_tex_paths = Vec::with_capacity(tex_count);
    for _ in 0..tex_count {
        pmx_tex_paths.push(r.read_text(text_enc)?);
    }

    let mut textures: Vec<LoadedGltfTexture> = Vec::new();
    let mut path_to_tex_idx: HashMap<(String, bool), usize> = HashMap::new();

    let mut load_tex = |tex_path: &Path, srgb: bool| -> Option<usize> {
        let key = (tex_path.to_string_lossy().into_owned(), srgb);
        if let Some(&existing) = path_to_tex_idx.get(&key) {
            return Some(existing);
        }
        if !tex_path.exists() {
            return None;
        }
        let Ok(img) = image::open(tex_path) else {
            log::warn!("Failed to decode PMX texture '{}'", tex_path.display());
            return None;
        };
        // Cap huge 4K textures to 2048px for snappy load & optimal VRAM usage
        let img = if img.width() > 2048 || img.height() > 2048 {
            img.resize(2048, 2048, image::imageops::FilterType::Triangle)
        } else {
            img
        };
        let rgba = img.to_rgba8();
        let (width, height) = rgba.dimensions();
        let slot = textures.len();
        textures.push(LoadedGltfTexture {
            name: format!("pmx_tex_{slot}"),
            width,
            height,
            rgba: rgba.into_raw(),
            srgb,
        });
        path_to_tex_idx.insert(key, slot);
        Some(slot)
    };

    // 4. Materials & Per-Material Compacted Primitives
    let mat_count = r.read_i32()?.max(0) as usize;
    let mut materials = Vec::with_capacity(mat_count);
    let mut primitives = Vec::with_capacity(mat_count);
    let mut cursor = 0usize;
    let mut total_triangles = 0u32;

    for mat_idx in 0..mat_count {
        let mat_name_jp = r.read_text(text_enc)?;
        let mat_name_en = r.read_text(text_enc)?;
        let diffuse = r.read_vec4()?;
        let _specular = r.read_vec3()?;
        let _spec_power = r.read_f32()?;
        let _ambient = r.read_vec3()?;
        let _draw_flags = r.read_u8()?;
        let _edge_color = r.read_vec4()?;
        let _edge_size = r.read_f32()?;
        let tex_idx = r.read_sint_idx(tex_idx_size)?;
        let _sphere_idx = r.read_sint_idx(tex_idx_size)?;
        let _sphere_mode = r.read_u8()?;
        let toon_flag = r.read_u8()?;
        if toon_flag == 1 {
            let _ = r.read_u8()?;
        } else {
            let _ = r.read_sint_idx(tex_idx_size)?;
        }
        let _memo = r.read_text(text_enc)?;
        let face_vtx_count = r.read_i32()?.max(0) as usize;

        let mut albedo_tex = None;
        let mut normal_tex = None;
        let mut mr_tex = None;
        let mut occ_tex = None;

        let mut tex_rel_name = String::new();
        if tex_idx >= 0 && (tex_idx as usize) < pmx_tex_paths.len() {
            let rel = pmx_tex_paths[tex_idx as usize].replace('\\', "/");
            tex_rel_name = rel.clone();
            let full_albedo = base_dir.join(&rel);
            albedo_tex = load_tex(&full_albedo, true);

            // Auto-discover companion 4K PBR maps in `PBR/<stem>_{normal,orm}.png`!
            if pbr_dir.exists() {
                if let Some(stem) = Path::new(&rel).file_stem().and_then(|s| s.to_str()) {
                    let norm_cand = pbr_dir.join(format!("{stem}_normal.png"));
                    normal_tex = load_tex(&norm_cand, false);

                    let orm_cand = pbr_dir.join(format!("{stem}_orm.png"));
                    if let Some(orm_slot) = load_tex(&orm_cand, false) {
                        mr_tex = Some(orm_slot);
                        occ_tex = Some(orm_slot);
                    }
                }
            }
        }

        let has_orm = mr_tex.is_some();
        let material_class = crate::scene::gltf_loader::classify_anime_material(
            &format!("{mat_name_jp} {mat_name_en}"),
            &tex_rel_name,
            0.0,
        );
        materials.push(LoadedGltfMaterial {
            base_color_factor: [diffuse[0], diffuse[1], diffuse[2], diffuse[3]],
            metallic_factor: if has_orm { 1.0 } else { 0.05 },
            roughness_factor: if has_orm { 1.0 } else { 0.58 },
            alpha_cutoff: if diffuse[3] < 0.99 || albedo_tex.is_some() {
                0.35
            } else {
                0.0
            },
            material_class,
            albedo_tex,
            normal_tex,
            metallic_roughness_tex: mr_tex,
            occlusion_tex: occ_tex,
        });

        let end = (cursor + face_vtx_count).min(all_indices.len());
        let slice = &all_indices[cursor..end];
        cursor = end;

        if slice.len() < 3 || diffuse[3] < 0.02 {
            continue;
        }

        // Compact only vertices used by this material into a dedicated primitive mesh
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut local_pos = Vec::new();
        let mut local_norm = Vec::new();
        let mut local_uv = Vec::new();
        let mut local_weights = Vec::new();
        let mut local_indices = Vec::with_capacity(slice.len());

        for &orig_idx in slice {
            let new_idx = *remap.entry(orig_idx).or_insert_with(|| {
                let next = local_pos.len() as u32;
                let oi = (orig_idx as usize).min(all_positions.len().saturating_sub(1));
                local_pos.push(all_positions[oi]);
                local_norm.push(all_normals[oi]);
                local_uv.push(all_uvs[oi]);
                local_weights.push(all_weights[oi]);
                next
            });
            local_indices.push(new_idx);
        }

        let tangents = compute_smooth_tangents(&local_pos, &local_norm, &local_uv, &local_indices);
        let mut vertices: Vec<MeshVertex> = (0..local_pos.len())
            .map(|i| MeshVertex::new(local_pos[i], local_norm[i], local_uv[i], tangents[i]))
            .collect();
        crate::scene::mesh::bake_smooth_normals(&mut vertices);

        let world_aabb = Aabb::from_points(local_pos.iter().map(|&p| Vec3::from_array(p)));
        total_triangles += (local_indices.len() / 3) as u32;

        primitives.push(LoadedGltfPrimitive {
            mesh: CpuMesh {
                vertices,
                indices: local_indices,
            },
            transform: Mat4::IDENTITY,
            world_aabb,
            material_index: mat_idx,
            skin_index: Some(0),
            skin_weights: Some(local_weights),
        });
    }

    // 5. Bones -> SkeletonData (`HumanoidBone` mapped for all 5 Studio Poses!)
    let bone_count = r.read_i32()?.max(0) as usize;
    let mut abs_positions = Vec::with_capacity(bone_count);
    let mut parents = Vec::with_capacity(bone_count);
    let mut bone_names = Vec::with_capacity(bone_count);

    for _ in 0..bone_count {
        let name_jp = r.read_text(text_enc)?;
        let name_en = r.read_text(text_enc)?;
        let p = r.read_vec3()?;
        let parent_idx = r.read_sint_idx(bone_idx_size)?;
        let _layer = r.read_i32()?;
        let flags = r.read_u16()?;

        if (flags & 0x0001) != 0 {
            let _ = r.read_sint_idx(bone_idx_size)?;
        } else {
            r.skip(12)?;
        }
        if (flags & 0x0100) != 0 || (flags & 0x0200) != 0 {
            let _ = r.read_sint_idx(bone_idx_size)?;
            let _ = r.read_f32()?;
        }
        if (flags & 0x0400) != 0 {
            r.skip(12)?;
        }
        if (flags & 0x0800) != 0 {
            r.skip(24)?;
        }
        if (flags & 0x2000) != 0 {
            r.skip(4)?;
        }
        if (flags & 0x0020) != 0 {
            let _ = r.read_sint_idx(bone_idx_size)?;
            let _ = r.read_i32()?;
            let _ = r.read_f32()?;
            let link_count = r.read_i32()?.max(0) as usize;
            for _ in 0..link_count {
                let _ = r.read_sint_idx(bone_idx_size)?;
                let has_limit = r.read_u8()?;
                if has_limit != 0 {
                    r.skip(24)?;
                }
            }
        }

        abs_positions.push(Vec3::new(
            p[0] * MMD_TO_METERS,
            p[1] * MMD_TO_METERS,
            -p[2] * MMD_TO_METERS,
        ));
        parents.push(if parent_idx >= 0 && (parent_idx as usize) < bone_count {
            Some(parent_idx as usize)
        } else {
            None
        });
        bone_names.push((name_jp, name_en));
    }

    let mut nodes = Vec::with_capacity(bone_count);
    let mut ibms = Vec::with_capacity(bone_count);
    let mut claimed = HashSet::new();
    let mut left_arm_x_sign = 1.0_f32;
    let mut rest_arm_droop_deg = 0.0_f32;

    for i in 0..bone_count {
        let parent = parents[i];
        let parent_pos = parent.map_or(Vec3::ZERO, |p| abs_positions[p]);
        let rel_t = abs_positions[i] - parent_pos;
        let bone = map_mmd_bone_name(&bone_names[i].0, &bone_names[i].1)
            .filter(|b| claimed.insert(*b));

        if bone == Some(HumanoidBone::LeftLowerArm) && rel_t.x.abs() > 1e-4 {
            left_arm_x_sign = rel_t.x.signum();
            rest_arm_droop_deg = (-rel_t.y)
                .atan2(rel_t.x.abs())
                .to_degrees()
                .clamp(0.0, 60.0);
        }

        nodes.push(SkeletonNode {
            parent,
            rest_translation: rel_t,
            rest_rotation: Quat::IDENTITY,
            rest_scale: Vec3::ONE,
            humanoid_bone: bone,
        });
        ibms.push(Mat4::from_translation(-abs_positions[i]));
    }

    let skeleton = if bone_count > 0 {
        let mapped = nodes.iter().filter(|n| n.humanoid_bone.is_some()).count();
        log::info!(
            "Extracted PMX '{}' skeleton: {} bones, {} humanoid bones mapped (left_arm_x_sign = {}, rest_arm_droop = {:.1}°)",
            model_name_jp.trim(),
            bone_count,
            mapped,
            left_arm_x_sign,
            rest_arm_droop_deg
        );
        Some(SkeletonData {
            nodes,
            skins: vec![SkinData {
                joints: (0..bone_count).collect(),
                inverse_bind_matrices: ibms,
            }],
            left_arm_x_sign,
            rest_arm_droop_deg,
        })
    } else {
        None
    };

    if primitives.is_empty() {
        return Err(anyhow!("PMX '{}' contained no drawable triangles", path.display()));
    }

    log::info!(
        "Loaded native PMX '{}': {} draw parts, {} materials, {} textures (incl. PBR maps), {} triangles",
        model_name_jp.trim(),
        primitives.len(),
        materials.len(),
        textures.len(),
        total_triangles
    );

    Ok(LoadedGltfScene {
        primitives,
        materials,
        textures,
        skeleton,
        is_vrm0: false, // Already converted to Vulkan RH +Z forward!
        total_triangles,
    })
}

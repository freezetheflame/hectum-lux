use std::env;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use glam::{Mat4, Quat, Vec2, Vec3};

use crate::scene::culling::Aabb;
use crate::scene::mesh::{CpuMesh, MeshVertex};
use crate::scene::skinning::{
    HumanoidBone, SkeletonData, SkeletonNode, SkinData, VertexSkinWeights,
};

/// Decoded RGBA8 image ready for Bindless GPU upload.
pub struct LoadedGltfTexture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub srgb: bool,
}

/// PBR material referencing indices into `LoadedGltfScene::textures`.
pub struct LoadedGltfMaterial {
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub alpha_cutoff: f32,
    /// Stylized anime material class (`0` = Matte Cloth, `1` = Face/Skin, `2` = Hair, `3` = Metal/Leather).
    pub material_class: f32,
    pub albedo_tex: Option<usize>,
    pub normal_tex: Option<usize>,
    pub metallic_roughness_tex: Option<usize>,
    pub occlusion_tex: Option<usize>,
}

/// Classifies an anime character material into Genshin-style Material IDs from material + texture names:
/// `0.0` = Matte Cloth, `1.0` = Face/Skin, `2.0` = Hair, `3.0` = Metal/Leather.
pub fn classify_anime_material(mat_name: &str, tex_name: &str, metallic: f32) -> f32 {
    let combined = format!(
        "{} {}",
        mat_name.to_ascii_lowercase(),
        tex_name.to_ascii_lowercase()
    );
    let has = |keys: &[&str]| keys.iter().any(|k| combined.contains(k));

    if has(&[
        "face", "skin", "eye", "mouth", "brow", "lash", "cheek", "meshiro", "gansei", "hyoujou",
        "mimi", "momo", "脸", "表情", "顔", "目", "眼", "口", "肌", "肤", "耳",
    ]) {
        return 1.0;
    }
    if has(&["hair", "bang", "ponytail", "头发", "髪", "发", "刘海"]) {
        return 2.0;
    }
    if metallic > 0.35
        || has(&[
            "metal", "gold", "silver", "armor", "weapon", "leather", "boot", "shoe", "belt",
            "vision", "gem", "金属", "靴", "鞋", "皮", "饰",
        ])
    {
        return 3.0;
    }
    0.0
}

/// Single drawable primitive inside a glTF 2.0 architectural scene or skinned character.
pub struct LoadedGltfPrimitive {
    pub mesh: CpuMesh,
    pub transform: Mat4,
    pub world_aabb: Aabb,
    pub material_index: usize,
    pub skin_index: Option<usize>,
    pub skin_weights: Option<Vec<VertexSkinWeights>>,
}

/// Complete CPU-side glTF 2.0 / VRM scene ready for GPU streaming and optional skeletal posing.
pub struct LoadedGltfScene {
    pub primitives: Vec<LoadedGltfPrimitive>,
    pub materials: Vec<LoadedGltfMaterial>,
    pub textures: Vec<LoadedGltfTexture>,
    pub skeleton: Option<SkeletonData>,
    /// `true` for VRM 0.x models (which face `-Z` by spec and need a 180° Y-turn to face `+Z`).
    pub is_vrm0: bool,
    pub total_triangles: u32,
}

pub fn resolve_scene_asset_path(relative: &str) -> Result<PathBuf> {
    let direct = Path::new(relative);
    if direct.exists() {
        return Ok(direct.to_path_buf());
    }

    let ws = Path::new("assets").join("scenes").join(relative);
    if ws.exists() {
        return Ok(ws);
    }

    if let Ok(exe_path) = env::current_exe() {
        if let Some(root) = exe_path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
        {
            let exe_cand = root.join("assets").join("scenes").join(relative);
            if exe_cand.exists() {
                return Ok(exe_cand);
            }
        }
    }

    bail!("could not locate glTF scene '{relative}' under 'assets/scenes/'")
}

/// Imports a glTF 2.0 (`.gltf` / `.glb`) scene with full node transforms, PBR material texture
/// slots, alpha-cutout masks, and automatic tangent generation for normal mapping.
pub fn load_gltf_scene(relative_path: &str) -> Result<LoadedGltfScene> {
    let path = resolve_scene_asset_path(relative_path)?;
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pmx"))
    {
        return crate::scene::pmx_loader::load_pmx_scene(&path);
    }
    log::info!("Importing glTF 2.0 scene '{}'...", path.display());

    let (document, buffers, images) = gltf::import(&path)
        .with_context(|| format!("failed to import glTF scene '{}'", path.display()))?;

    // Track which image indices are used as sRGB (albedo/emissive) vs Linear (normal/MR/AO).
    let mut is_srgb_image = vec![false; images.len()];
    let mut materials = Vec::new();

    for mat in document.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let albedo_tex = pbr.base_color_texture().map(|t| t.texture().source().index());
        let mr_tex = pbr
            .metallic_roughness_texture()
            .map(|t| t.texture().source().index());
        let normal_tex = mat.normal_texture().map(|t| t.texture().source().index());
        let occlusion_tex = mat
            .occlusion_texture()
            .map(|t| t.texture().source().index());

        if let Some(idx) = albedo_tex {
            if idx < is_srgb_image.len() {
                is_srgb_image[idx] = true;
            }
        }

        let alpha_cutoff = match mat.alpha_mode() {
            gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
            _ => 0.0,
        };

        let albedo_tex_name = albedo_tex
            .and_then(|idx| document.images().nth(idx))
            .and_then(|im| im.name())
            .unwrap_or("");
        let material_class = classify_anime_material(
            mat.name().unwrap_or(""),
            albedo_tex_name,
            pbr.metallic_factor(),
        );

        materials.push(LoadedGltfMaterial {
            base_color_factor: pbr.base_color_factor(),
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            alpha_cutoff,
            material_class,
            albedo_tex,
            normal_tex,
            metallic_roughness_tex: mr_tex,
            occlusion_tex,
        });
    }

    // Fallback default material if a primitive has `material() == None`.
    let default_mat_idx = materials.len();
    materials.push(LoadedGltfMaterial {
        base_color_factor: [0.8, 0.8, 0.8, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 0.6,
        alpha_cutoff: 0.0,
        material_class: 0.0,
        albedo_tex: None,
        normal_tex: None,
        metallic_roughness_tex: None,
        occlusion_tex: None,
    });

    // Convert all glTF images into uniform `RGBA8` buffers.
    let mut textures = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let rgba = convert_gltf_image_to_rgba8(img);
        textures.push(LoadedGltfTexture {
            name: format!("gltf_tex_{idx}"),
            width: img.width,
            height: img.height,
            rgba,
            srgb: is_srgb_image[idx],
        });
    }

    let (vrm_bone_map, is_vrm0) = parse_vrm_metadata(&path);
    let skeleton = extract_skeleton(&document, &buffers, &vrm_bone_map, is_vrm0);

    let mut primitives = Vec::new();
    let mut total_triangles = 0u32;

    for scene in document.scenes() {
        for node in scene.nodes() {
            collect_node_primitives(
                &node,
                Mat4::IDENTITY,
                &buffers,
                default_mat_idx,
                &mut primitives,
                &mut total_triangles,
            );
        }
    }

    log::info!(
        "Loaded glTF '{}': {} draw parts, {} materials, {} textures, {} triangles (skinned = {}, vrm0 = {})",
        relative_path,
        primitives.len(),
        materials.len(),
        textures.len(),
        total_triangles,
        skeleton.is_some(),
        is_vrm0
    );

    Ok(LoadedGltfScene {
        primitives,
        materials,
        textures,
        skeleton,
        is_vrm0,
        total_triangles,
    })
}

fn map_vrm_bone_key(key: &str) -> Option<HumanoidBone> {
    match key {
        "hips" => Some(HumanoidBone::Hips),
        "spine" => Some(HumanoidBone::Spine),
        "chest" => Some(HumanoidBone::Chest),
        "upperChest" => Some(HumanoidBone::UpperChest),
        "neck" => Some(HumanoidBone::Neck),
        "head" => Some(HumanoidBone::Head),
        "leftShoulder" => Some(HumanoidBone::LeftShoulder),
        "leftUpperArm" => Some(HumanoidBone::LeftUpperArm),
        "leftLowerArm" => Some(HumanoidBone::LeftLowerArm),
        "leftHand" => Some(HumanoidBone::LeftHand),
        "rightShoulder" => Some(HumanoidBone::RightShoulder),
        "rightUpperArm" => Some(HumanoidBone::RightUpperArm),
        "rightLowerArm" => Some(HumanoidBone::RightLowerArm),
        "rightHand" => Some(HumanoidBone::RightHand),
        "leftUpperLeg" => Some(HumanoidBone::LeftUpperLeg),
        "leftLowerLeg" => Some(HumanoidBone::LeftLowerLeg),
        "leftFoot" => Some(HumanoidBone::LeftFoot),
        "rightUpperLeg" => Some(HumanoidBone::RightUpperLeg),
        "rightLowerLeg" => Some(HumanoidBone::RightLowerLeg),
        "rightFoot" => Some(HumanoidBone::RightFoot),
        _ => None,
    }
}

/// Parses the embedded JSON chunk of a `.vrm` / `.glb` file to extract official VRM 0.x (`extensions.VRM`)
/// or VRM 1.0 (`extensions.VRMC_vrm`) humanoid bone indices and detect VRM 0.x `-Z` facing!
fn parse_vrm_metadata(path: &Path) -> (std::collections::HashMap<usize, HumanoidBone>, bool) {
    let mut map = std::collections::HashMap::new();
    let Ok(bytes) = std::fs::read(path) else {
        return (map, false);
    };
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return (map, false);
    }
    let chunk_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    if bytes.len() < 20 + chunk_len {
        return (map, false);
    }
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes[20..20 + chunk_len]) else {
        return (map, false);
    };
    let Some(exts) = root.get("extensions") else {
        return (map, false);
    };

    // VRM 1.0 (`VRMC_vrm`)
    if let Some(human_bones) = exts
        .get("VRMC_vrm")
        .and_then(|v| v.get("humanoid"))
        .and_then(|h| h.get("humanBones"))
        .and_then(|b| b.as_object())
    {
        for (k, v) in human_bones {
            if let (Some(bone), Some(node_idx)) =
                (map_vrm_bone_key(k), v.get("node").and_then(|n| n.as_u64()))
            {
                map.insert(node_idx as usize, bone);
            }
        }
        return (map, false);
    }

    // VRM 0.x (`VRM`) — faces `-Z` by specification!
    if let Some(human_bones) = exts
        .get("VRM")
        .and_then(|v| v.get("humanoid"))
        .and_then(|h| h.get("humanBones"))
        .and_then(|b| b.as_array())
    {
        for entry in human_bones {
            if let (Some(k), Some(node_idx)) = (
                entry.get("bone").and_then(|b| b.as_str()),
                entry.get("node").and_then(|n| n.as_u64()),
            ) {
                if let Some(bone) = map_vrm_bone_key(k) {
                    map.insert(node_idx as usize, bone);
                }
            }
        }
        return (map, true);
    }

    (map, false)
}

fn extract_skeleton(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    vrm_bone_map: &std::collections::HashMap<usize, HumanoidBone>,
    is_vrm0: bool,
) -> Option<SkeletonData> {
    if document.skins().len() == 0 {
        return None;
    }

    let node_count = document.nodes().len();
    let mut parents = vec![None; node_count];
    for node in document.nodes() {
        let p_idx = node.index();
        for child in node.children() {
            if child.index() < node_count {
                parents[child.index()] = Some(p_idx);
            }
        }
    }

    let mut nodes = Vec::with_capacity(node_count);
    let mut left_arm_x_sign = if is_vrm0 { -1.0_f32 } else { 1.0_f32 };
    let mut rest_arm_droop_deg = 0.0_f32;
    let mut claimed_bones = std::collections::HashSet::new();

    for node in document.nodes() {
        let (t, r, s) = node.transform().decomposed();
        let name_str = node.name().unwrap_or("");
        let is_vrm_aim = name_str.to_ascii_lowercase().contains("j_aim_");

        let bone = if let Some(&vrm_bone) = vrm_bone_map.get(&node.index()) {
            claimed_bones.insert(vrm_bone);
            Some(vrm_bone)
        } else if is_vrm_aim {
            node.name().and_then(HumanoidBone::from_node_name)
        } else if vrm_bone_map.is_empty() {
            node.name()
                .and_then(HumanoidBone::from_node_name)
                .filter(|b| claimed_bones.insert(*b))
        } else {
            None
        };

        if bone == Some(HumanoidBone::LeftLowerArm) && t[0].abs() > 1e-4 {
            left_arm_x_sign = t[0].signum();
            rest_arm_droop_deg = (-t[1]).atan2(t[0].abs()).to_degrees().clamp(0.0, 60.0);
        }
        nodes.push(SkeletonNode {
            parent: parents[node.index()],
            rest_translation: Vec3::from_array(t),
            rest_rotation: Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
            rest_scale: Vec3::from_array(s),
            humanoid_bone: bone,
        });
    }

    let mut skins = Vec::new();
    for skin in document.skins() {
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let reader = skin.reader(|buf| Some(&buffers[buf.index()]));
        let ibms: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
            Some(iter) => iter.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
            None => vec![Mat4::IDENTITY; joints.len()],
        };
        skins.push(SkinData {
            joints,
            inverse_bind_matrices: ibms,
        });
    }

    let mapped_bones = nodes.iter().filter(|n| n.humanoid_bone.is_some()).count();
    log::info!(
        "Extracted glTF/VRM skeleton: {} nodes, {} skins, {} humanoid bones mapped (left_arm_x_sign = {})",
        nodes.len(),
        skins.len(),
        mapped_bones,
        left_arm_x_sign
    );

    Some(SkeletonData {
        nodes,
        skins,
        left_arm_x_sign,
        rest_arm_droop_deg,
    })
}

fn collect_node_primitives(
    node: &gltf::Node<'_>,
    parent_transform: Mat4,
    buffers: &[gltf::buffer::Data],
    default_mat_idx: usize,
    out_primitives: &mut Vec<LoadedGltfPrimitive>,
    total_triangles: &mut u32,
) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_transform * local;

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let Some(positions_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = positions_iter.collect();
            if positions.is_empty() {
                continue;
            }

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);

            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

            let indices: Vec<u32> = match reader.read_indices() {
                Some(idx_iter) => idx_iter.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            if indices.len() < 3 {
                continue;
            }

            let tangents: Vec<[f32; 4]> = match reader.read_tangents() {
                Some(t_iter) => t_iter.collect(),
                None => compute_smooth_tangents(&positions, &normals, &uvs, &indices),
            };

            let mut vertices: Vec<MeshVertex> = (0..positions.len())
                .map(|i| MeshVertex::new(positions[i], normals[i], uvs[i], tangents[i]))
                .collect();
            crate::scene::mesh::bake_smooth_normals(&mut vertices);

            let skin_index = node.skin().map(|s| s.index());
            let skin_weights = if skin_index.is_some() {
                match (reader.read_joints(0), reader.read_weights(0)) {
                    (Some(j_iter), Some(w_iter)) => {
                        let joints: Vec<[u16; 4]> = j_iter.into_u16().collect();
                        let weights: Vec<[f32; 4]> = w_iter.into_f32().collect();
                        if joints.len() == positions.len() && weights.len() == positions.len() {
                            Some(
                                joints
                                    .into_iter()
                                    .zip(weights)
                                    .map(|(j, w)| VertexSkinWeights {
                                        joints: j,
                                        weights: w,
                                    })
                                    .collect(),
                            )
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };

            let eff_transform = if skin_weights.is_some() {
                Mat4::IDENTITY
            } else {
                world
            };

            let world_aabb = Aabb::from_points(
                positions
                    .iter()
                    .map(|&p| eff_transform.transform_point3(Vec3::from_array(p))),
            );

            *total_triangles += (indices.len() / 3) as u32;

            out_primitives.push(LoadedGltfPrimitive {
                mesh: CpuMesh { vertices, indices },
                transform: eff_transform,
                world_aabb,
                material_index: prim.material().index().unwrap_or(default_mat_idx),
                skin_index: if skin_weights.is_some() {
                    skin_index
                } else {
                    None
                },
                skin_weights,
            });
        }
    }

    for child in node.children() {
        collect_node_primitives(
            &child,
            world,
            buffers,
            default_mat_idx,
            out_primitives,
            total_triangles,
        );
    }
}

/// Computes orthonormal tangent vectors (`xyz` + handedness `w`) when a glTF/PMX mesh omits `TANGENT`.
pub fn compute_smooth_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let mut tan1 = vec![Vec3::ZERO; positions.len()];
    let mut tan2 = vec![Vec3::ZERO; positions.len()];

    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }

        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);

        let uv0 = Vec2::from_array(uvs[i0]);
        let uv1 = Vec2::from_array(uvs[i1]);
        let uv2 = Vec2::from_array(uvs[i2]);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let duv1 = uv1 - uv0;
        let duv2 = uv2 - uv0;

        let det = duv1.x * duv2.y - duv2.x * duv1.y;
        if det.abs() < 1e-8 {
            continue;
        }
        let inv_det = 1.0 / det;

        let sdir = (e1 * duv2.y - e2 * duv1.y) * inv_det;
        let tdir = (e2 * duv1.x - e1 * duv2.x) * inv_det;

        tan1[i0] += sdir;
        tan1[i1] += sdir;
        tan1[i2] += sdir;

        tan2[i0] += tdir;
        tan2[i1] += tdir;
        tan2[i2] += tdir;
    }

    (0..positions.len())
        .map(|i| {
            let n = Vec3::from_array(normals[i]).normalize_or(Vec3::Y);
            let t = tan1[i];
            let ortho_t = (t - n * n.dot(t)).normalize_or_zero();
            if ortho_t.length_squared() < 1e-6 {
                let fallback_axis = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
                let ft = fallback_axis.cross(n).normalize_or(Vec3::X);
                [ft.x, ft.y, ft.z, 1.0]
            } else {
                let handedness = if n.cross(ortho_t).dot(tan2[i]) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                [ortho_t.x, ortho_t.y, ortho_t.z, handedness]
            }
        })
        .collect()
}

fn convert_gltf_image_to_rgba8(img: &gltf::image::Data) -> Vec<u8> {
    let pixel_count = (img.width as usize) * (img.height as usize);
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match img.format {
        gltf::image::Format::R8G8B8A8 => rgba.extend_from_slice(&img.pixels),
        gltf::image::Format::R8G8B8 => {
            for &[r, g, b] in img.pixels.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        gltf::image::Format::R8G8 => {
            for &[r, g] in img.pixels.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[r, g, 0, 255]);
            }
        }
        gltf::image::Format::R8 => {
            for &r in &img.pixels {
                rgba.extend_from_slice(&[r, r, r, 255]);
            }
        }
        gltf::image::Format::R16G16B16A16 => {
            for ch in img.pixels.as_chunks::<8>().0 {
                rgba.push(ch[1]);
                rgba.push(ch[3]);
                rgba.push(ch[5]);
                rgba.push(ch[7]);
            }
        }
        gltf::image::Format::R16G16B16 => {
            for ch in img.pixels.as_chunks::<6>().0 {
                rgba.push(ch[1]);
                rgba.push(ch[3]);
                rgba.push(ch[5]);
                rgba.push(255);
            }
        }
        _ => {
            rgba.resize(pixel_count * 4, 255);
        }
    }
    rgba
}

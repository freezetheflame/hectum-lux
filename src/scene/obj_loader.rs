use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use glam::{Vec2, Vec3};

use crate::scene::mesh::{CpuMesh, MeshVertex};

/// Resolves an asset path under `assets/models/`, supporting both workspace root (`cargo run`)
/// and executable-relative (`target/debug/my_renderer.exe` in RenderDoc/Explorer) working dirs.
pub fn resolve_model_path(relative_or_file: &str) -> Result<PathBuf> {
    let direct = Path::new(relative_or_file);
    if direct.exists() {
        return Ok(direct.to_path_buf());
    }

    let workspace_candidate = Path::new("assets").join("models").join(relative_or_file);
    if workspace_candidate.exists() {
        return Ok(workspace_candidate);
    }

    if let Ok(exe_path) = env::current_exe() {
        // `target/debug/my_renderer.exe` -> parent = `target/debug` -> parent = `target` -> parent = workspace root
        if let Some(root_dir) = exe_path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
        {
            let exe_candidate = root_dir.join("assets").join("models").join(relative_or_file);
            if exe_candidate.exists() {
                return Ok(exe_candidate);
            }
        }
    }

    bail!("could not find 3D model file '{relative_or_file}' under 'assets/models/'")
}

/// Loads a Wavefront `.obj` mesh, normalizes its bounding box to `target_max_extent` resting flush
/// on `y = 0.0`, and computes area-weighted smooth vertex normals when `vn` is absent.
pub fn load_obj_normalized(file_name: &str, target_max_extent: f32) -> Result<CpuMesh> {
    let path = resolve_model_path(file_name)?;
    let text = fs::read_to_string(&path)
        .with_context(|| format!("failed to read OBJ file '{}'", path.display()))?;

    let mut positions: Vec<Vec3> = Vec::new();
    let mut texcoords: Vec<Vec2> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();

    // `(pos_idx, uv_idx_or_max, norm_idx_or_max)`
    let mut face_corners: Vec<[usize; 3]> = Vec::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };

        match keyword {
            "v" => {
                if let (Some(x), Some(y), Some(z)) = (parts.next(), parts.next(), parts.next()) {
                    let px: f32 = x.parse().unwrap_or(0.0);
                    let py: f32 = y.parse().unwrap_or(0.0);
                    let pz: f32 = z.parse().unwrap_or(0.0);
                    positions.push(Vec3::new(px, py, pz));
                }
            }
            "vt" => {
                if let (Some(u), Some(v)) = (parts.next(), parts.next()) {
                    let tu: f32 = u.parse().unwrap_or(0.0);
                    let tv: f32 = v.parse().unwrap_or(0.0);
                    texcoords.push(Vec2::new(tu, 1.0 - tv));
                }
            }
            "vn" => {
                if let (Some(nx), Some(ny), Some(nz)) = (parts.next(), parts.next(), parts.next()) {
                    let vx: f32 = nx.parse().unwrap_or(0.0);
                    let vy: f32 = ny.parse().unwrap_or(1.0);
                    let vz: f32 = nz.parse().unwrap_or(0.0);
                    normals.push(Vec3::new(vx, vy, vz).normalize_or(Vec3::Y));
                }
            }
            "f" => {
                let mut poly: Vec<[usize; 3]> = Vec::with_capacity(4);
                for tok in parts {
                    if let Some(corner) =
                        parse_face_token(tok, positions.len(), texcoords.len(), normals.len())
                    {
                        poly.push(corner);
                    }
                }
                // Fan-triangulate N-gons (triangles, quads, etc.) preserving CCW winding.
                if poly.len() >= 3 {
                    for i in 1..(poly.len() - 1) {
                        face_corners.push(poly[0]);
                        face_corners.push(poly[i]);
                        face_corners.push(poly[i + 1]);
                    }
                }
            }
            _ => {}
        }
    }

    if positions.is_empty() || face_corners.is_empty() {
        bail!(
            "OBJ file '{}' contained zero vertices or zero faces",
            path.display()
        );
    }

    // Normalize bounding box: center X/Z at 0, place lowest point (min.y) flush at y = 0.0!
    let mut bbox_min = Vec3::splat(f32::INFINITY);
    let mut bbox_max = Vec3::splat(f32::NEG_INFINITY);
    for &p in &positions {
        bbox_min = bbox_min.min(p);
        bbox_max = bbox_max.max(p);
    }

    let extent = bbox_max - bbox_min;
    let max_dim = extent.x.max(extent.y).max(extent.z).max(1e-6);
    let scale = target_max_extent / max_dim;
    let center_x = (bbox_min.x + bbox_max.x) * 0.5;
    let center_z = (bbox_min.z + bbox_max.z) * 0.5;

    for p in &mut positions {
        p.x = (p.x - center_x) * scale;
        p.y = (p.y - bbox_min.y) * scale;
        p.z = (p.z - center_z) * scale;
    }

    // Case A: OBJ has no authored `vn` normals (e.g. Stanford Bunny, Utah Teapot, Spot, Armadillo).
    // Compute silky-smooth area-weighted vertex normals across shared topology!
    let has_authored_normals = !normals.is_empty()
        && face_corners.iter().any(|c| c[2] != usize::MAX);

    if !has_authored_normals {
        let mut smooth_normals = vec![Vec3::ZERO; positions.len()];
        for tri in face_corners.as_chunks::<3>().0 {
            let i0 = tri[0][0];
            let i1 = tri[1][0];
            let i2 = tri[2][0];
            let p0 = positions[i0];
            let p1 = positions[i1];
            let p2 = positions[i2];
            // Unnormalized cross product has length = 2 * triangle_area (area-weighted average!).
            let area_weighted_n = (p1 - p0).cross(p2 - p0);
            smooth_normals[i0] += area_weighted_n;
            smooth_normals[i1] += area_weighted_n;
            smooth_normals[i2] += area_weighted_n;
        }

        let vertices: Vec<MeshVertex> = positions
            .iter()
            .zip(smooth_normals.iter())
            .map(|(&pos, &n)| {
                MeshVertex::new(
                    pos.to_array(),
                    n.normalize_or(Vec3::Y).to_array(),
                    [0.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                )
            })
            .collect();

        let indices: Vec<u32> = face_corners.iter().map(|c| c[0] as u32).collect();

        log::info!(
            "Loaded OBJ '{}': {} vertices, {} triangles (computed smooth area-weighted normals)",
            file_name,
            vertices.len(),
            indices.len() / 3
        );
        return Ok(CpuMesh { vertices, indices });
    }

    // Case B: OBJ includes explicit `vn` / `vt` indices — deduplicate `(v, vt, vn)` tuples.
    let mut unique_map: HashMap<[usize; 3], u32> = HashMap::with_capacity(face_corners.len() / 2);
    let mut vertices: Vec<MeshVertex> = Vec::with_capacity(positions.len());
    let mut indices: Vec<u32> = Vec::with_capacity(face_corners.len());

    for corner in face_corners {
        if let Some(&existing_idx) = unique_map.get(&corner) {
            indices.push(existing_idx);
        } else {
            let pos = positions[corner[0]];
            let uv = texcoords
                .get(corner[1])
                .copied()
                .unwrap_or(Vec2::ZERO);
            let norm = normals
                .get(corner[2])
                .copied()
                .unwrap_or(Vec3::Y);

            let new_idx = vertices.len() as u32;
            vertices.push(MeshVertex::new(
                pos.to_array(),
                norm.to_array(),
                uv.to_array(),
                [1.0, 0.0, 0.0, 1.0],
            ));
            unique_map.insert(corner, new_idx);
            indices.push(new_idx);
        }
    }
    crate::scene::mesh::bake_smooth_normals(&mut vertices);

    log::info!(
        "Loaded OBJ '{}': {} vertices, {} triangles (authored normals)",
        file_name,
        vertices.len(),
        indices.len() / 3
    );
    Ok(CpuMesh { vertices, indices })
}

fn parse_obj_index(raw: &str, count: usize) -> Option<usize> {
    if raw.is_empty() {
        return None;
    }
    let idx: isize = raw.parse().ok()?;
    if idx > 0 {
        let zero_based = (idx - 1) as usize;
        (zero_based < count).then_some(zero_based)
    } else if idx < 0 {
        let rel = count as isize + idx;
        (rel >= 0 && (rel as usize) < count).then_some(rel as usize)
    } else {
        None
    }
}

fn parse_face_token(
    token: &str,
    pos_len: usize,
    uv_len: usize,
    norm_len: usize,
) -> Option<[usize; 3]> {
    let mut split = token.split('/');
    let pos_idx = parse_obj_index(split.next()?, pos_len)?;
    let uv_idx = split
        .next()
        .and_then(|s| parse_obj_index(s, uv_len))
        .unwrap_or(usize::MAX);
    let norm_idx = split
        .next()
        .and_then(|s| parse_obj_index(s, norm_len))
        .unwrap_or(usize::MAX);
    Some([pos_idx, uv_idx, norm_idx])
}

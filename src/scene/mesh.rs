use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::scene::obj_loader::load_obj_normalized;

/// 3D vertex packed with position, shading normal, UV, tangent, and position-averaged smooth outline normal (`60` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Unit tangent along +U (`xyz`) and bitangent handedness sign (`w = +1.0` or `-1.0`).
    pub tangent: [f32; 4],
    /// Position-averaged smooth normal (miHoYo / NiloCat technique) for crack-free Inverted-Hull outlines!
    pub smooth_normal: [f32; 3],
}

// SAFETY: `MeshVertex` is `#[repr(C)]` containing 15 `f32` values (`60` bytes, `align = 4`) with zero padding.
unsafe impl Zeroable for MeshVertex {}
// SAFETY: Every bit pattern is valid for `[f32; N]` fields with zero padding.
unsafe impl Pod for MeshVertex {}

impl MeshVertex {
    pub fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], tangent: [f32; 4]) -> Self {
        Self {
            position,
            normal,
            uv,
            tangent,
            smooth_normal: normal,
        }
    }
}

/// Computes position-averaged smooth normals across split UV/hard-edge vertices so Inverted-Hull
/// comic outlines extrude smoothly without cracking open at seams (miHoYo / NiloCat technique).
pub fn bake_smooth_normals(vertices: &mut [MeshVertex]) {
    let mut accum: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(vertices.len());
    for v in vertices.iter() {
        let key = [
            (v.position[0] * 10000.0).round() as i32,
            (v.position[1] * 10000.0).round() as i32,
            (v.position[2] * 10000.0).round() as i32,
        ];
        *accum.entry(key).or_insert(Vec3::ZERO) += Vec3::from_array(v.normal);
    }
    for v in vertices.iter_mut() {
        let key = [
            (v.position[0] * 10000.0).round() as i32,
            (v.position[1] * 10000.0).round() as i32,
            (v.position[2] * 10000.0).round() as i32,
        ];
        let fallback = Vec3::from_array(v.normal).normalize_or(Vec3::Y);
        let smooth = accum
            .get(&key)
            .copied()
            .unwrap_or(fallback)
            .normalize_or(fallback);
        v.smooth_normal = smooth.to_array();
    }
}

/// Built-in procedural primitives and classic Computer Graphics hall-of-fame `.obj` models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimitiveKind {
    Plane,
    Cube,
    Sphere,
    Torus,
    Octahedron,
    Cylinder,
    Cone,
    StanfordBunny,
    UtahTeapot,
    Suzanne,
    SpotCow,
    Armadillo,
}

impl PrimitiveKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Plane => "Ground Plane",
            Self::Cube => "Cube",
            Self::Sphere => "UV Sphere",
            Self::Torus => "Torus",
            Self::Octahedron => "Crystal",
            Self::Cylinder => "Cylinder",
            Self::Cone => "Cone",
            Self::StanfordBunny => "Stanford Bunny",
            Self::UtahTeapot => "Utah Teapot",
            Self::Suzanne => "Suzanne Monkey",
            Self::SpotCow => "Spot Cow",
            Self::Armadillo => "Stanford Armadillo",
        }
    }
}

/// CPU-side indexed triangle mesh ready for GPU upload.
pub struct CpuMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

impl CpuMesh {
    pub fn generate(kind: PrimitiveKind) -> Result<Self> {
        Ok(match kind {
            PrimitiveKind::Plane => Self::plane(40.0),
            PrimitiveKind::Cube => Self::cube(1.0),
            PrimitiveKind::Sphere => Self::uv_sphere(0.65, 48, 32),
            PrimitiveKind::Torus => Self::torus(0.62, 0.22, 56, 28),
            PrimitiveKind::Octahedron => Self::octahedron(0.70),
            PrimitiveKind::Cylinder => Self::cylinder(1.0, 1.0, 32),
            PrimitiveKind::Cone => Self::cone(1.0, 1.0, 24),
            PrimitiveKind::StanfordBunny => load_obj_normalized("stanford_bunny.obj", 1.85)?,
            PrimitiveKind::UtahTeapot => load_obj_normalized("utah_teapot.obj", 1.75)?,
            PrimitiveKind::Suzanne => load_obj_normalized("suzanne.obj", 1.45)?,
            PrimitiveKind::SpotCow => load_obj_normalized("spot_cow.obj", 1.55)?,
            PrimitiveKind::Armadillo => load_obj_normalized("armadillo.obj", 1.95)?,
        })
    }

    pub fn plane(half_extent: f32) -> Self {
        let e = half_extent;
        let n = [0.0, 1.0, 0.0];
        let t = [1.0, 0.0, 0.0, 1.0];
        let vertices = vec![
            MeshVertex::new([-e, 0.0,  e], n, [0.0, 1.0], t),
            MeshVertex::new([ e, 0.0,  e], n, [1.0, 1.0], t),
            MeshVertex::new([ e, 0.0, -e], n, [1.0, 0.0], t),
            MeshVertex::new([-e, 0.0, -e], n, [0.0, 0.0], t),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        Self { vertices, indices }
    }

    pub fn cube(size: f32) -> Self {
        let h = size * 0.5;
        type CubeFace = ([f32; 3], [f32; 4], [[f32; 3]; 4]);
        let faces: [CubeFace; 6] = [
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]]),
            ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, 1.0], [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0], [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]]),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]]),
        ];

        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);

        for (normal, tangent, corners) in faces {
            let base = vertices.len() as u32;
            for (pos, uv) in corners.into_iter().zip(uvs) {
                vertices.push(MeshVertex::new(pos, normal, uv, tangent));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        bake_smooth_normals(&mut vertices);

        Self { vertices, indices }
    }

    pub fn uv_sphere(radius: f32, sectors: u32, stacks: u32) -> Self {
        let mut vertices = Vec::with_capacity(((sectors + 1) * (stacks + 1)) as usize);
        let mut indices = Vec::with_capacity((sectors * stacks * 6) as usize);

        for i in 0..=stacks {
            let v = i as f32 / stacks as f32;
            let phi = PI * v;
            let y = phi.cos();
            let sin_phi = phi.sin();

            for j in 0..=sectors {
                let u = j as f32 / sectors as f32;
                let theta = TAU * u;
                let x = sin_phi * theta.sin();
                let z = sin_phi * theta.cos();

                let normal = [x, y, z];
                let position = [x * radius, y * radius, z * radius];
                let tangent = [theta.cos(), 0.0, -theta.sin(), 1.0];
                vertices.push(MeshVertex::new(position, normal, [u, v], tangent));
            }
        }

        let row = sectors + 1;
        for i in 0..stacks {
            for j in 0..sectors {
                let k1 = i * row + j;
                let k2 = k1 + row;
                indices.extend_from_slice(&[k1, k2, k2 + 1, k1, k2 + 1, k1 + 1]);
            }
        }

        Self { vertices, indices }
    }

    pub fn torus(major_r: f32, minor_r: f32, major_seg: u32, minor_seg: u32) -> Self {
        let mut vertices = Vec::with_capacity(((major_seg + 1) * (minor_seg + 1)) as usize);
        let mut indices = Vec::with_capacity((major_seg * minor_seg * 6) as usize);

        for i in 0..=major_seg {
            let u = i as f32 / major_seg as f32;
            let theta = TAU * u;
            let (sin_t, cos_t) = theta.sin_cos();

            for j in 0..=minor_seg {
                let v = j as f32 / minor_seg as f32;
                let phi = TAU * v;
                let (sin_p, cos_p) = phi.sin_cos();

                let ring_r = major_r + minor_r * cos_p;
                let position = [ring_r * cos_t, minor_r * sin_p, -ring_r * sin_t];
                let normal = [cos_p * cos_t, sin_p, -cos_p * sin_t];
                let tangent = [-sin_t, 0.0, -cos_t, 1.0];

                vertices.push(MeshVertex::new(position, normal, [u, v], tangent));
            }
        }

        let row = minor_seg + 1;
        for i in 0..major_seg {
            for j in 0..minor_seg {
                let k1 = i * row + j;
                let k2 = k1 + row;
                indices.extend_from_slice(&[k1, k2, k2 + 1, k1, k2 + 1, k1 + 1]);
            }
        }

        Self { vertices, indices }
    }

    pub fn octahedron(radius: f32) -> Self {
        let top = [0.0, radius * 1.25, 0.0];
        let bot = [0.0, -radius * 1.25, 0.0];
        let pz = [0.0, 0.0, radius];
        let px = [radius, 0.0, 0.0];
        let nz = [0.0, 0.0, -radius];
        let nx = [-radius, 0.0, 0.0];

        let tris: [[[f32; 3]; 3]; 8] = [
            [top, pz, px],
            [top, px, nz],
            [top, nz, nx],
            [top, nx, pz],
            [bot, px, pz],
            [bot, nz, px],
            [bot, nx, nz],
            [bot, pz, nx],
        ];

        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(24);
        let default_t = [1.0, 0.0, 0.0, 1.0];

        for tri in tris {
            let a = glam::Vec3::from_array(tri[0]);
            let b = glam::Vec3::from_array(tri[1]);
            let c = glam::Vec3::from_array(tri[2]);
            let n = (b - a).cross(c - a).normalize_or_zero().to_array();
            let base = vertices.len() as u32;
            vertices.push(MeshVertex::new(tri[0], n, [0.5, 0.0], default_t));
            vertices.push(MeshVertex::new(tri[1], n, [0.0, 1.0], default_t));
            vertices.push(MeshVertex::new(tri[2], n, [1.0, 1.0], default_t));
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        bake_smooth_normals(&mut vertices);

        Self { vertices, indices }
    }

    /// Unit cylinder (`radius`, `height` centered at `y = 0`) with smooth side walls and flat caps.
    pub fn cylinder(radius: f32, height: f32, segments: u32) -> Self {
        let half_h = height * 0.5;
        let segs = segments.max(6);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        // Side wall
        let side_base = vertices.len() as u32;
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let nx = cos_t;
            let nz = sin_t;
            let tangent = [-sin_t, 0.0, cos_t, 1.0];
            vertices.push(MeshVertex::new(
                [radius * nx, half_h, radius * nz],
                [nx, 0.0, nz],
                [u, 0.0],
                tangent,
            ));
            vertices.push(MeshVertex::new(
                [radius * nx, -half_h, radius * nz],
                [nx, 0.0, nz],
                [u, 1.0],
                tangent,
            ));
        }
        for i in 0..segs {
            let a = side_base + i * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            indices.extend_from_slice(&[a, c, b, c, d, b]);
        }

        // Top & bottom caps
        for (y, ny, flip) in [(half_h, 1.0_f32, false), (-half_h, -1.0_f32, true)] {
            let center_idx = vertices.len() as u32;
            vertices.push(MeshVertex::new(
                [0.0, y, 0.0],
                [0.0, ny, 0.0],
                [0.5, 0.5],
                [1.0, 0.0, 0.0, 1.0],
            ));
            let ring_base = vertices.len() as u32;
            for i in 0..=segs {
                let theta = (i as f32 / segs as f32) * TAU;
                let (sin_t, cos_t) = theta.sin_cos();
                vertices.push(MeshVertex::new(
                    [radius * cos_t, y, radius * sin_t],
                    [0.0, ny, 0.0],
                    [0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t],
                    [1.0, 0.0, 0.0, 1.0],
                ));
            }
            for i in 0..segs {
                if flip {
                    indices.extend_from_slice(&[center_idx, ring_base + i, ring_base + i + 1]);
                } else {
                    indices.extend_from_slice(&[center_idx, ring_base + i + 1, ring_base + i]);
                }
            }
        }
        bake_smooth_normals(&mut vertices);

        Self { vertices, indices }
    }

    /// Unit cone (`radius`, `height` centered at `y = 0`, apex at `+height/2`) with bottom cap.
    pub fn cone(radius: f32, height: f32, segments: u32) -> Self {
        let half_h = height * 0.5;
        let segs = segments.max(6);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let slope_y = radius / (radius * radius + height * height).sqrt();
        let slope_r = height / (radius * radius + height * height).sqrt();

        for i in 0..segs {
            let u0 = i as f32 / segs as f32;
            let u1 = (i + 1) as f32 / segs as f32;
            let t0 = u0 * TAU;
            let t1 = u1 * TAU;
            let tm = (t0 + t1) * 0.5;
            let (s0, c0) = t0.sin_cos();
            let (s1, c1) = t1.sin_cos();
            let (sm, cm) = tm.sin_cos();

            let base = vertices.len() as u32;
            vertices.push(MeshVertex::new(
                [0.0, half_h, 0.0],
                [slope_r * cm, slope_y, slope_r * sm],
                [(u0 + u1) * 0.5, 0.0],
                [-sm, 0.0, cm, 1.0],
            ));
            vertices.push(MeshVertex::new(
                [radius * c1, -half_h, radius * s1],
                [slope_r * c1, slope_y, slope_r * s1],
                [u1, 1.0],
                [-s1, 0.0, c1, 1.0],
            ));
            vertices.push(MeshVertex::new(
                [radius * c0, -half_h, radius * s0],
                [slope_r * c0, slope_y, slope_r * s0],
                [u0, 1.0],
                [-s0, 0.0, c0, 1.0],
            ));
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }

        let center_idx = vertices.len() as u32;
        vertices.push(MeshVertex::new(
            [0.0, -half_h, 0.0],
            [0.0, -1.0, 0.0],
            [0.5, 0.5],
            [1.0, 0.0, 0.0, 1.0],
        ));
        let ring_base = vertices.len() as u32;
        for i in 0..=segs {
            let theta = (i as f32 / segs as f32) * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            vertices.push(MeshVertex::new(
                [radius * cos_t, -half_h, radius * sin_t],
                [0.0, -1.0, 0.0],
                [0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t],
                [1.0, 0.0, 0.0, 1.0],
            ));
        }
        for i in 0..segs {
            indices.extend_from_slice(&[center_idx, ring_base + i, ring_base + i + 1]);
        }
        bake_smooth_normals(&mut vertices);

        Self { vertices, indices }
    }
}

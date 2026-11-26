use std::f32::consts::{PI, TAU};

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::scene::obj_loader::load_obj_normalized;

/// 3D vertex packed with position, surface normal, and texture coordinates (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

// SAFETY: `MeshVertex` is `#[repr(C)]` containing 8 `f32` values (`32` bytes, `align = 4`) with zero padding.
unsafe impl Zeroable for MeshVertex {}
// SAFETY: Every bit pattern is valid for `[f32; N]` fields with zero padding.
unsafe impl Pod for MeshVertex {}

/// Built-in procedural primitives and classic Computer Graphics hall-of-fame `.obj` models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimitiveKind {
    Plane,
    Cube,
    Sphere,
    Torus,
    Octahedron,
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
        let vertices = vec![
            MeshVertex { position: [-e, 0.0,  e], normal: n, uv: [0.0, 1.0] },
            MeshVertex { position: [ e, 0.0,  e], normal: n, uv: [1.0, 1.0] },
            MeshVertex { position: [ e, 0.0, -e], normal: n, uv: [1.0, 0.0] },
            MeshVertex { position: [-e, 0.0, -e], normal: n, uv: [0.0, 0.0] },
        ];
        // Counter-clockwise from above (+Y): (-e, e) -> (e, e) -> (e, -e) -> (-e, -e)
        let indices = vec![0, 1, 2, 0, 2, 3];
        Self { vertices, indices }
    }

    pub fn cube(size: f32) -> Self {
        let h = size * 0.5;
        // 6 faces with sharp per-face normals, CCW winding from outside
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            // +Z front
            ([0.0, 0.0, 1.0], [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]]),
            // -Z back
            ([0.0, 0.0, -1.0], [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]]),
            // +X right
            ([1.0, 0.0, 0.0], [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]]),
            // -X left
            ([-1.0, 0.0, 0.0], [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]]),
            // +Y top
            ([0.0, 1.0, 0.0], [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]]),
            // -Y bottom
            ([0.0, -1.0, 0.0], [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]]),
        ];

        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);

        for (normal, corners) in faces {
            let base = vertices.len() as u32;
            for (pos, uv) in corners.into_iter().zip(uvs) {
                vertices.push(MeshVertex { position: pos, normal, uv });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        Self { vertices, indices }
    }

    pub fn uv_sphere(radius: f32, sectors: u32, stacks: u32) -> Self {
        let mut vertices = Vec::with_capacity(((sectors + 1) * (stacks + 1)) as usize);
        let mut indices = Vec::with_capacity((sectors * stacks * 6) as usize);

        for i in 0..=stacks {
            let v = i as f32 / stacks as f32;
            let phi = PI * v; // 0 (north pole +Y) .. PI (south pole -Y)
            let y = phi.cos();
            let sin_phi = phi.sin();

            for j in 0..=sectors {
                let u = j as f32 / sectors as f32;
                let theta = TAU * u;
                let x = sin_phi * theta.sin();
                let z = sin_phi * theta.cos();

                let normal = [x, y, z];
                let position = [x * radius, y * radius, z * radius];
                vertices.push(MeshVertex {
                    position,
                    normal,
                    uv: [u, v],
                });
            }
        }

        let row = sectors + 1;
        for i in 0..stacks {
            for j in 0..sectors {
                let k1 = i * row + j;
                let k2 = k1 + row;
                // CCW outside: (i, j) -> (i+1, j) -> (i+1, j+1) and (i, j) -> (i+1, j+1) -> (i, j+1)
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

                vertices.push(MeshVertex {
                    position,
                    normal,
                    uv: [u, v],
                });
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

        for tri in tris {
            let a = glam::Vec3::from_array(tri[0]);
            let b = glam::Vec3::from_array(tri[1]);
            let c = glam::Vec3::from_array(tri[2]);
            let n = (b - a).cross(c - a).normalize_or_zero().to_array();
            let base = vertices.len() as u32;
            vertices.push(MeshVertex { position: tri[0], normal: n, uv: [0.5, 0.0] });
            vertices.push(MeshVertex { position: tri[1], normal: n, uv: [0.0, 1.0] });
            vertices.push(MeshVertex { position: tri[2], normal: n, uv: [1.0, 1.0] });
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }

        Self { vertices, indices }
    }
}

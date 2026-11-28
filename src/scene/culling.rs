use glam::{Mat4, Vec3, Vec4};

/// World-space Axis-Aligned Bounding Box (AABB) used for fast CPU Frustum Culling.
#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for p in points {
            min = min.min(p);
            max = max.max(p);
        }
        if !min.is_finite() {
            Self {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            }
        } else {
            Self { min, max }
        }
    }
}

/// Six inward-pointing clip-space frustum planes extracted from `view_proj` via Gribb-Hartmann.
///
/// Each plane is stored as `(nx, ny, nz, d)` where `dot(n, p) + d >= 0` means inside the frustum.
#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Extracts Left, Right, Bottom, Top, Near (`z >= 0` Vulkan!), Far (`z <= w`) planes from `vp`.
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let raw_planes = [
            r3 + r0, // Left   : x + w >= 0
            r3 - r0, // Right  : w - x >= 0
            r3 + r1, // Bottom : y + w >= 0
            r3 - r1, // Top    : w - y >= 0
            r2,      // Near   : z >= 0 (Vulkan [0, 1] depth!)
            r3 - r2, // Far    : w - z >= 0
        ];

        let mut planes = [Vec4::ZERO; 6];
        for (dst, p) in planes.iter_mut().zip(raw_planes) {
            let len = Vec3::new(p.x, p.y, p.z).length().max(1e-6);
            *dst = p / len;
        }
        Self { planes }
    }

    /// Returns `true` if `aabb` is at least partially inside the camera frustum.
    ///
    /// Uses the "positive vertex" test: for each plane, test the AABB corner furthest along the
    /// plane's inward normal. If even that corner is outside (`< 0`), the entire box is invisible.
    pub fn intersects_aabb(&self, aabb: Aabb) -> bool {
        for plane in &self.planes {
            let p_vert = Vec3::new(
                if plane.x >= 0.0 {
                    aabb.max.x
                } else {
                    aabb.min.x
                },
                if plane.y >= 0.0 {
                    aabb.max.y
                } else {
                    aabb.min.y
                },
                if plane.z >= 0.0 {
                    aabb.max.z
                } else {
                    aabb.min.z
                },
            );
            if plane.x * p_vert.x + plane.y * p_vert.y + plane.z * p_vert.z + plane.w < 0.0 {
                return false;
            }
        }
        true
    }
}

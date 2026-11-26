pub mod camera;
pub mod mesh;
pub mod obj_loader;

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::scene::camera::Camera;
use crate::scene::mesh::PrimitiveKind;

/// Procedural 3D spatial surface texture pattern (works even on UV-less laser scans like Bunny!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SurfacePattern {
    #[default]
    Solid,
    Marble,
    Checkerboard,
    ContourBands,
}

impl SurfacePattern {
    pub const ALL: [Self; 4] = [
        Self::Solid,
        Self::Marble,
        Self::Checkerboard,
        Self::ContourBands,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Solid => "Solid",
            Self::Marble => "Marble",
            Self::Checkerboard => "Checker",
            Self::ContourBands => "Contours",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::Solid => 0.0,
            Self::Marble => 1.0,
            Self::Checkerboard => 2.0,
            Self::ContourBands => 3.0,
        }
    }
}

/// Interactive CG visualization mode for inspecting internal pipeline math in real time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DebugViewMode {
    #[default]
    LitPbr,
    WorldNormals,
    ShadowFactor,
    LinearDepth,
}

impl DebugViewMode {
    pub const ALL: [Self; 4] = [
        Self::LitPbr,
        Self::WorldNormals,
        Self::ShadowFactor,
        Self::LinearDepth,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LitPbr => "PBR Lit",
            Self::WorldNormals => "Normals",
            Self::ShadowFactor => "Shadows",
            Self::LinearDepth => "Depth",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::LitPbr => 0.0,
            Self::WorldNormals => 1.0,
            Self::ShadowFactor => 2.0,
            Self::LinearDepth => 3.0,
        }
    }
}

/// Individual 3D object in the decoupled Scene IR (ready for JSON / LLM generation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneObject {
    pub name: String,
    pub primitive: PrimitiveKind,
    pub position: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
    /// Linear-space RGB albedo (`[0.0..=1.0]`).
    pub base_color: [f32; 3],
    /// Metallic factor (`0.0` = dielectric ceramic/plastic, `1.0` = pure metal).
    pub metallic: f32,
    /// Surface microfacet roughness (`0.05` = mirror-smooth, `1.0` = matte).
    pub roughness: f32,
    /// Self-emission multiplier (`0.0` = none).
    pub emissive: f32,
    /// Procedural 3D surface pattern (`Solid`, `Marble`, `Checkerboard`, `ContourBands`).
    #[serde(default)]
    pub pattern: SurfacePattern,
    /// Renders procedural anti-aliased studio grid lines when true.
    pub is_ground_grid: bool,
    /// Turntable Y-axis rotation speed in degrees/sec (`0.0` = static).
    pub auto_rotate_deg_per_sec: f32,
    pub visible: bool,
}

impl SceneObject {
    pub fn model_matrix(&self) -> Mat4 {
        let rot = Quat::from_euler(
            EulerRot::YXZ,
            self.rotation_deg.y.to_radians(),
            self.rotation_deg.x.to_radians(),
            self.rotation_deg.z.to_radians(),
        );
        Mat4::from_scale_rotation_translation(self.scale, rot, self.position)
    }
}

/// Parameterized directional sun light with PCF soft shadow configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectionalLight {
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default = "default_shadow_softness")]
    pub shadow_softness: f32,
}

fn default_true() -> bool {
    true
}

fn default_shadow_softness() -> f32 {
    1.6
}

impl DirectionalLight {
    pub fn direction_to_sun(&self) -> Vec3 {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.to_radians();
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize_or_zero()
    }

    /// Computes orthographic Light-Space View-Projection matrix (`World -> Sun Clip [0..1]`).
    pub fn light_view_proj_matrix(&self, focus_center: Vec3) -> Mat4 {
        let dir = self.direction_to_sun();
        let focus = Vec3::new(focus_center.x, 0.0, focus_center.z);
        let light_eye = focus + dir * 12.0;
        let up = if dir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
        let light_view = Mat4::look_at_rh(light_eye, focus, up);
        let ortho_half = 5.6;
        let light_proj =
            Mat4::orthographic_rh(-ortho_half, ortho_half, -ortho_half, ortho_half, 1.0, 26.0);
        light_proj * light_view
    }
}

/// Complete serializable 3D Scene IR decoupled from all Vulkan handles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneConfig {
    pub name: String,
    pub clear_color_linear: [f32; 4],
    pub sky_ambient: [f32; 3],
    pub ground_ambient: [f32; 3],
    pub animate_scene: bool,
    #[serde(default)]
    pub debug_view: DebugViewMode,
    pub sun: DirectionalLight,
    pub camera: Camera,
    pub objects: Vec<SceneObject>,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self::preset_cg_hall_of_fame()
    }
}

impl SceneConfig {
    /// Default showcase: Marble-veined Stanford Bunny, Copper Utah Teapot, and Floating Suzanne casting soft shadows!
    pub fn preset_cg_hall_of_fame() -> Self {
        Self {
            name: String::from("M4 - Soft Shadows & Procedural Materials"),
            clear_color_linear: [0.018, 0.024, 0.038, 1.0],
            sky_ambient: [0.17, 0.25, 0.42],
            ground_ambient: [0.05, 0.06, 0.09],
            animate_scene: true,
            debug_view: DebugViewMode::LitPbr,
            sun: DirectionalLight {
                azimuth_deg: 42.0,
                elevation_deg: 38.0,
                color: [1.0, 0.96, 0.90],
                intensity: 4.0,
                cast_shadows: true,
                shadow_softness: 1.6,
            },
            camera: Camera::default(),
            objects: vec![
                SceneObject {
                    name: String::from("Studio Floor Grid"),
                    primitive: PrimitiveKind::Plane,
                    position: Vec3::ZERO,
                    rotation_deg: Vec3::ZERO,
                    scale: Vec3::ONE,
                    base_color: [0.042, 0.052, 0.072],
                    metallic: 0.05,
                    roughness: 0.80,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: true,
                    auto_rotate_deg_per_sec: 0.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("Stanford Bunny (1994)"),
                    primitive: PrimitiveKind::StanfordBunny,
                    position: Vec3::new(0.05, 0.0, 0.10),
                    rotation_deg: Vec3::new(0.0, 22.0, 0.0),
                    scale: Vec3::splat(1.15),
                    // Carved Carrara white-ivory marble sculpture!
                    base_color: [0.90, 0.85, 0.78],
                    metallic: 0.06,
                    roughness: 0.18,
                    emissive: 0.0,
                    pattern: SurfacePattern::Marble,
                    is_ground_grid: false,
                    auto_rotate_deg_per_sec: 16.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("Utah Teapot (1975)"),
                    primitive: PrimitiveKind::UtahTeapot,
                    position: Vec3::new(-2.35, 0.0, 0.65),
                    rotation_deg: Vec3::new(0.0, 24.0, 0.0),
                    scale: Vec3::splat(1.12),
                    base_color: [0.95, 0.50, 0.28],
                    metallic: 0.88,
                    roughness: 0.20,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: false,
                    auto_rotate_deg_per_sec: -14.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("Suzanne (Blender)"),
                    primitive: PrimitiveKind::Suzanne,
                    position: Vec3::new(1.95, 0.35, -0.25),
                    rotation_deg: Vec3::new(-12.0, -24.0, 0.0),
                    scale: Vec3::ONE,
                    base_color: [0.14, 0.68, 0.92],
                    metallic: 0.25,
                    roughness: 0.16,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: false,
                    auto_rotate_deg_per_sec: 0.0,
                    visible: true,
                },
            ],
        }
    }

    pub fn preset_armadillo_and_spot() -> Self {
        let mut cfg = Self::preset_cg_hall_of_fame();
        cfg.name = String::from("Stanford Armadillo & Spot Cow");
        cfg.objects = vec![
            cfg.objects[0].clone(),
            SceneObject {
                name: String::from("Stanford Armadillo (100k tris)"),
                primitive: PrimitiveKind::Armadillo,
                position: Vec3::new(-0.15, 0.0, 0.0),
                rotation_deg: Vec3::new(0.0, 165.0, 0.0),
                scale: Vec3::splat(1.12),
                base_color: [0.92, 0.72, 0.26],
                metallic: 0.85,
                roughness: 0.24,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 18.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Spot the Cow (CMU)"),
                primitive: PrimitiveKind::SpotCow,
                position: Vec3::new(-2.05, 0.0, 0.45),
                rotation_deg: Vec3::new(0.0, 145.0, 0.0),
                scale: Vec3::ONE,
                base_color: [0.92, 0.42, 0.48],
                metallic: 0.08,
                roughness: 0.22,
                emissive: 0.0,
                pattern: SurfacePattern::Checkerboard,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Jade Bunny"),
                primitive: PrimitiveKind::StanfordBunny,
                position: Vec3::new(1.85, 0.0, -0.15),
                rotation_deg: Vec3::new(0.0, -25.0, 0.0),
                scale: Vec3::splat(0.95),
                base_color: [0.12, 0.78, 0.48],
                metallic: 0.18,
                roughness: 0.15,
                emissive: 0.0,
                pattern: SurfacePattern::Marble,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            },
        ];
        cfg
    }

    pub fn preset_geometric_primitives() -> Self {
        let mut cfg = Self::preset_cg_hall_of_fame();
        cfg.name = String::from("M3 Geometric Primitives");
        cfg.objects = vec![
            cfg.objects[0].clone(),
            SceneObject {
                name: String::from("Brushed Gold Torus"),
                primitive: PrimitiveKind::Torus,
                position: Vec3::new(0.0, 1.18, 0.0),
                rotation_deg: Vec3::new(58.0, 22.0, 14.0),
                scale: Vec3::splat(1.18),
                base_color: [0.98, 0.72, 0.24],
                metallic: 0.92,
                roughness: 0.20,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 26.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Ruby Core Crystal"),
                primitive: PrimitiveKind::Octahedron,
                position: Vec3::new(0.0, 1.18, 0.0),
                rotation_deg: Vec3::new(12.0, 35.0, 0.0),
                scale: Vec3::splat(0.56),
                base_color: [0.95, 0.14, 0.38],
                metallic: 0.30,
                roughness: 0.16,
                emissive: 0.18,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: -42.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Cobalt Ceramic Sphere"),
                primitive: PrimitiveKind::Sphere,
                position: Vec3::new(-1.95, 0.65, 0.45),
                rotation_deg: Vec3::ZERO,
                scale: Vec3::ONE,
                base_color: [0.10, 0.48, 0.96],
                metallic: 0.12,
                roughness: 0.12,
                emissive: 0.0,
                pattern: SurfacePattern::Checkerboard,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Emerald Monolith"),
                primitive: PrimitiveKind::Cube,
                position: Vec3::new(1.90, 0.62, -0.30),
                rotation_deg: Vec3::new(0.0, -28.0, 0.0),
                scale: Vec3::new(1.10, 1.24, 1.10),
                base_color: [0.10, 0.76, 0.46],
                metallic: 0.28,
                roughness: 0.26,
                emissive: 0.0,
                pattern: SurfacePattern::Marble,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: -14.0,
                visible: true,
            },
        ];
        cfg
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let json_text = fs::read_to_string(path)
            .with_context(|| format!("failed to read scene file '{}'", path.display()))?;
        let config = serde_json::from_str(&json_text)
            .with_context(|| format!("failed to parse scene JSON '{}'", path.display()))?;
        Ok(config)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json_text = serde_json::to_string_pretty(self)
            .context("failed to serialize SceneConfig to JSON")?;
        fs::write(path, json_text)
            .with_context(|| format!("failed to write scene file '{}'", path.display()))?;
        Ok(())
    }
}

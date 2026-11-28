pub mod camera;
pub mod culling;
pub mod diorama;
pub mod gltf_loader;
pub mod hdr_loader;
pub mod mesh;
pub mod obj_loader;
pub mod pmx_loader;
pub mod skinning;

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::scene::camera::Camera;
use crate::scene::mesh::PrimitiveKind;
use crate::scene::skinning::PoseConfig;

/// Photographic CC0 Poly Haven HDRI environment maps under `assets/env/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EnvironmentPreset {
    #[default]
    StudioSoftboxes,
    RoyalEsplanade,
    VeniceSunset,
}

impl EnvironmentPreset {
    pub const ALL: [Self; 3] = [
        Self::StudioSoftboxes,
        Self::RoyalEsplanade,
        Self::VeniceSunset,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::StudioSoftboxes => "Photo Studio",
            Self::RoyalEsplanade => "Royal Esplanade",
            Self::VeniceSunset => "Venice Sunset",
        }
    }

    pub fn hdr_file(self) -> &'static str {
        match self {
            Self::StudioSoftboxes => "studio_small_09_1k.hdr",
            Self::RoyalEsplanade => "royal_esplanade_1k.hdr",
            Self::VeniceSunset => "venice_sunset_1k.hdr",
        }
    }
}

/// Image-Based Lighting (IBL), Skybox & SSAO / Specular-AA configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentConfig {
    pub preset: EnvironmentPreset,
    pub intensity: f32,
    pub rotation_deg: f32,
    pub skybox_blur: f32,
    pub show_skybox: bool,
    #[serde(default = "default_true")]
    pub ssao_enabled: bool,
    #[serde(default = "default_ssao_radius")]
    pub ssao_radius: f32,
    #[serde(default = "default_ssao_strength")]
    pub ssao_strength: f32,
    #[serde(default = "default_spec_aa")]
    pub specular_aa: f32,
}

fn default_ssao_radius() -> f32 {
    0.45
}

fn default_ssao_strength() -> f32 {
    1.55
}

fn default_spec_aa() -> f32 {
    1.0
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self {
            preset: EnvironmentPreset::StudioSoftboxes,
            intensity: 1.20,
            rotation_deg: 35.0,
            skybox_blur: 0.32,
            show_skybox: true,
            ssao_enabled: true,
            ssao_radius: 0.45,
            ssao_strength: 1.55,
            specular_aa: 1.0,
        }
    }
}

/// Procedural 3D spatial surface texture pattern.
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
    SsaoMask,
    MirrorIbl,
    WorldNormals,
    ShadowFactor,
}

impl DebugViewMode {
    pub const ALL: [Self; 5] = [
        Self::LitPbr,
        Self::SsaoMask,
        Self::MirrorIbl,
        Self::WorldNormals,
        Self::ShadowFactor,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LitPbr => "PBR",
            Self::SsaoMask => "SSAO",
            Self::MirrorIbl => "Refl",
            Self::WorldNormals => "Norm",
            Self::ShadowFactor => "Shad",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::LitPbr => 0.0,
            Self::SsaoMask => 1.0,
            Self::MirrorIbl => 2.0,
            Self::WorldNormals => 3.0,
            Self::ShadowFactor => 4.0,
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
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    /// Glossy dielectric glaze coat (`0.0` = bare, `1.0` = glazed porcelain / car lacquer).
    #[serde(default)]
    pub clearcoat: f32,
    pub emissive: f32,
    #[serde(default)]
    pub pattern: SurfacePattern,
    pub is_ground_grid: bool,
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
    #[serde(default = "default_shadow_extent")]
    pub shadow_extent: f32,
}

fn default_true() -> bool {
    true
}

fn default_shadow_softness() -> f32 {
    1.6
}

fn default_shadow_extent() -> f32 {
    5.6
}

impl DirectionalLight {
    pub fn direction_to_sun(&self) -> Vec3 {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.to_radians();
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize_or_zero()
    }

    pub fn light_view_proj_matrix(&self, focus_center: Vec3) -> Mat4 {
        let dir = self.direction_to_sun();
        let ortho_half = self.shadow_extent.max(2.0);
        let focus = if ortho_half > 10.0 {
            Vec3::new(0.0, 2.0, 0.0)
        } else {
            Vec3::new(focus_center.x, 0.0, focus_center.z)
        };
        let dist = (ortho_half * 2.2).max(12.0);
        let light_eye = focus + dir * dist;
        let up = if dir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
        let light_view = Mat4::look_at_rh(light_eye, focus, up);
        let light_proj = Mat4::orthographic_rh(
            -ortho_half,
            ortho_half,
            -ortho_half,
            ortho_half,
            0.5,
            dist * 2.4,
        );
        light_proj * light_view
    }
}

/// Dynamic omnidirectional point light (e.g. Sponza flickering fire braziers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointLight {
    pub name: String,
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub flicker: bool,
    pub enabled: bool,
}

/// Real-time HDR Post-Processing (Bloom + Exposure), Frustum Culling, and Hardware RT/PT toggles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostProcessConfig {
    pub frustum_culling: bool,
    pub bloom_enabled: bool,
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    pub exposure: f32,
    pub point_light_scale: f32,
    /// Toggleable Hardware Ray-Traced Sun Shadows (`VK_KHR_ray_query`) in real-time raster mode.
    #[serde(default)]
    pub rt_shadows: bool,
    /// Toggleable Hardware-Accelerated Progressive Monte Carlo Path Tracing (`pathtrace.comp`).
    #[serde(default)]
    pub path_tracing: bool,
    /// Maximum ray bounce depth for Path Tracing (`1..=6`, default `4`).
    #[serde(default = "default_pt_bounces")]
    pub pt_max_bounces: u32,
    /// Photographic lens vignette strength (`0.0 .. 1.0`).
    #[serde(default = "default_vignette")]
    pub vignette: f32,
    /// Camera Depth-of-Field bokeh blur strength (`0.0 .. 1.0`).
    #[serde(default)]
    pub dof_strength: f32,
    /// Toggleable Hardware 4x MSAA on the main 3D forward Dynamic Rendering pass.
    #[serde(default = "default_true")]
    pub msaa_4x: bool,
    /// Internal HDR render resolution multiplier (`1.0` = Native, `1.25` / `1.5` = SSAA Super-Sampling).
    #[serde(default = "default_render_scale")]
    pub render_scale: f32,
}

fn default_render_scale() -> f32 {
    1.0
}

fn default_pt_bounces() -> u32 {
    4
}

fn default_vignette() -> f32 {
    0.25
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self {
            frustum_culling: true,
            bloom_enabled: true,
            bloom_threshold: 1.15,
            bloom_intensity: 0.32,
            exposure: 1.0,
            point_light_scale: 1.0,
            rt_shadows: true,
            path_tracing: false,
            pt_max_bounces: 4,
            vignette: 0.25,
            dof_strength: 0.0,
            msaa_4x: true,
            render_scale: 1.0,
        }
    }
}

/// Selectable real-time rendering style (`Realistic PBR` | `Endfield Stylized` | `Genshin Cel/Toon`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ShadingStyle {
    #[default]
    RealisticPbr,
    EndfieldStylized,
    GenshinToon,
}

impl ShadingStyle {
    pub const ALL: [Self; 3] = [
        Self::RealisticPbr,
        Self::EndfieldStylized,
        Self::GenshinToon,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::RealisticPbr => "Realistic PBR",
            Self::EndfieldStylized => "Endfield Style",
            Self::GenshinToon => "Genshin Toon",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::RealisticPbr => "PBR",
            Self::EndfieldStylized => "Endfield",
            Self::GenshinToon => "Genshin",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::RealisticPbr => 0.0,
            Self::EndfieldStylized => 1.0,
            Self::GenshinToon => 2.0,
        }
    }
}

/// Stylized NPR / Anime shading & Inverted-Hull comic outline configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleConfig {
    pub shading_style: ShadingStyle,
    pub outline_enabled: bool,
    /// When `true`, skips dark outer lineart on Face/Skin (`mat_class == 1`) for a clean, soft anime look.
    #[serde(default = "default_true")]
    pub soft_face_outline: bool,
    pub outline_width_px: f32,
    pub outline_color: [f32; 3],
    pub toon_threshold: f32,
    pub toon_feather: f32,
    pub shadow_tint: [f32; 3],
    pub rim_strength: f32,
}

impl Default for StyleConfig {
    fn default() -> Self {
        Self {
            shading_style: ShadingStyle::RealisticPbr,
            outline_enabled: false,
            soft_face_outline: true,
            outline_width_px: 1.6,
            outline_color: [0.06, 0.04, 0.08],
            toon_threshold: 0.48,
            toon_feather: 0.06,
            shadow_tint: [0.46, 0.50, 0.72],
            rim_strength: 0.85,
        }
    }
}

impl StyleConfig {
    pub fn apply_preset(&mut self, style: ShadingStyle) {
        self.shading_style = style;
        match style {
            ShadingStyle::RealisticPbr => {
                self.outline_enabled = false;
            }
            ShadingStyle::EndfieldStylized => {
                self.outline_enabled = true;
                self.outline_width_px = 0.55;
                self.outline_color = [0.06, 0.07, 0.10];
                self.toon_threshold = 0.44;
                self.toon_feather = 0.22;
                self.shadow_tint = [0.52, 0.58, 0.72];
                self.rim_strength = 0.88;
            }
            ShadingStyle::GenshinToon => {
                // Authentic Genshin Impact: crisp ~0.95px warm dark-brown lineart, airy high-key rose-lavender shadows!
                self.outline_enabled = true;
                self.outline_width_px = 0.95;
                self.outline_color = [0.22, 0.11, 0.10];
                self.toon_threshold = 0.48;
                self.toon_feather = 0.055;
                self.shadow_tint = [0.82, 0.74, 0.80];
                self.rim_strength = 0.78;
            }
        }
    }
}

/// Complete serializable 3D Scene IR decoupled from all Vulkan handles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneConfig {
    pub name: String,
    /// Optional architectural environment glTF (e.g. `sponza/Sponza.gltf`).
    #[serde(default)]
    pub gltf_scene_path: Option<String>,
    /// Optional rigged character `.vrm` / `.glb` placed inside the scene (outlined independently!).
    #[serde(default)]
    pub character_gltf_path: Option<String>,
    #[serde(default)]
    pub character_position: Vec3,
    #[serde(default)]
    pub character_yaw_deg: f32,
    pub clear_color_linear: [f32; 4],
    pub sky_ambient: [f32; 3],
    pub ground_ambient: [f32; 3],
    pub animate_scene: bool,
    #[serde(default)]
    pub debug_view: DebugViewMode,
    #[serde(default)]
    pub environment: EnvironmentConfig,
    #[serde(default)]
    pub post_process: PostProcessConfig,
    #[serde(default)]
    pub style: StyleConfig,
    #[serde(default)]
    pub pose: PoseConfig,
    #[serde(default)]
    pub point_lights: Vec<PointLight>,
    pub sun: DirectionalLight,
    pub camera: Camera,
    pub objects: Vec<SceneObject>,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self::preset_genshin_teyvat()
    }
}

fn default_demo_character_path() -> String {
    let klee = Path::new(r"D:\MODELS\Klee.vrm");
    if klee.exists() {
        String::from(r"D:\MODELS\Klee.vrm")
    } else {
        String::from("character/anime_sample.vrm")
    }
}

fn default_endfield_character_path() -> String {
    let claude = Path::new(r"D:\MODELS\Claude\Claude.pmx");
    if claude.exists() {
        String::from(r"D:\MODELS\Claude\Claude.pmx")
    } else {
        default_demo_character_path()
    }
}

impl SceneConfig {
    /// Lightweight Stylized **Genshin Impact — Mondstadt / Teyvat Ruins Plaza** Diorama!
    /// Loads in < 0.3s in Release (no heavy Sponza textures), featuring a sunlit meadow,
    /// ivory-and-gold stone dais, ruins pillars, pine trees, and a hovering Anemo Teleport Waypoint!
    pub fn preset_genshin_teyvat() -> Self {
        let mut style = StyleConfig::default();
        style.apply_preset(ShadingStyle::GenshinToon);
        Self {
            name: String::from("Genshin Style - Teyvat Ruins Plaza"),
            gltf_scene_path: None,
            character_gltf_path: Some(default_demo_character_path()),
            character_position: Vec3::new(0.0, 0.255, 0.0),
            character_yaw_deg: 0.0,
            clear_color_linear: [0.22, 0.48, 0.88, 1.0],
            sky_ambient: [0.45, 0.68, 0.96],
            ground_ambient: [0.16, 0.28, 0.14],
            animate_scene: true,
            debug_view: DebugViewMode::LitPbr,
            environment: EnvironmentConfig {
                preset: EnvironmentPreset::RoyalEsplanade,
                intensity: 0.85,
                rotation_deg: 40.0,
                skybox_blur: 0.12,
                show_skybox: true,
                ssao_enabled: true,
                ssao_radius: 0.38,
                ssao_strength: 1.15,
                specular_aa: 0.70,
            },
            post_process: PostProcessConfig {
                frustum_culling: true,
                bloom_enabled: true,
                bloom_threshold: 1.65,
                bloom_intensity: 0.20,
                exposure: 1.02,
                point_light_scale: 1.0,
                rt_shadows: true,
                path_tracing: false,
                pt_max_bounces: 4,
                vignette: 0.10,
                dof_strength: 0.0,
                msaa_4x: true,
                render_scale: 1.0,
            },
            style,
            pose: PoseConfig {
                preset: crate::scene::skinning::CharacterPose::RelaxedStand,
                ..PoseConfig::default()
            },
            point_lights: vec![
                PointLight {
                    name: String::from("Anemo Waypoint Glow"),
                    position: Vec3::new(-1.85, 1.45, -1.65),
                    color: [0.36, 0.90, 1.0],
                    intensity: 4.2,
                    radius: 7.0,
                    flicker: false,
                    enabled: true,
                },
                PointLight {
                    name: String::from("Teyvat Soft Sky Fill"),
                    position: Vec3::new(2.25, 2.10, 1.85),
                    color: [1.0, 0.96, 0.90],
                    intensity: 2.4,
                    radius: 9.5,
                    flicker: false,
                    enabled: true,
                },
            ],
            sun: DirectionalLight {
                azimuth_deg: 32.0,
                elevation_deg: 38.0,
                color: [1.0, 0.96, 0.89],
                intensity: 2.45,
                cast_shadows: true,
                shadow_softness: 1.8,
                shadow_extent: 9.0,
            },
            camera: Camera::from_eye_and_target(
                Vec3::new(0.35, 1.05, 2.35),
                Vec3::new(0.24, 0.85, -0.15),
                42.0,
                false,
            ),
            objects: diorama::build_genshin_teyvat_objects(),
        }
    }

    /// Lightweight Stylized **Arknights: Endfield — Talos-II Industrial Tactical Helipad** Diorama!
    /// Slate concrete deck, Endfield fluorescent yellow `#F5D800` protocol trim, gunmetal gantry pylons,
    /// glowing industrial beacon strips, tactical cargo crates, and an amber Originium crystal!
    pub fn preset_endfield_talos() -> Self {
        let mut style = StyleConfig::default();
        style.apply_preset(ShadingStyle::EndfieldStylized);
        Self {
            name: String::from("Endfield Style - Talos-II Tactical Helipad"),
            gltf_scene_path: None,
            character_gltf_path: Some(default_endfield_character_path()),
            character_position: Vec3::new(0.0, 0.178, 0.0),
            character_yaw_deg: 0.0,
            clear_color_linear: [0.045, 0.058, 0.082, 1.0],
            sky_ambient: [0.18, 0.26, 0.38],
            ground_ambient: [0.06, 0.07, 0.09],
            animate_scene: true,
            debug_view: DebugViewMode::LitPbr,
            environment: EnvironmentConfig {
                preset: EnvironmentPreset::VeniceSunset,
                intensity: 0.72,
                rotation_deg: 115.0,
                skybox_blur: 0.25,
                show_skybox: true,
                ssao_enabled: true,
                ssao_radius: 0.45,
                ssao_strength: 1.35,
                specular_aa: 0.85,
            },
            post_process: PostProcessConfig {
                frustum_culling: true,
                bloom_enabled: true,
                bloom_threshold: 1.15,
                bloom_intensity: 0.42,
                exposure: 1.05,
                point_light_scale: 1.0,
                rt_shadows: true,
                path_tracing: false,
                pt_max_bounces: 4,
                vignette: 0.34,
                dof_strength: 0.36,
                msaa_4x: true,
                render_scale: 1.0,
            },
            style,
            pose: PoseConfig {
                preset: crate::scene::skinning::CharacterPose::HeroicIdle,
                ..PoseConfig::default()
            },
            point_lights: vec![
                PointLight {
                    name: String::from("Originium Amber Core"),
                    position: Vec3::new(1.75, 1.15, -1.75),
                    color: [1.0, 0.58, 0.12],
                    intensity: 12.0,
                    radius: 8.0,
                    flicker: true,
                    enabled: true,
                },
                PointLight {
                    name: String::from("Protocol Cyan Rim"),
                    position: Vec3::new(-1.8, 2.4, -2.0),
                    color: [0.22, 0.82, 1.0],
                    intensity: 9.0,
                    radius: 8.5,
                    flicker: false,
                    enabled: true,
                },
            ],
            sun: DirectionalLight {
                azimuth_deg: -42.0,
                elevation_deg: 32.0,
                color: [1.0, 0.84, 0.68],
                intensity: 3.1,
                cast_shadows: true,
                shadow_softness: 1.5,
                shadow_extent: 9.0,
            },
            camera: Camera::from_eye_and_target(
                Vec3::new(0.42, 1.32, 2.95),
                Vec3::new(0.30, 1.08, -0.15),
                42.0,
                false,
            ),
            objects: diorama::build_endfield_talos_objects(),
        }
    }

    /// Genshin Impact Sunlit European Courtyard: VRM anime character standing inside the sunlit Sponza
    /// colonnade with delicate `0.72px` colored lineart (character-only), bright cel shading, & Bokeh DoF!
    pub fn preset_genshin_courtyard() -> Self {
        let mut cfg = Self::preset_sponza_atrium();
        cfg.name = String::from("Genshin Style - Sunlit Courtyard Showcase");
        cfg.character_gltf_path = Some(default_demo_character_path());
        cfg.character_position = Vec3::new(-4.8, 0.0, 0.0);
        cfg.character_yaw_deg = -90.0;
        cfg.style.apply_preset(ShadingStyle::GenshinToon);
        cfg.pose.preset = crate::scene::skinning::CharacterPose::RelaxedStand;
        cfg.environment.preset = EnvironmentPreset::RoyalEsplanade;
        cfg.environment.intensity = 1.05;
        cfg.environment.skybox_blur = 0.08;
        cfg.sun.azimuth_deg = 32.0;
        cfg.sun.elevation_deg = 58.0;
        cfg.sun.intensity = 3.6;
        cfg.post_process.bloom_threshold = 1.45;
        cfg.post_process.bloom_intensity = 0.22;
        cfg.post_process.vignette = 0.18;
        cfg.post_process.dof_strength = 0.35;
        cfg.post_process.point_light_scale = 0.35;
        cfg.camera = Camera::from_eye_and_target(
            Vec3::new(-7.45, 1.15, 0.38),
            Vec3::new(-4.80, 0.98, -0.22),
            44.0,
            false,
        );
        cfg.objects.clear();
        cfg
    }

    /// Arknights: Endfield Dusk Outpost: Operator-posed character inside dusk fire-lit Sponza with
    /// semi-realistic stylized PBR, flickering warm braziers, cool silhouette rim light & Bokeh DoF!
    pub fn preset_endfield_outpost() -> Self {
        let mut cfg = Self::preset_sponza_torchlight();
        cfg.name = String::from("Endfield Style - Dusk Outpost Showcase");
        cfg.character_gltf_path = Some(default_demo_character_path());
        cfg.character_position = Vec3::new(-4.8, 0.0, 0.0);
        cfg.character_yaw_deg = -90.0;
        cfg.style.apply_preset(ShadingStyle::EndfieldStylized);
        cfg.pose.preset = crate::scene::skinning::CharacterPose::HeroicIdle;
        cfg.post_process.bloom_threshold = 1.25;
        cfg.post_process.bloom_intensity = 0.34;
        cfg.post_process.vignette = 0.38;
        cfg.post_process.dof_strength = 0.42;
        cfg.camera = Camera::from_eye_and_target(
            Vec3::new(-7.45, 1.15, 0.38),
            Vec3::new(-4.80, 0.98, -0.22),
            44.0,
            false,
        );
        cfg.objects.clear();
        cfg
    }

    /// Pure Studio Anime Character Showcase (clean photography stage).
    pub fn preset_anime_character() -> Self {
        let mut style = StyleConfig::default();
        style.apply_preset(ShadingStyle::GenshinToon);
        Self {
            name: String::from("M10 - Anime Character Studio (Genshin / Endfield / PBR)"),
            gltf_scene_path: None,
            character_gltf_path: Some(default_demo_character_path()),
            character_position: Vec3::ZERO,
            character_yaw_deg: 0.0,
            clear_color_linear: [0.030, 0.038, 0.062, 1.0],
            sky_ambient: [0.22, 0.28, 0.45],
            ground_ambient: [0.08, 0.09, 0.12],
            animate_scene: true,
            debug_view: DebugViewMode::LitPbr,
            environment: EnvironmentConfig {
                preset: EnvironmentPreset::StudioSoftboxes,
                intensity: 1.0,
                rotation_deg: 20.0,
                skybox_blur: 0.65,
                show_skybox: false,
                ssao_enabled: true,
                ssao_radius: 0.28,
                ssao_strength: 1.15,
                specular_aa: 0.65,
            },
            post_process: PostProcessConfig {
                frustum_culling: true,
                bloom_enabled: true,
                bloom_threshold: 1.25,
                bloom_intensity: 0.24,
                exposure: 1.05,
                point_light_scale: 1.0,
                rt_shadows: true,
                path_tracing: false,
                pt_max_bounces: 4,
                vignette: 0.30,
                dof_strength: 0.25,
                msaa_4x: true,
                render_scale: 1.0,
            },
            style,
            pose: PoseConfig::default(),
            point_lights: vec![PointLight {
                name: String::from("Studio Back Rim"),
                position: Vec3::new(-1.4, 1.85, -1.6),
                color: [0.75, 0.88, 1.0],
                intensity: 6.5,
                radius: 7.0,
                flicker: false,
                enabled: true,
            }],
            sun: DirectionalLight {
                azimuth_deg: 32.0,
                elevation_deg: 34.0,
                color: [1.0, 0.96, 0.92],
                intensity: 2.8,
                cast_shadows: true,
                shadow_softness: 1.5,
                shadow_extent: 4.0,
            },
            camera: Camera::from_eye_and_target(
                Vec3::new(0.45, 1.05, 2.75),
                Vec3::new(0.28, 0.90, 0.0),
                38.0,
                false,
            ),
            objects: vec![SceneObject {
                name: String::from("Anodized Studio Stage"),
                primitive: PrimitiveKind::Plane,
                position: Vec3::ZERO,
                rotation_deg: Vec3::ZERO,
                scale: Vec3::ONE,
                base_color: [0.055, 0.065, 0.088],
                metallic: 0.25,
                roughness: 0.36,
                clearcoat: 0.0,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: true,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            }],
        }
    }

    /// M8 Architectural Showcase: Crytek Sponza Atrium + Frustum Culling + 4 Flickering Fire Braziers + HDR Bloom!
    pub fn preset_sponza_atrium() -> Self {
        Self {
            name: String::from("M8 - Crytek Sponza Atrium (HDR Bloom + Point Lights + Culling)"),
            gltf_scene_path: Some(String::from("sponza/Sponza.gltf")),
            character_gltf_path: None,
            character_position: Vec3::ZERO,
            character_yaw_deg: 0.0,
            clear_color_linear: [0.018, 0.024, 0.038, 1.0],
            sky_ambient: [0.17, 0.25, 0.42],
            ground_ambient: [0.05, 0.06, 0.09],
            animate_scene: true,
            debug_view: DebugViewMode::LitPbr,
            environment: EnvironmentConfig {
                preset: EnvironmentPreset::RoyalEsplanade,
                intensity: 1.0,
                rotation_deg: 25.0,
                skybox_blur: 0.04,
                show_skybox: true,
                ssao_enabled: true,
                ssao_radius: 0.65,
                ssao_strength: 1.45,
                specular_aa: 0.85,
            },
            post_process: PostProcessConfig::default(),
            style: StyleConfig::default(),
            pose: PoseConfig::default(),
            point_lights: vec![
                PointLight {
                    name: String::from("Brazier NW"),
                    position: Vec3::new(-6.2, 1.85, -1.78),
                    color: [1.0, 0.46, 0.14],
                    intensity: 16.0,
                    radius: 8.5,
                    flicker: true,
                    enabled: true,
                },
                PointLight {
                    name: String::from("Brazier SW"),
                    position: Vec3::new(-6.2, 1.85, 1.78),
                    color: [1.0, 0.44, 0.12],
                    intensity: 16.0,
                    radius: 8.5,
                    flicker: true,
                    enabled: true,
                },
                PointLight {
                    name: String::from("Brazier NE"),
                    position: Vec3::new(4.9, 1.85, -1.78),
                    color: [1.0, 0.48, 0.15],
                    intensity: 16.0,
                    radius: 8.5,
                    flicker: true,
                    enabled: true,
                },
                PointLight {
                    name: String::from("Brazier SE"),
                    position: Vec3::new(4.9, 1.85, 1.78),
                    color: [1.0, 0.45, 0.13],
                    intensity: 16.0,
                    radius: 8.5,
                    flicker: true,
                    enabled: true,
                },
            ],
            sun: DirectionalLight {
                azimuth_deg: 26.0,
                elevation_deg: 64.0,
                color: [1.0, 0.94, 0.84],
                intensity: 4.6,
                cast_shadows: true,
                shadow_softness: 1.35,
                shadow_extent: 17.5,
            },
            camera: Camera::from_eye_and_target(
                Vec3::new(-9.0, 2.25, 0.35),
                Vec3::new(1.5, 2.65, -0.25),
                56.0,
                true,
            ),
            objects: vec![SceneObject {
                name: String::from("Courtyard Gold Bunny"),
                primitive: PrimitiveKind::StanfordBunny,
                position: Vec3::new(-1.8, 0.0, 0.0),
                rotation_deg: Vec3::new(0.0, -75.0, 0.0),
                scale: Vec3::splat(0.95),
                base_color: [1.00, 0.76, 0.33],
                metallic: 1.0,
                roughness: 0.22,
                clearcoat: 0.0,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 14.0,
                visible: true,
            }],
        }
    }

    /// Dramatic Dusk / Torchlight Sponza Atrium highlighting flickering firelight & HDR Bloom!
    pub fn preset_sponza_torchlight() -> Self {
        let mut cfg = Self::preset_sponza_atrium();
        cfg.name = String::from("Sponza Dusk & Torchlight Braziers");
        cfg.environment.preset = EnvironmentPreset::VeniceSunset;
        cfg.environment.intensity = 0.42;
        cfg.sun.intensity = 1.4;
        cfg.sun.elevation_deg = 28.0;
        cfg.sun.color = [1.0, 0.65, 0.38];
        cfg.post_process.bloom_threshold = 0.95;
        cfg.post_process.bloom_intensity = 0.45;
        cfg.post_process.point_light_scale = 1.8;
        for pl in &mut cfg.point_lights {
            pl.intensity = 22.0;
            pl.radius = 11.0;
        }
        cfg
    }

    /// Studio Showcase: Glazed Celadon Porcelain Stanford Bunny + 24K Gold Utah Teapot + Mirror Chrome Sphere!
    pub fn preset_cg_hall_of_fame() -> Self {
        Self {
            name: String::from("M6 - SSAO, Specular Occlusion & Clearcoat Studio"),
            gltf_scene_path: None,
            character_gltf_path: None,
            character_position: Vec3::ZERO,
            character_yaw_deg: 0.0,
            clear_color_linear: [0.018, 0.024, 0.038, 1.0],
            sky_ambient: [0.17, 0.25, 0.42],
            ground_ambient: [0.05, 0.06, 0.09],
            animate_scene: true,
            debug_view: DebugViewMode::LitPbr,
            environment: EnvironmentConfig::default(),
            post_process: PostProcessConfig::default(),
            style: StyleConfig::default(),
            pose: PoseConfig::default(),
            point_lights: Vec::new(),
            sun: DirectionalLight {
                azimuth_deg: 42.0,
                elevation_deg: 42.0,
                color: [1.0, 0.96, 0.90],
                intensity: 2.2,
                cast_shadows: true,
                shadow_softness: 1.8,
                shadow_extent: 5.6,
            },
            camera: Camera::default(),
            objects: vec![
                SceneObject {
                    name: String::from("Anodized Studio Stage"),
                    primitive: PrimitiveKind::Plane,
                    position: Vec3::ZERO,
                    rotation_deg: Vec3::ZERO,
                    scale: Vec3::ONE,
                    base_color: [0.050, 0.058, 0.075],
                    metallic: 0.25,
                    roughness: 0.38,
                    clearcoat: 0.0,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: true,
                    auto_rotate_deg_per_sec: 0.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("Celadon Glazed Bunny"),
                    primitive: PrimitiveKind::StanfordBunny,
                    position: Vec3::new(-0.20, 0.0, 0.15),
                    rotation_deg: Vec3::new(0.0, 22.0, 0.0),
                    scale: Vec3::splat(1.12),
                    // Rich celadon jade ceramic body + 100% glossy clearcoat glaze layer on top!
                    base_color: [0.30, 0.54, 0.44],
                    metallic: 0.0,
                    roughness: 0.45,
                    clearcoat: 1.0,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: false,
                    auto_rotate_deg_per_sec: 16.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("24K Gold Utah Teapot"),
                    primitive: PrimitiveKind::UtahTeapot,
                    position: Vec3::new(-2.40, 0.0, 0.55),
                    rotation_deg: Vec3::new(0.0, 24.0, 0.0),
                    scale: Vec3::splat(1.10),
                    // Smooth Bezier teapot shines as 24K Satin-Polished Gold!
                    base_color: [1.00, 0.76, 0.33],
                    metallic: 1.0,
                    roughness: 0.14,
                    clearcoat: 0.0,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: false,
                    auto_rotate_deg_per_sec: -14.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("Satin Gold Bunny"),
                    primitive: PrimitiveKind::StanfordBunny,
                    position: Vec3::new(1.35, 0.0, -0.45),
                    rotation_deg: Vec3::new(0.0, -26.0, 0.0),
                    scale: Vec3::splat(0.94),
                    // Solid cast satin gold (`roughness = 0.26` + SSAO + Specular AA!)
                    base_color: [0.98, 0.74, 0.34],
                    metallic: 1.0,
                    roughness: 0.26,
                    clearcoat: 0.0,
                    emissive: 0.0,
                    pattern: SurfacePattern::Solid,
                    is_ground_grid: false,
                    auto_rotate_deg_per_sec: -12.0,
                    visible: true,
                },
                SceneObject {
                    name: String::from("Mirror Chrome Probe"),
                    primitive: PrimitiveKind::Sphere,
                    position: Vec3::new(1.30, 0.52, 1.10),
                    rotation_deg: Vec3::ZERO,
                    scale: Vec3::splat(0.80),
                    base_color: [0.92, 0.93, 0.95],
                    metallic: 1.0,
                    roughness: 0.04,
                    clearcoat: 0.0,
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
        cfg.environment.preset = EnvironmentPreset::RoyalEsplanade;
        cfg.environment.skybox_blur = 0.30;
        cfg.objects = vec![
            cfg.objects[0].clone(),
            SceneObject {
                name: String::from("Satin Bronze Armadillo"),
                primitive: PrimitiveKind::Armadillo,
                position: Vec3::new(-0.15, 0.0, 0.0),
                rotation_deg: Vec3::new(0.0, 165.0, 0.0),
                scale: Vec3::splat(1.12),
                base_color: [0.92, 0.70, 0.36],
                metallic: 1.0,
                roughness: 0.28,
                clearcoat: 0.0,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 18.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Glazed Spot Cow"),
                primitive: PrimitiveKind::SpotCow,
                position: Vec3::new(-2.05, 0.0, 0.45),
                rotation_deg: Vec3::new(0.0, 145.0, 0.0),
                scale: Vec3::ONE,
                base_color: [0.92, 0.42, 0.48],
                metallic: 0.0,
                roughness: 0.32,
                clearcoat: 0.85,
                emissive: 0.0,
                pattern: SurfacePattern::Checkerboard,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            },
            SceneObject {
                name: String::from("Carved Marble Bunny"),
                primitive: PrimitiveKind::StanfordBunny,
                position: Vec3::new(1.85, 0.0, -0.15),
                rotation_deg: Vec3::new(0.0, -25.0, 0.0),
                scale: Vec3::splat(0.95),
                base_color: [0.92, 0.90, 0.86],
                metallic: 0.0,
                roughness: 0.22,
                clearcoat: 0.75,
                emissive: 0.0,
                pattern: SurfacePattern::Marble,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            },
        ];
        cfg
    }

    pub fn preset_pbr_metal_roughness_spheres() -> Self {
        let mut cfg = Self::preset_cg_hall_of_fame();
        cfg.name = String::from("PBR Metal Roughness Calibration Rack");
        cfg.environment.preset = EnvironmentPreset::StudioSoftboxes;
        cfg.environment.skybox_blur = 0.22;
        let mut objs = vec![cfg.objects[0].clone()];
        for i in 0..5 {
            let rough = 0.05 + (i as f32) * 0.22;
            let x = -2.4 + (i as f32) * 1.2;
            objs.push(SceneObject {
                name: format!("Gold Sphere (Rough {:.2})", rough),
                primitive: PrimitiveKind::Sphere,
                position: Vec3::new(x, 0.65, 0.55),
                rotation_deg: Vec3::ZERO,
                scale: Vec3::splat(0.78),
                base_color: [1.00, 0.76, 0.33],
                metallic: 1.0,
                roughness: rough,
                clearcoat: 0.0,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            });
            objs.push(SceneObject {
                name: format!("Chrome Sphere (Rough {:.2})", rough),
                primitive: PrimitiveKind::Sphere,
                position: Vec3::new(x, 0.65, -0.85),
                rotation_deg: Vec3::ZERO,
                scale: Vec3::splat(0.78),
                base_color: [0.92, 0.93, 0.95],
                metallic: 1.0,
                roughness: rough,
                clearcoat: 0.0,
                emissive: 0.0,
                pattern: SurfacePattern::Solid,
                is_ground_grid: false,
                auto_rotate_deg_per_sec: 0.0,
                visible: true,
            });
        }
        cfg.objects = objs;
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

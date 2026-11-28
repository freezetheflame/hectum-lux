use std::path::{Path, PathBuf};

use egui::{Align2, Color32, CornerRadius, FontId, Frame, Margin, RichText, Stroke, Vec2};
use glam::Vec3;

use crate::scene::mesh::PrimitiveKind;
use crate::scene::skinning::{CharacterPose, PoseConfig};
use crate::scene::{
    DebugViewMode, EnvironmentPreset, SceneConfig, SceneObject, ShadingStyle, SurfacePattern,
};

/// Configures a sleek dark obsidian-glass studio theme inspired by Blender 4 / Linear / Raycast.
pub fn install_modern_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.window_margin = Margin::same(12);
    style.spacing.button_padding = Vec2::new(8.0, 5.0);
    style.spacing.slider_width = 132.0;

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(15, 19, 28, 228);
    visuals.panel_fill = Color32::from_rgba_unmultiplied(15, 19, 28, 228);
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_stroke =
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(120, 155, 225, 42));

    visuals.widgets.noninteractive.bg_fill = Color32::from_rgba_unmultiplied(24, 30, 44, 210);
    visuals.widgets.noninteractive.fg_stroke =
        Stroke::new(1.0_f32, Color32::from_rgb(212, 220, 236));
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(30, 38, 56, 230);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(220, 228, 242));
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(46, 62, 92);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(88, 156, 255));
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = Color32::from_rgb(56, 128, 246);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 128, 246, 115);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(112, 178, 255));

    style.visuals = visuals;
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style.clone());
    ctx.set_style_of(egui::Theme::Light, style);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StudioTab {
    Style,
    Model,
    Light,
    Camera,
    Scene,
}

impl StudioTab {
    const ALL: [Self; 5] = [
        Self::Style,
        Self::Model,
        Self::Light,
        Self::Camera,
        Self::Scene,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Style => "Style",
            Self::Model => "Model",
            Self::Light => "Light",
            Self::Camera => "Camera",
            Self::Scene => "Scene",
        }
    }
}

pub struct HudState {
    pub show_ui: bool,
    pub selected_object: usize,
    pub smoothed_dt_ms: f32,
    pub status_toast: Option<(String, f32)>,
    active_tab: StudioTab,
    pending_photo_capture: bool,
    photo_counter: u32,
}

impl HudState {
    pub fn new(show_ui: bool) -> Self {
        Self {
            show_ui,
            selected_object: 1,
            smoothed_dt_ms: 6.9,
            status_toast: None,
            active_tab: StudioTab::Style,
            pending_photo_capture: false,
            photo_counter: 0,
        }
    }

    pub fn take_photo_capture_path(&mut self) -> Option<PathBuf> {
        if self.pending_photo_capture {
            self.pending_photo_capture = false;
            self.photo_counter += 1;
            Some(PathBuf::from(format!(
                "artifacts/studio_photo_{:03}.png",
                self.photo_counter
            )))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        scene: &mut SceneConfig,
        gpu_name: &str,
        _resolution: (u32, u32),
        total_triangles: u32,
        cull_stats: Option<(u32, u32)>,
        pt_samples: u32,
        has_skeleton: bool,
        dt_sec: f32,
    ) {
        let dt_ms = (dt_sec * 1000.0).clamp(0.1, 250.0);
        self.smoothed_dt_ms = self.smoothed_dt_ms * 0.90 + dt_ms * 0.10;
        let fps = 1000.0 / self.smoothed_dt_ms.max(0.1);

        if let Some((_, ref mut ttl)) = self.status_toast {
            *ttl -= dt_sec;
            if *ttl <= 0.0 {
                self.status_toast = None;
            }
        }

        let short_gpu = gpu_name
            .strip_prefix("NVIDIA GeForce ")
            .unwrap_or(gpu_name);

        // 1. Top-Left Floating Telemetry Pill
        egui::Area::new(egui::Id::new("top_telemetry_bar"))
            .anchor(Align2::LEFT_TOP, Vec2::new(12.0, 12.0))
            .show(ctx, |ui| {
                Frame::window(ui.style())
                    .inner_margin(Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("VULKAN 1.3")
                                    .font(FontId::proportional(12.0))
                                    .strong()
                                    .color(Color32::from_rgb(96, 172, 255)),
                            );
                            ui.separator();
                            ui.label(
                                RichText::new(short_gpu)
                                    .font(FontId::proportional(12.0))
                                    .color(Color32::from_rgb(225, 232, 245)),
                            );
                            ui.separator();
                            ui.label(
                                RichText::new(format!("{fps:4.0} FPS"))
                                    .font(FontId::monospace(11.5))
                                    .color(Color32::from_rgb(112, 232, 168)),
                            );
                            ui.separator();
                            let mesh_info = if scene.post_process.path_tracing {
                                format!("PT: {pt_samples} spp")
                            } else {
                                match cull_stats {
                                    Some((vis, tot)) => format!(
                                        "{:.1}k · {vis}/{tot}",
                                        total_triangles as f32 / 1000.0
                                    ),
                                    None => format!("{:.1}k tris", total_triangles as f32 / 1000.0),
                                }
                            };
                            ui.label(
                                RichText::new(mesh_info)
                                    .font(FontId::monospace(11.5))
                                    .color(if scene.post_process.path_tracing {
                                        Color32::from_rgb(255, 198, 92)
                                    } else {
                                        Color32::from_rgb(168, 180, 204)
                                    }),
                            );
                            ui.separator();
                            let style_label =
                                format!("Style: {}", scene.style.shading_style.short_label());
                            if ui.small_button(style_label).clicked() {
                                let next = match scene.style.shading_style {
                                    ShadingStyle::RealisticPbr => ShadingStyle::EndfieldStylized,
                                    ShadingStyle::EndfieldStylized => ShadingStyle::GenshinToon,
                                    ShadingStyle::GenshinToon => ShadingStyle::RealisticPbr,
                                };
                                scene.style.apply_preset(next);
                            }
                            let pt_btn_text = if scene.post_process.path_tracing {
                                RichText::new("PT: ON")
                                    .color(Color32::from_rgb(255, 206, 102))
                                    .strong()
                            } else {
                                RichText::new("Path Trace")
                            };
                            if ui.small_button(pt_btn_text).clicked() {
                                scene.post_process.path_tracing = !scene.post_process.path_tracing;
                            }
                            if ui
                                .small_button(if scene.camera.fps_mode { "FPS" } else { "Orbit" })
                                .clicked()
                            {
                                scene.camera.fps_mode = !scene.camera.fps_mode;
                            }
                            if ui
                                .small_button(if scene.animate_scene { "Pause" } else { "Play" })
                                .clicked()
                            {
                                scene.animate_scene = !scene.animate_scene;
                            }
                            if ui.small_button("Tab: UI").clicked() {
                                self.show_ui = !self.show_ui;
                            }
                        });
                    });
            });

        // 2. Bottom Controls Hint Pill
        egui::Area::new(egui::Id::new("bottom_controls_bar"))
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -14.0))
            .show(ctx, |ui| {
                Frame::window(ui.style())
                    .fill(Color32::from_rgba_unmultiplied(13, 17, 25, 205))
                    .inner_margin(Margin::symmetric(14, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let controls_hint = if scene.camera.fps_mode {
                                "LMB Drag: Free-Look   ·   WASD + Q/E: Walk/Fly   ·   R: Reset   ·   Tab: UI"
                            } else {
                                "LMB Drag: Orbit   ·   RMB/MMB Drag: Pan   ·   Scroll: Zoom   ·   WASD: Move   ·   R: Reset   ·   Tab: UI"
                            };
                            ui.label(
                                RichText::new(controls_hint)
                                    .font(FontId::proportional(12.0))
                                    .color(Color32::from_rgb(182, 194, 218)),
                            );
                            if let Some((ref msg, _)) = self.status_toast {
                                ui.separator();
                                ui.label(
                                    RichText::new(msg)
                                        .font(FontId::proportional(12.0))
                                        .strong()
                                        .color(Color32::from_rgb(108, 236, 164)),
                                );
                            }
                        });
                    });
            });

        if !self.show_ui {
            return;
        }

        // 3. Compact 5-Tab Studio Menu (Zero endless scrolling!)
        let max_menu_h = (ctx.screen_rect().height() - 115.0).max(200.0);
        egui::Window::new(
            RichText::new("Studio Menu")
                .font(FontId::proportional(14.0))
                .strong()
                .color(Color32::from_rgb(232, 238, 250)),
        )
        .anchor(Align2::RIGHT_TOP, Vec2::new(-12.0, 12.0))
        .default_width(304.0)
        .resizable(false)
        .collapsible(true)
        .show(ctx, |ui| {
            // Horizontal Segmented Tab Bar
            ui.horizontal(|ui| {
                for tab in StudioTab::ALL {
                    let active = self.active_tab == tab;
                    let text = if active {
                        RichText::new(tab.label()).strong()
                    } else {
                        RichText::new(tab.label())
                    };
                    if ui.selectable_label(active, text).clicked() {
                        self.active_tab = tab;
                    }
                }
            });
            ui.separator();

            egui::ScrollArea::vertical()
                .max_height(max_menu_h)
                .auto_shrink([false, true])
                .show(ui, |ui| match self.active_tab {
                    StudioTab::Style => self.draw_style_tab(ui, scene),
                    StudioTab::Model => self.draw_model_tab(ui, scene, has_skeleton),
                    StudioTab::Light => self.draw_light_tab(ui, scene),
                    StudioTab::Camera => self.draw_camera_tab(ui, scene),
                    StudioTab::Scene => self.draw_scene_tab(ui, scene),
                });
        });
    }

    fn draw_style_tab(&mut self, ui: &mut egui::Ui, scene: &mut SceneConfig) {
        section_header(ui, "SHADING STYLE");
        ui.horizontal(|ui| {
            for style in ShadingStyle::ALL {
                let selected = scene.style.shading_style == style;
                if ui.selectable_label(selected, style.label()).clicked() {
                    scene.style.apply_preset(style);
                }
            }
        });

        ui.add_space(6.0);
        section_header(ui, "ANTI-ALIASING & RENDER SCALE");
        egui::Grid::new("aa_grid")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Hardware MSAA");
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(!scene.post_process.msaa_4x, "Off")
                        .clicked()
                    {
                        scene.post_process.msaa_4x = false;
                    }
                    if ui
                        .selectable_label(scene.post_process.msaa_4x, "4x MSAA")
                        .clicked()
                    {
                        scene.post_process.msaa_4x = true;
                    }
                });
                ui.end_row();

                ui.label("Render Scale");
                ui.horizontal(|ui| {
                    for &(scale, label) in &[(1.0_f32, "1.0x"), (1.25, "1.25x"), (1.5, "1.5x")] {
                        let sel = (scene.post_process.render_scale - scale).abs() < 0.05;
                        if ui.selectable_label(sel, label).clicked() {
                            scene.post_process.render_scale = scale;
                        }
                    }
                });
                ui.end_row();
            });

        ui.add_space(6.0);
        section_header(ui, "OUTLINE & TOON SHADING");
        egui::Grid::new("npr_style_grid")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Outline Mode");
                ui.horizontal(|ui| {
                    let is_off = !scene.style.outline_enabled;
                    let is_soft = scene.style.outline_enabled && scene.style.soft_face_outline;
                    let is_classic = scene.style.outline_enabled && !scene.style.soft_face_outline;
                    if ui.selectable_label(is_off, "Off").clicked() {
                        scene.style.outline_enabled = false;
                    }
                    if ui.selectable_label(is_soft, "Soft").clicked() {
                        scene.style.outline_enabled = true;
                        scene.style.soft_face_outline = true;
                    }
                    if ui.selectable_label(is_classic, "Classic").clicked() {
                        scene.style.outline_enabled = true;
                        scene.style.soft_face_outline = false;
                    }
                });
                ui.end_row();

                if scene.style.outline_enabled {
                    ui.label("Line Width");
                    ui.add(
                        egui::Slider::new(&mut scene.style.outline_width_px, 0.3..=2.5)
                            .suffix("px"),
                    );
                    ui.end_row();
                }

                if scene.style.shading_style != ShadingStyle::RealisticPbr {
                    ui.label("Cel Ramp");
                    ui.add(egui::Slider::new(&mut scene.style.toon_threshold, 0.15..=0.80));
                    ui.end_row();

                    ui.label("Ramp Soft");
                    ui.add(egui::Slider::new(&mut scene.style.toon_feather, 0.01..=0.35));
                    ui.end_row();

                    ui.label("Depth-Rim");
                    ui.add(egui::Slider::new(&mut scene.style.rim_strength, 0.0..=1.6));
                    ui.end_row();

                    ui.label("Shadow / Ink");
                    ui.horizontal(|ui| {
                        ui.color_edit_button_rgb(&mut scene.style.shadow_tint);
                        ui.color_edit_button_rgb(&mut scene.style.outline_color);
                    });
                    ui.end_row();
                }
            });
    }

    fn draw_model_tab(&mut self, ui: &mut egui::Ui, scene: &mut SceneConfig, has_skeleton: bool) {
        section_header(ui, "CHARACTER MODEL (VRM / PMX)");
        ui.horizontal_wrapped(|ui| {
            let cur = scene.character_gltf_path.clone().unwrap_or_default();
            if Path::new(r"D:\MODELS\Klee.vrm").exists()
                && ui
                    .selectable_label(cur.contains("Klee.vrm"), "Klee (.vrm)")
                    .clicked()
            {
                scene.character_gltf_path = Some(String::from(r"D:\MODELS\Klee.vrm"));
                self.status_toast = Some((String::from("Loaded Klee.vrm"), 2.5));
            }
            if Path::new(r"D:\MODELS\Claude\Claude.pmx").exists()
                && ui
                    .selectable_label(cur.contains("Claude.pmx"), "Claude (.pmx)")
                    .clicked()
            {
                scene.character_gltf_path = Some(String::from(r"D:\MODELS\Claude\Claude.pmx"));
                self.status_toast = Some((String::from("Loaded Claude.pmx"), 2.5));
            }
            if ui
                .selectable_label(cur.contains("VRM1_Constraint"), "Sample (.vrm)")
                .clicked()
            {
                scene.character_gltf_path = Some(String::from(
                    "characters/VRM1_Constraint_Twist_Sample.vrm",
                ));
                self.status_toast = Some((String::from("Loaded Sample VRM 1.0"), 2.5));
            }
        });

        ui.add_space(6.0);
        section_header(ui, "SKELETAL POSE (LBS SKINNING)");
        if !has_skeleton {
            ui.label(
                RichText::new("No rigged character active in this scene.")
                    .color(Color32::from_rgb(148, 160, 184)),
            );
            return;
        }

        ui.horizontal_wrapped(|ui| {
            for preset in CharacterPose::ALL {
                let selected = scene.pose.preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() {
                    scene.pose.preset = preset;
                }
            }
        });
        ui.add_space(4.0);
        egui::Grid::new("pose_sliders_grid")
            .num_columns(2)
            .spacing([10.0, 5.0])
            .show(ui, |ui| {
                ui.label("Head Turn");
                ui.add(egui::Slider::new(&mut scene.pose.head_yaw_deg, -40.0..=40.0).suffix("°"));
                ui.end_row();

                ui.label("Head Tilt");
                ui.add(egui::Slider::new(&mut scene.pose.head_pitch_deg, -25.0..=25.0).suffix("°"));
                ui.end_row();

                ui.label("Arm Drop");
                ui.add(egui::Slider::new(&mut scene.pose.arm_relax_deg, -30.0..=20.0).suffix("°"));
                ui.end_row();

                ui.label("Torso Twist");
                ui.add(
                    egui::Slider::new(&mut scene.pose.torso_twist_deg, -35.0..=35.0).suffix("°"),
                );
                ui.end_row();

                ui.label("Char Yaw");
                ui.add(egui::Slider::new(&mut scene.character_yaw_deg, -180.0..=180.0).suffix("°"));
                ui.end_row();
            });
        ui.add_space(4.0);
        if ui.button("Reset Pose").clicked() {
            let keep = scene.pose.preset;
            scene.pose = PoseConfig {
                preset: keep,
                ..PoseConfig::default()
            };
        }
    }

    fn draw_light_tab(&mut self, ui: &mut egui::Ui, scene: &mut SceneConfig) {
        section_header(ui, "SUN & DIRECTIONAL LIGHTING");
        egui::Grid::new("sun_grid")
            .num_columns(2)
            .spacing([10.0, 5.0])
            .show(ui, |ui| {
                ui.label("Sun Azimuth");
                ui.add(egui::Slider::new(&mut scene.sun.azimuth_deg, -180.0..=180.0).suffix("°"));
                ui.end_row();

                ui.label("Sun Elevation");
                ui.add(egui::Slider::new(&mut scene.sun.elevation_deg, 5.0..=85.0).suffix("°"));
                ui.end_row();

                ui.label("Sun Intensity");
                ui.add(egui::Slider::new(&mut scene.sun.intensity, 0.0..=8.0));
                ui.end_row();

                ui.label("Shadows");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut scene.sun.cast_shadows, "Cast");
                    ui.add(
                        egui::Slider::new(&mut scene.sun.shadow_softness, 0.0..=3.0)
                            .show_value(true),
                    );
                });
                ui.end_row();

                ui.label("Sky / Sun");
                ui.horizontal(|ui| {
                    ui.color_edit_button_rgb(&mut scene.sky_ambient);
                    ui.color_edit_button_rgb(&mut scene.sun.color);
                });
                ui.end_row();

                ui.label("Point Lights");
                ui.add(egui::Slider::new(&mut scene.post_process.point_light_scale, 0.0..=2.5));
                ui.end_row();
            });

        ui.add_space(6.0);
        section_header(ui, "HDRI ENVIRONMENT & SSAO");
        ui.horizontal_wrapped(|ui| {
            for preset in EnvironmentPreset::ALL {
                let sel = scene.environment.preset == preset;
                if ui.selectable_label(sel, preset.label()).clicked() {
                    scene.environment.preset = preset;
                }
            }
        });
        egui::Grid::new("env_grid")
            .num_columns(2)
            .spacing([10.0, 5.0])
            .show(ui, |ui| {
                ui.label("Env Intensity");
                ui.add(egui::Slider::new(&mut scene.environment.intensity, 0.0..=3.0));
                ui.end_row();

                ui.label("Env Rotate");
                ui.add(
                    egui::Slider::new(&mut scene.environment.rotation_deg, -180.0..=180.0)
                        .suffix("°"),
                );
                ui.end_row();

                ui.label("Skybox");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut scene.environment.show_skybox, "Show");
                    ui.add(egui::Slider::new(&mut scene.environment.skybox_blur, 0.0..=1.0));
                });
                ui.end_row();

                ui.label("SSAO");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut scene.environment.ssao_enabled, "On");
                    ui.add(egui::Slider::new(&mut scene.environment.ssao_strength, 0.0..=3.0));
                });
                ui.end_row();

                ui.label("Specular AA");
                ui.add(egui::Slider::new(&mut scene.environment.specular_aa, 0.0..=2.0));
                ui.end_row();
            });
    }

    fn draw_camera_tab(&mut self, ui: &mut egui::Ui, scene: &mut SceneConfig) {
        section_header(ui, "RTX HARDWARE RAY TRACING");
        ui.horizontal(|ui| {
            ui.checkbox(&mut scene.post_process.rt_shadows, "RT Shadows");
            ui.checkbox(&mut scene.post_process.path_tracing, "Path Tracing");
        });
        if scene.post_process.path_tracing {
            egui::Grid::new("pt_grid")
                .num_columns(2)
                .spacing([10.0, 5.0])
                .show(ui, |ui| {
                    ui.label("Max Bounces");
                    ui.add(egui::Slider::new(&mut scene.post_process.pt_max_bounces, 1..=6));
                    ui.end_row();
                });
        }

        ui.add_space(6.0);
        section_header(ui, "HDR POST-PROCESS & LENS");
        egui::Grid::new("post_grid")
            .num_columns(2)
            .spacing([10.0, 5.0])
            .show(ui, |ui| {
                ui.label("Exposure");
                ui.add(egui::Slider::new(&mut scene.post_process.exposure, 0.3..=2.2));
                ui.end_row();

                ui.label("Bloom");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut scene.post_process.bloom_enabled, "On");
                    ui.add(egui::Slider::new(&mut scene.post_process.bloom_intensity, 0.0..=1.2));
                });
                ui.end_row();

                ui.label("Bloom Thresh");
                ui.add(egui::Slider::new(&mut scene.post_process.bloom_threshold, 0.4..=3.0));
                ui.end_row();

                ui.label("Vignette");
                ui.add(egui::Slider::new(&mut scene.post_process.vignette, 0.0..=1.0));
                ui.end_row();

                ui.label("Bokeh DoF");
                ui.add(egui::Slider::new(&mut scene.post_process.dof_strength, 0.0..=1.0));
                ui.end_row();

                ui.label("Camera FOV");
                ui.add(egui::Slider::new(&mut scene.camera.fov_y_deg, 24.0..=85.0).suffix("°"));
                ui.end_row();

                ui.label("Orbit Dist");
                ui.add(egui::Slider::new(&mut scene.camera.distance, 0.8..=18.0).suffix("m"));
                ui.end_row();
            });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("Save Studio PNG").clicked() {
                self.pending_photo_capture = true;
                self.status_toast = Some((String::from("Capturing clean studio PNG..."), 2.5));
            }
            if ui.button("Reset Camera (R)").clicked() {
                scene.camera.reset();
            }
        });
    }

    fn draw_scene_tab(&mut self, ui: &mut egui::Ui, scene: &mut SceneConfig) {
        section_header(ui, "SCENE PRESETS");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Teyvat Plaza").clicked() {
                *scene = SceneConfig::preset_genshin_teyvat();
                self.selected_object = 0;
                self.status_toast = Some((String::from("Loaded Teyvat Plaza (Genshin)"), 2.5));
            }
            if ui.button("Talos-II Pad").clicked() {
                *scene = SceneConfig::preset_endfield_talos();
                self.selected_object = 0;
                self.status_toast = Some((String::from("Loaded Talos-II Pad (Endfield)"), 2.5));
            }
            if ui.button("Genshin Courtyard").clicked() {
                *scene = SceneConfig::preset_genshin_courtyard();
                self.selected_object = 0;
            }
            if ui.button("Endfield Outpost").clicked() {
                *scene = SceneConfig::preset_endfield_outpost();
                self.selected_object = 0;
            }
            if ui.button("Anime Studio").clicked() {
                *scene = SceneConfig::preset_anime_character();
                self.selected_object = 0;
            }
            if ui.button("Sponza Atrium").clicked() {
                *scene = SceneConfig::preset_sponza_atrium();
                self.selected_object = 0;
            }
            if ui.button("Sponza Torch").clicked() {
                *scene = SceneConfig::preset_sponza_torchlight();
                self.selected_object = 0;
            }
            if ui.button("CG Hall of Fame").clicked() {
                *scene = SceneConfig::preset_cg_hall_of_fame();
                self.selected_object = 1;
            }
            if ui.button("Armadillo").clicked() {
                *scene = SceneConfig::preset_armadillo_and_spot();
                self.selected_object = 1;
            }
            if ui.button("PBR Spheres").clicked() {
                *scene = SceneConfig::preset_pbr_metal_roughness_spheres();
                self.selected_object = 1;
            }
        });

        ui.add_space(6.0);
        section_header(ui, "DEBUG X-RAY & JSON IR");
        ui.horizontal(|ui| {
            for mode in DebugViewMode::ALL {
                let sel = scene.debug_view == mode;
                if ui.selectable_label(sel, mode.label()).clicked() {
                    scene.debug_view = mode;
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Save scene.json").clicked() {
                let path = Path::new("assets/scenes/scene.json");
                match scene.save_to_file(path) {
                    Ok(()) => {
                        self.status_toast = Some((String::from("Saved assets/scenes/scene.json"), 2.5));
                    }
                    Err(e) => {
                        self.status_toast = Some((format!("Save failed: {e}"), 3.5));
                    }
                }
            }
            if ui.button("Load scene.json").clicked() {
                let path = Path::new("assets/scenes/scene.json");
                match SceneConfig::load_from_file(path) {
                    Ok(loaded) => {
                        *scene = loaded;
                        self.selected_object = 0;
                        self.status_toast = Some((String::from("Loaded scene.json"), 2.5));
                    }
                    Err(e) => {
                        self.status_toast = Some((format!("Load failed: {e}"), 3.5));
                    }
                }
            }
        });

        if !scene.objects.is_empty() {
            ui.add_space(6.0);
            section_header(ui, "SCENE OBJECTS");
            self.selected_object = self.selected_object.min(scene.objects.len() - 1);
            egui::ComboBox::from_id_salt("obj_picker")
                .selected_text(&scene.objects[self.selected_object].name)
                .show_ui(ui, |ui| {
                    for (i, obj) in scene.objects.iter().enumerate() {
                        ui.selectable_value(&mut self.selected_object, i, &obj.name);
                    }
                });

            let obj = &mut scene.objects[self.selected_object];
            egui::Grid::new("obj_edit_grid")
                .num_columns(2)
                .spacing([10.0, 5.0])
                .show(ui, |ui| {
                    ui.label("Visible");
                    ui.checkbox(&mut obj.visible, "");
                    ui.end_row();

                    ui.label("Color");
                    ui.color_edit_button_rgb(&mut obj.base_color);
                    ui.end_row();

                    ui.label("Metallic");
                    ui.add(egui::Slider::new(&mut obj.metallic, 0.0..=1.0));
                    ui.end_row();

                    ui.label("Roughness");
                    ui.add(egui::Slider::new(&mut obj.roughness, 0.04..=1.0));
                    ui.end_row();

                    ui.label("Emissive");
                    ui.add(egui::Slider::new(&mut obj.emissive, 0.0..=10.0));
                    ui.end_row();

                    ui.label("Pattern");
                    ui.horizontal(|ui| {
                        for pat in SurfacePattern::ALL {
                            if ui.selectable_label(obj.pattern == pat, pat.label()).clicked() {
                                obj.pattern = pat;
                            }
                        }
                    });
                    ui.end_row();
                });

            ui.horizontal(|ui| {
                if ui.button("+ Add Sphere").clicked() {
                    let n = scene.objects.len();
                    scene.objects.push(SceneObject {
                        name: format!("Sphere #{n}"),
                        primitive: PrimitiveKind::Sphere,
                        position: Vec3::new(0.0, 1.0, 1.0),
                        rotation_deg: Vec3::ZERO,
                        scale: Vec3::splat(0.5),
                        base_color: [0.95, 0.78, 0.35],
                        metallic: 1.0,
                        roughness: 0.15,
                        clearcoat: 0.0,
                        emissive: 0.0,
                        pattern: SurfacePattern::Solid,
                        is_ground_grid: false,
                        auto_rotate_deg_per_sec: 0.0,
                        visible: true,
                    });
                    self.selected_object = scene.objects.len() - 1;
                }
                if scene.objects.len() > 1 && ui.button("Delete").clicked() {
                    scene.objects.remove(self.selected_object);
                    self.selected_object = self.selected_object.min(scene.objects.len() - 1);
                }
            });
        }
    }
}

fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .font(FontId::proportional(11.0))
            .strong()
            .color(Color32::from_rgb(108, 168, 255)),
    );
}

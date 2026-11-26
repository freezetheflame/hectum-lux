use std::path::Path;

use egui::{Align2, Color32, CornerRadius, FontId, Frame, Margin, RichText, Stroke, Vec2};
use glam::Vec3;

use crate::scene::mesh::PrimitiveKind;
use crate::scene::{DebugViewMode, SceneConfig, SceneObject, SurfacePattern};

/// Configures a sleek dark obsidian-glass studio theme inspired by Blender 4 / Linear / Raycast.
pub fn install_modern_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.window_margin = Margin::same(12);
    style.spacing.button_padding = Vec2::new(9.0, 5.0);
    style.spacing.slider_width = 135.0;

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

pub struct HudState {
    pub show_ui: bool,
    pub selected_object: usize,
    pub smoothed_dt_ms: f32,
    pub status_toast: Option<(String, f32)>,
}

impl HudState {
    pub fn new(show_ui: bool) -> Self {
        Self {
            show_ui,
            selected_object: 1, // Select the centerpiece Brushed Gold Torus by default!
            smoothed_dt_ms: 6.9,
            status_toast: None,
        }
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        scene: &mut SceneConfig,
        gpu_name: &str,
        resolution: (u32, u32),
        total_triangles: u32,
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
                                RichText::new(format!(
                                    "{fps:4.0} FPS ({:.1}ms)",
                                    self.smoothed_dt_ms
                                ))
                                .font(FontId::monospace(11.5))
                                .color(Color32::from_rgb(112, 232, 168)),
                            );
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "{}x{} · {} tris",
                                    resolution.0, resolution.1, total_triangles
                                ))
                                .font(FontId::monospace(11.5))
                                .color(Color32::from_rgb(168, 180, 204)),
                            );
                            ui.separator();
                            let anim_label = if scene.animate_scene {
                                "Pause"
                            } else {
                                "Play"
                            };
                            if ui.small_button(anim_label).clicked() {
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
                            ui.label(
                                RichText::new(
                                    "LMB Drag: Orbit   ·   RMB/MMB Drag: Pan   ·   Scroll: Zoom   ·   WASD + Q/E: Move   ·   R: Reset Camera   ·   Tab: UI",
                                )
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

        // 3. Sleek Studio Inspector Window (DPI-adaptive scrollable glass card!)
        let max_inspector_body_h = (ctx.screen_rect().height() - 115.0).max(180.0);
        egui::Window::new(
            RichText::new("Scene Studio Inspector")
                .font(FontId::proportional(14.0))
                .strong()
                .color(Color32::from_rgb(232, 238, 250)),
        )
        .anchor(Align2::RIGHT_TOP, Vec2::new(-12.0, 12.0))
        .default_width(296.0)
        .resizable(false)
        .collapsible(true)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .max_height(max_inspector_body_h)
                .auto_shrink([false, true])
                .show(ui, |ui| {
            // --- Quick Scene Presets & Educational Debug Views ---
            section_header(ui, "SCENE PRESETS & SHADER X-RAY");
            ui.horizontal(|ui| {
                if ui.small_button("Bunny & Teapot").clicked() {
                    *scene = SceneConfig::preset_cg_hall_of_fame();
                    self.selected_object = 1;
                }
                if ui.small_button("Armadillo 100k").clicked() {
                    *scene = SceneConfig::preset_armadillo_and_spot();
                    self.selected_object = 1;
                }
                if ui.small_button("Primitives").clicked() {
                    *scene = SceneConfig::preset_geometric_primitives();
                    self.selected_object = 1;
                }
            });
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("View:")
                        .font(FontId::proportional(11.5))
                        .color(Color32::from_rgb(164, 178, 204)),
                );
                for mode in DebugViewMode::ALL {
                    if ui
                        .selectable_label(scene.debug_view == mode, mode.label())
                        .clicked()
                    {
                        scene.debug_view = mode;
                    }
                }
            });
            ui.add_space(4.0);
            ui.separator();

            // --- Section A: Scene Outliner ---
            section_header(ui, "SCENE OUTLINER");

            if self.selected_object >= scene.objects.len() && !scene.objects.is_empty() {
                self.selected_object = scene.objects.len() - 1;
            }

            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(10, 13, 20, 170))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    for (idx, obj) in scene.objects.iter_mut().enumerate() {
                        let is_selected = idx == self.selected_object;
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut obj.visible, "");
                            let label = format!("{}  [{}]", obj.name, obj.primitive.label());
                            if ui.selectable_label(is_selected, label).clicked() {
                                self.selected_object = idx;
                            }
                        });
                    }
                });

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("+ Add:")
                        .font(FontId::proportional(12.0))
                        .color(Color32::from_rgb(164, 178, 204)),
                );
                for (btn, kind, y_pos, color) in [
                    ("Bunny", PrimitiveKind::StanfordBunny, 0.0, [0.94, 0.89, 0.80]),
                    ("Teapot", PrimitiveKind::UtahTeapot, 0.0, [0.95, 0.52, 0.30]),
                    ("Armadillo", PrimitiveKind::Armadillo, 0.0, [0.92, 0.72, 0.26]),
                    ("Spot", PrimitiveKind::SpotCow, 0.0, [0.92, 0.36, 0.44]),
                    ("Suzanne", PrimitiveKind::Suzanne, 0.2, [0.14, 0.68, 0.92]),
                    ("Sphere", PrimitiveKind::Sphere, 0.65, [0.20, 0.62, 0.98]),
                    ("Torus", PrimitiveKind::Torus, 0.95, [0.96, 0.56, 0.20]),
                ] {
                    if ui.small_button(btn).clicked() {
                        let idx = scene.objects.len();
                        let angle = idx as f32 * 1.35;
                        scene.objects.push(SceneObject {
                            name: format!("{} #{}", kind.label(), idx),
                            primitive: kind,
                            position: Vec3::new(angle.cos() * 2.3, y_pos, angle.sin() * 2.3),
                            rotation_deg: Vec3::ZERO,
                            scale: Vec3::ONE,
                            base_color: color,
                            metallic: 0.25,
                            roughness: 0.20,
                            emissive: 0.0,
                            pattern: SurfacePattern::Solid,
                            is_ground_grid: false,
                            auto_rotate_deg_per_sec: 16.0,
                            visible: true,
                        });
                        self.selected_object = scene.objects.len() - 1;
                    }
                }
            });

            // --- Section B: Object Transform & PBR Material ---
            if self.selected_object < scene.objects.len() {
                let can_delete = !scene.objects[self.selected_object].is_ground_grid
                    && scene.objects.len() > 1;
                ui.add_space(4.0);
                ui.separator();
                ui.horizontal(|ui| {
                    section_header(ui, "OBJECT INSPECTOR");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if can_delete && ui.small_button("Delete").clicked() {
                            scene.objects.remove(self.selected_object);
                            self.selected_object = self.selected_object.saturating_sub(1);
                        }
                    });
                });

                if let Some(obj) = scene.objects.get_mut(self.selected_object) {
                    egui::Grid::new("obj_transform_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Position");
                            vec3_drag(ui, &mut obj.position, 0.04);
                            ui.end_row();

                            ui.label("Rotation");
                            vec3_drag(ui, &mut obj.rotation_deg, 1.0);
                            ui.end_row();

                            ui.label("Scale");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::DragValue::new(&mut obj.scale.x)
                                        .speed(0.03)
                                        .range(0.05..=20.0)
                                        .prefix("X "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut obj.scale.y)
                                        .speed(0.03)
                                        .range(0.05..=20.0)
                                        .prefix("Y "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut obj.scale.z)
                                        .speed(0.03)
                                        .range(0.05..=20.0)
                                        .prefix("Z "),
                                );
                            });
                            ui.end_row();

                            ui.label("Spin (°/s)");
                            ui.add(egui::Slider::new(
                                &mut obj.auto_rotate_deg_per_sec,
                                -120.0..=120.0,
                            ));
                            ui.end_row();

                            ui.label("Base Color");
                            ui.color_edit_button_rgb(&mut obj.base_color);
                            ui.end_row();

                            if !obj.is_ground_grid {
                                ui.label("Pattern");
                                ui.horizontal(|ui| {
                                    for pat in SurfacePattern::ALL {
                                        if ui
                                            .selectable_label(obj.pattern == pat, pat.label())
                                            .clicked()
                                        {
                                            obj.pattern = pat;
                                        }
                                    }
                                });
                                ui.end_row();
                            }

                            ui.label("Metallic");
                            ui.add(egui::Slider::new(&mut obj.metallic, 0.0..=1.0));
                            ui.end_row();

                            ui.label("Roughness");
                            ui.add(egui::Slider::new(&mut obj.roughness, 0.05..=1.0));
                            ui.end_row();

                            ui.label("Emissive");
                            ui.add(egui::Slider::new(&mut obj.emissive, 0.0..=2.0));
                            ui.end_row();
                        });
                }
            }

            // --- Section C: Sun, Sky & Camera ---
            ui.add_space(4.0);
            ui.separator();
            section_header(ui, "LIGHTING & CAMERA");

            egui::Grid::new("env_camera_grid")
                .num_columns(2)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Sun Azimuth");
                    ui.add(egui::Slider::new(&mut scene.sun.azimuth_deg, -180.0..=180.0).suffix("°"));
                    ui.end_row();

                    ui.label("Sun Elevation");
                    ui.add(egui::Slider::new(&mut scene.sun.elevation_deg, 5.0..=88.0).suffix("°"));
                    ui.end_row();

                    ui.label("Sun Intensity");
                    ui.add(egui::Slider::new(&mut scene.sun.intensity, 0.0..=10.0));
                    ui.end_row();

                    ui.label("Shadows");
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut scene.sun.cast_shadows, "Cast");
                        ui.add_enabled(
                            scene.sun.cast_shadows,
                            egui::Slider::new(&mut scene.sun.shadow_softness, 0.0..=3.5)
                                .text("Soft"),
                        );
                    });
                    ui.end_row();

                    ui.label("Sky / Sun");
                    ui.horizontal(|ui| {
                        ui.color_edit_button_rgb(&mut scene.sky_ambient);
                        ui.color_edit_button_rgb(&mut scene.sun.color);
                    });
                    ui.end_row();

                    ui.label("Camera FOV");
                    ui.add(egui::Slider::new(&mut scene.camera.fov_y_deg, 25.0..=90.0).suffix("°"));
                    ui.end_row();

                    ui.label("Orbit Dist");
                    ui.add(egui::Slider::new(&mut scene.camera.distance, 1.2..=30.0).suffix("m"));
                    ui.end_row();
                });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Reset Camera (R)").clicked() {
                    scene.camera.reset();
                }
                if ui.button("Export Scene JSON").clicked() {
                    let out_path = Path::new("artifacts/scene_export.json");
                    match scene.save_to_file(out_path) {
                        Ok(()) => {
                            self.status_toast =
                                Some((String::from("Saved artifacts/scene_export.json"), 3.5));
                        }
                        Err(err) => {
                            self.status_toast = Some((format!("Export failed: {err}"), 4.0));
                        }
                    }
                }
            });
                });
        });
    }
}

fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .font(FontId::proportional(11.0))
            .strong()
            .color(Color32::from_rgb(112, 168, 255)),
    );
}

fn vec3_drag(ui: &mut egui::Ui, v: &mut Vec3, speed: f64) {
    ui.horizontal(|ui| {
        ui.add(egui::DragValue::new(&mut v.x).speed(speed).prefix("X "));
        ui.add(egui::DragValue::new(&mut v.y).speed(speed).prefix("Y "));
        ui.add(egui::DragValue::new(&mut v.z).speed(speed).prefix("Z "));
    });
}

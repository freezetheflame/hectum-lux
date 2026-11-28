use std::collections::HashSet;
use std::time::Instant;

use anyhow::Result;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::cli::CliArgs;
use crate::renderer::{Renderer, UiFramePayload};
use crate::scene::SceneConfig;
use crate::ui_hud::{HudState, install_modern_studio_theme};

/// Bridges OS window events, `egui` Studio HUD, 3D Orbit/Fly camera input, and Vulkan `Renderer`.
///
/// Field order note: `egui_state` and `renderer` are declared BEFORE `window` so all Vulkan and
/// surface handles drop while the Win32 `HWND` (`Window`) is still alive.
pub struct RendererApp {
    args: CliArgs,
    scene: SceneConfig,
    hud: HudState,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    renderer: Option<Renderer>,
    window: Option<Window>,
    start_instant: Instant,
    last_frame_instant: Instant,
    pressed_keys: HashSet<KeyCode>,
    lmb_dragging: bool,
    rmb_or_mmb_dragging: bool,
    last_cursor_pos: Option<PhysicalPosition<f64>>,
    screenshot_captured: bool,
    fatal_error: Option<anyhow::Error>,
}

impl RendererApp {
    pub fn new(args: CliArgs, scene: SceneConfig) -> Self {
        let egui_ctx = egui::Context::default();
        install_modern_studio_theme(&egui_ctx);
        let show_ui = !args.no_ui;

        Self {
            args,
            scene,
            hud: HudState::new(show_ui),
            egui_ctx,
            egui_state: None,
            renderer: None,
            window: None,
            start_instant: Instant::now(),
            last_frame_instant: Instant::now(),
            pressed_keys: HashSet::new(),
            lmb_dragging: false,
            rmb_or_mmb_dragging: false,
            last_cursor_pos: None,
            screenshot_captured: false,
            fatal_error: None,
        }
    }

    pub fn take_error(&mut self) -> Option<anyhow::Error> {
        self.fatal_error.take()
    }

    fn init_window_and_renderer(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let attrs = Window::default_attributes()
            .with_title(format!("my_renderer | {}", self.scene.name))
            .with_inner_size(PhysicalSize::new(self.args.width, self.args.height));

        let window = event_loop.create_window(attrs)?;
        let size = window.inner_size();
        let display_handle = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            Some(winit::window::Theme::Dark),
            Some(4096),
        );
        // Re-apply custom dark studio visuals after `State::new` so OS Light Mode never overrides it!
        install_modern_studio_theme(&self.egui_ctx);

        let renderer = Renderer::new(
            display_handle,
            window_handle,
            size.width.max(1),
            size.height.max(1),
        )?;

        self.egui_state = Some(egui_state);
        self.renderer = Some(renderer);
        self.window = Some(window);
        self.last_frame_instant = Instant::now();
        Ok(())
    }

    fn step_simulation_and_camera(&mut self, dt_sec: f32) {
        if self.scene.animate_scene && !self.scene.post_process.path_tracing {
            for obj in &mut self.scene.objects {
                if obj.auto_rotate_deg_per_sec.abs() > f32::EPSILON {
                    obj.rotation_deg.y =
                        (obj.rotation_deg.y + obj.auto_rotate_deg_per_sec * dt_sec) % 360.0;
                }
            }
        }

        if !self.egui_ctx.wants_keyboard_input() {
            let mut forward = 0.0_f32;
            let mut right = 0.0_f32;
            let mut up = 0.0_f32;

            if self.pressed_keys.contains(&KeyCode::KeyW) {
                forward += 1.0;
            }
            if self.pressed_keys.contains(&KeyCode::KeyS) {
                forward -= 1.0;
            }
            if self.pressed_keys.contains(&KeyCode::KeyD) {
                right += 1.0;
            }
            if self.pressed_keys.contains(&KeyCode::KeyA) {
                right -= 1.0;
            }
            if self.pressed_keys.contains(&KeyCode::KeyE) {
                up += 1.0;
            }
            if self.pressed_keys.contains(&KeyCode::KeyQ) {
                up -= 1.0;
            }

            let sprint = self.pressed_keys.contains(&KeyCode::ShiftLeft)
                || self.pressed_keys.contains(&KeyCode::ShiftRight);

            if forward != 0.0 || right != 0.0 || up != 0.0 {
                self.scene
                    .camera
                    .translate_local(forward, right, up, dt_sec, sprint);
            }
        }
    }
}

impl ApplicationHandler for RendererApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        if let Err(err) = self.init_window_and_renderer(event_loop) {
            self.fatal_error = Some(err);
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if window.id() != window_id {
            return;
        }

        // Let egui inspect the event first; if pointer/keyboard is over UI widgets, don't spin camera!
        let egui_consumed = if let Some(egui_state) = self.egui_state.as_mut() {
            egui_state.on_window_event(window, &event).consumed
        } else {
            false
        };

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key,
                        physical_key,
                        state,
                        repeat,
                        ..
                    },
                ..
            } => {
                if let PhysicalKey::Code(code) = physical_key {
                    match state {
                        ElementState::Pressed => {
                            self.pressed_keys.insert(code);
                        }
                        ElementState::Released => {
                            self.pressed_keys.remove(&code);
                        }
                    }
                }

                if state == ElementState::Pressed && !repeat {
                    if logical_key == Key::Named(NamedKey::Escape) {
                        event_loop.exit();
                        return;
                    }
                    if !self.egui_ctx.wants_keyboard_input() {
                        if logical_key == Key::Named(NamedKey::Tab) {
                            self.hud.show_ui = !self.hud.show_ui;
                        } else if matches!(
                            physical_key,
                            PhysicalKey::Code(KeyCode::KeyR)
                        ) {
                            if let Some(ref path) = self.scene.gltf_scene_path {
                                if path.contains("sponza") {
                                    self.scene.camera = SceneConfig::preset_sponza_atrium().camera;
                                } else {
                                    self.scene.camera = SceneConfig::preset_anime_character().camera;
                                }
                            } else {
                                self.scene.camera.reset();
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        self.lmb_dragging = pressed && !egui_consumed;
                    }
                    MouseButton::Right | MouseButton::Middle => {
                        self.rmb_or_mmb_dragging = pressed && !egui_consumed;
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(prev) = self.last_cursor_pos {
                    let dx = (position.x - prev.x) as f32;
                    let dy = (position.y - prev.y) as f32;
                    if !self.egui_ctx.is_using_pointer() {
                        if self.lmb_dragging {
                            if self.scene.camera.fps_mode {
                                self.scene.camera.look_fps(dx, dy);
                            } else {
                                self.scene.camera.orbit(dx, dy);
                            }
                        } else if self.rmb_or_mmb_dragging {
                            self.scene.camera.pan(dx, dy);
                        }
                    }
                }
                self.last_cursor_pos = Some(position);
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_consumed => {
                let scroll_lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y / 40.0) as f32,
                };
                self.scene.camera.zoom(scroll_lines);
            }
            WindowEvent::Resized(_) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.notify_resized();
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt_sec = (now - self.last_frame_instant).as_secs_f32().clamp(1e-4, 0.1);
                self.last_frame_instant = now;

                self.step_simulation_and_camera(dt_sec);

                let Some(window) = self.window.as_ref() else {
                    return;
                };
                let size = window.inner_size();
                if size.width == 0 || size.height == 0 {
                    return;
                }

                // Build egui Studio UI frame
                let (full_output, clipped_primitives) =
                    if let (Some(egui_state), Some(renderer)) =
                        (self.egui_state.as_mut(), self.renderer.as_ref())
                    {
                        let raw_input = egui_state.take_egui_input(window);
                        let gpu_name = renderer.gpu_name().to_owned();
                        let tri_count = renderer.active_triangle_count(&self.scene);
                        let cull_stats = renderer.cull_stats();
                        let pt_spp = renderer.pathtrace_samples();
                        let has_skeleton = renderer.has_active_skeleton(&self.scene);
                        let full_output = self.egui_ctx.run(raw_input, |ctx| {
                            self.hud.draw(
                                ctx,
                                &mut self.scene,
                                &gpu_name,
                                (size.width, size.height),
                                tri_count,
                                cull_stats,
                                pt_spp,
                                has_skeleton,
                                dt_sec,
                            );
                        });
                        egui_state.handle_platform_output(window, full_output.platform_output.clone());
                        let prims = self
                            .egui_ctx
                            .tessellate(full_output.shapes.clone(), full_output.pixels_per_point);
                        (Some(full_output), prims)
                    } else {
                        (None, Vec::new())
                    };

                let Some(renderer) = self.renderer.as_mut() else {
                    return;
                };

                let next_frame_number = renderer.rendered_frames() + 1;
                let should_capture = if !self.screenshot_captured {
                    match self.args.frames {
                        Some(max_frames) => next_frame_number >= max_frames.max(1),
                        None => self.args.screenshot.is_some(),
                    }
                } else {
                    false
                };

                let photo_request = self.hud.take_photo_capture_path();
                let screenshot_path_buf = photo_request.as_deref().or(if should_capture {
                    self.args.screenshot.as_deref()
                } else {
                    None
                });

                // When capturing a clean Studio Photo via HUD button, omit UI overlay for a crisp HUD-free PNG!
                let ui_payload = if photo_request.is_some() {
                    None
                } else {
                    full_output.as_ref().map(|out| UiFramePayload {
                        textures_delta: &out.textures_delta,
                        clipped_primitives: &clipped_primitives,
                        pixels_per_point: out.pixels_per_point,
                    })
                };

                let elapsed_sec = self.start_instant.elapsed().as_secs_f32();
                if let Err(err) = renderer.draw_frame(
                    size.width,
                    size.height,
                    &self.scene,
                    elapsed_sec,
                    ui_payload,
                    screenshot_path_buf,
                ) {
                    self.fatal_error = Some(err);
                    event_loop.exit();
                    return;
                }

                if let Some(ref saved_path) = photo_request {
                    self.hud.status_toast = Some((
                        format!("Saved {} (HUD-free!)", saved_path.display()),
                        4.0,
                    ));
                } else if screenshot_path_buf.is_some() {
                    self.screenshot_captured = true;
                }

                if let Some(max_frames) = self.args.frames {
                    if renderer.rendered_frames() >= max_frames {
                        log::info!(
                            "Auto-exit triggered after {} rendered frame(s)",
                            renderer.rendered_frames()
                        );
                        event_loop.exit();
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

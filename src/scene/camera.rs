use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Dual-mode interactive 3D camera supporting smooth studio Orbit/Pan/Zoom and WASD/QE flight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Camera {
    /// Orbit pivot point in world space.
    pub target: Vec3,
    /// Distance from `target` to camera eye (`> 0.2`).
    pub distance: f32,
    /// Horizontal orbit angle in radians (`0` = `+Z` axis looking toward origin).
    pub yaw_rad: f32,
    /// Vertical elevation angle in radians (`(-89°..+89°)`).
    pub pitch_rad: f32,
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Near clipping plane (`> 0`).
    pub z_near: f32,
    /// Far clipping plane.
    pub z_far: f32,
    /// When `true`, LMB drag rotates the camera in-place (FPS free-look) like roaming a CS map!
    #[serde(default)]
    pub fps_mode: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            // Slightly offset target along camera-right so the 3D showcase sits centered in the
            // open viewport area alongside the right-docked Studio Inspector card.
            target: Vec3::new(0.55, 0.82, -0.30),
            distance: 6.3,
            yaw_rad: 0.54,
            pitch_rad: 0.35,
            fov_y_deg: 46.0,
            z_near: 0.1,
            z_far: 200.0,
            fps_mode: false,
        }
    }
}

impl Camera {
    pub fn from_eye_and_target(eye: Vec3, target: Vec3, fov_y_deg: f32, fps_mode: bool) -> Self {
        let offset = eye - target;
        let distance = offset.length().max(0.5);
        let pitch_rad = (offset.y / distance).clamp(-0.99, 0.99).asin();
        let yaw_rad = offset.x.atan2(offset.z);
        Self {
            target,
            distance,
            yaw_rad,
            pitch_rad,
            fov_y_deg,
            z_near: 0.1,
            z_far: 250.0,
            fps_mode,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Computes camera world-space eye position from spherical orbit coordinates around `target`.
    pub fn eye_position(&self) -> Vec3 {
        let cos_pitch = self.pitch_rad.cos();
        let offset = Vec3::new(
            self.distance * cos_pitch * self.yaw_rad.sin(),
            self.distance * self.pitch_rad.sin(),
            self.distance * cos_pitch * self.yaw_rad.cos(),
        );
        self.target + offset
    }

    pub fn forward_dir(&self) -> Vec3 {
        (self.target - self.eye_position()).normalize_or_zero()
    }

    pub fn right_dir(&self) -> Vec3 {
        self.forward_dir().cross(Vec3::Y).normalize_or_zero()
    }

    /// Right-handed View matrix (`World -> Camera`).
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye_position(), self.target, Vec3::Y)
    }

    /// Right-handed Perspective Projection matrix with Vulkan `[0, 1]` depth range (`glam`'s default!).
    ///
    /// Combined with our negative-height `VkViewport`, `+Y` stays UP and `Z` maps `[z_near, z_far] -> [0, 1]`.
    pub fn projection_matrix(&self, aspect_ratio: f32) -> Mat4 {
        Mat4::perspective_rh(
            self.fov_y_deg.to_radians(),
            aspect_ratio.max(0.01),
            self.z_near,
            self.z_far,
        )
    }

    pub fn orbit(&mut self, delta_x_px: f32, delta_y_px: f32) {
        let sensitivity = 0.0065;
        self.yaw_rad -= delta_x_px * sensitivity;
        let max_pitch = 88.0_f32.to_radians();
        self.pitch_rad = (self.pitch_rad + delta_y_px * sensitivity).clamp(-max_pitch, max_pitch);
    }

    /// Rotates camera view in-place (keeps `eye_position()` fixed) for FPS architectural walkthroughs.
    pub fn look_fps(&mut self, delta_x_px: f32, delta_y_px: f32) {
        let eye = self.eye_position();
        let sensitivity = 0.0045;
        self.yaw_rad -= delta_x_px * sensitivity;
        let max_pitch = 85.0_f32.to_radians();
        self.pitch_rad = (self.pitch_rad + delta_y_px * sensitivity).clamp(-max_pitch, max_pitch);
        let cos_pitch = self.pitch_rad.cos();
        let offset = Vec3::new(
            self.distance * cos_pitch * self.yaw_rad.sin(),
            self.distance * self.pitch_rad.sin(),
            self.distance * cos_pitch * self.yaw_rad.cos(),
        );
        self.target = eye - offset;
    }

    pub fn pan(&mut self, delta_x_px: f32, delta_y_px: f32) {
        let right = self.right_dir();
        let up = right.cross(self.forward_dir()).normalize_or_zero();
        let pan_scale = self.distance * 0.0016;
        self.target += (-right * delta_x_px + up * delta_y_px) * pan_scale;
    }

    pub fn zoom(&mut self, scroll_lines: f32) {
        let zoom_factor = (1.0 - scroll_lines * 0.11).clamp(0.5, 1.8);
        self.distance = (self.distance * zoom_factor).clamp(0.8, 60.0);
    }

    pub fn translate_local(&mut self, forward: f32, right: f32, up: f32, dt_sec: f32, sprint: bool) {
        let fwd_xz = Vec3::new(self.forward_dir().x, 0.0, self.forward_dir().z).normalize_or_zero();
        let right_vec = self.right_dir();
        let base_speed = if self.fps_mode {
            4.5
        } else {
            (self.distance * 0.9).clamp(2.5, 18.0)
        };
        let speed = if sprint { base_speed * 2.5 } else { base_speed };
        let velocity = (fwd_xz * forward + right_vec * right + Vec3::Y * up) * speed * dt_sec;
        self.target += velocity;
    }
}

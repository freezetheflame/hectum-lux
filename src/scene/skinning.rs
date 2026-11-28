use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::scene::mesh::MeshVertex;

/// Standard humanoid bone slots automatically mapped from VRM 1.0 / VRM 0.x / VRoid / Mixamo node names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HumanoidBone {
    Hips,
    Spine,
    Chest,
    UpperChest,
    Neck,
    Head,
    LeftShoulder,
    LeftUpperArm,
    LeftLowerArm,
    LeftHand,
    RightShoulder,
    RightUpperArm,
    RightLowerArm,
    RightHand,
    LeftUpperLeg,
    LeftLowerLeg,
    LeftFoot,
    RightUpperLeg,
    RightLowerLeg,
    RightFoot,
}

impl HumanoidBone {
    /// Classifies a glTF/VRM joint node name into a standard `HumanoidBone` slot,
    /// supporting VRM 1.0 `J_Aim_*` constraint siblings (sleeves / upper-arm aim) while rejecting
    /// secondary child spring/twist bones so joints never double-rotate.
    pub fn from_node_name(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        let is_left = lower.contains("_l_")
            || lower.contains("left")
            || lower.ends_with("_l")
            || lower.ends_with(".l");
        let is_right = lower.contains("_r_")
            || lower.contains("right")
            || lower.ends_with("_r")
            || lower.ends_with(".r");

        // VRM 1.0 Aim-Constraint siblings under Shoulder follow UpperArm in lockstep!
        if lower.contains("j_aim_") && (lower.contains("shoulder") || lower.contains("upperarm")) {
            if is_left {
                return Some(Self::LeftUpperArm);
            }
            if is_right {
                return Some(Self::RightUpperArm);
            }
            return None;
        }

        if lower.contains("adj")
            || lower.contains("sec")
            || lower.contains("opt")
            || lower.contains("aim")
            || lower.contains("twist")
            || lower.contains("roll")
            || lower.contains("helper")
            || lower.contains("spring")
            || lower.contains("hair")
            || lower.contains("skirt")
            || lower.contains("sleeve")
            || lower.contains("tops")
            || lower.contains("bust")
            || lower.contains("eye")
            || lower.contains("end")
        {
            return None;
        }

        if lower.contains("hips") || lower.contains("pelvis") {
            return Some(Self::Hips);
        }
        if lower.contains("upperchest") || lower.contains("upper_chest") {
            return Some(Self::UpperChest);
        }
        if lower.contains("chest") {
            return Some(Self::Chest);
        }
        if lower.contains("spine") {
            return Some(Self::Spine);
        }
        if lower.contains("neck") {
            return Some(Self::Neck);
        }
        if lower.contains("head") && !lower.contains("hair") {
            return Some(Self::Head);
        }
        if lower.contains("shoulder") || lower.contains("clavicle") {
            if is_left {
                return Some(Self::LeftShoulder);
            }
            if is_right {
                return Some(Self::RightShoulder);
            }
        }
        if lower.contains("upperarm") || lower.contains("upper_arm") || lower.ends_with("arm") && !lower.contains("fore") && !lower.contains("lower") {
            if is_left {
                return Some(Self::LeftUpperArm);
            }
            if is_right {
                return Some(Self::RightUpperArm);
            }
        }
        if lower.contains("lowerarm") || lower.contains("lower_arm") || lower.contains("forearm") {
            if is_left {
                return Some(Self::LeftLowerArm);
            }
            if is_right {
                return Some(Self::RightLowerArm);
            }
        }
        if lower.contains("hand") && !lower.contains("thumb") && !lower.contains("index") {
            if is_left {
                return Some(Self::LeftHand);
            }
            if is_right {
                return Some(Self::RightHand);
            }
        }
        if lower.contains("upperleg") || lower.contains("upper_leg") || lower.contains("thigh") {
            if is_left {
                return Some(Self::LeftUpperLeg);
            }
            if is_right {
                return Some(Self::RightUpperLeg);
            }
        }
        if lower.contains("lowerleg") || lower.contains("lower_leg") || lower.contains("calf") || lower.contains("shin") {
            if is_left {
                return Some(Self::LeftLowerLeg);
            }
            if is_right {
                return Some(Self::RightLowerLeg);
            }
        }
        if lower.contains("foot") && !lower.contains("toe") {
            if is_left {
                return Some(Self::LeftFoot);
            }
            if is_right {
                return Some(Self::RightFoot);
            }
        }
        None
    }
}

/// Curated static character pose presets for anime / stylized studio rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CharacterPose {
    #[default]
    RelaxedStand,
    HeroicIdle,
    AnimeWave,
    ActionReady,
    TPose,
}

impl CharacterPose {
    pub const ALL: [Self; 5] = [
        Self::RelaxedStand,
        Self::HeroicIdle,
        Self::AnimeWave,
        Self::ActionReady,
        Self::TPose,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::RelaxedStand => "Relaxed",
            Self::HeroicIdle => "Operator",
            Self::AnimeWave => "Wave",
            Self::ActionReady => "Combat",
            Self::TPose => "T-Pose",
        }
    }
}

/// Serializable character posing state (preset + live interactive fine-tune sliders).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseConfig {
    pub preset: CharacterPose,
    pub head_yaw_deg: f32,
    pub head_pitch_deg: f32,
    pub arm_relax_deg: f32,
    pub torso_twist_deg: f32,
}

impl Default for PoseConfig {
    fn default() -> Self {
        Self {
            preset: CharacterPose::RelaxedStand,
            head_yaw_deg: 0.0,
            head_pitch_deg: 0.0,
            arm_relax_deg: 0.0,
            torso_twist_deg: 0.0,
        }
    }
}

/// One node in a glTF/VRM skeleton hierarchy.
#[derive(Debug, Clone)]
pub struct SkeletonNode {
    pub parent: Option<usize>,
    pub rest_translation: Vec3,
    pub rest_rotation: Quat,
    pub rest_scale: Vec3,
    pub humanoid_bone: Option<HumanoidBone>,
}

/// One glTF `Skin` binding joint node indices to their Inverse Bind Matrices (IBMs).
#[derive(Debug, Clone)]
pub struct SkinData {
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

/// Complete skeleton extracted from a glTF / VRM / PMX character file.
#[derive(Debug, Clone)]
pub struct SkeletonData {
    pub nodes: Vec<SkeletonNode>,
    pub skins: Vec<SkinData>,
    /// `+1.0` if Left arm points along `+X` (VRM 1.0 / PMX), `-1.0` if Left arm points along `-X` (VRM 0.x).
    pub left_arm_x_sign: f32,
    /// Rest-pose downward arm angle in degrees (`~0°` for T-Pose VRM, `~35-45°` for A-Pose MMD PMX).
    pub rest_arm_droop_deg: f32,
}

/// Per-vertex skinning weights (`JOINTS_0`, `WEIGHTS_0`) for Linear Blend Skinning.
#[derive(Debug, Clone, Copy)]
pub struct VertexSkinWeights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

impl SkeletonData {
    /// Evaluates the full posed joint matrix palettes (`skin_idx -> Vec<Mat4>`) for `pose`.
    pub fn evaluate_skin_matrices(&self, pose: &PoseConfig) -> Vec<Vec<Mat4>> {
        let n = self.nodes.len();
        let mut local_mats = Vec::with_capacity(n);

        for node in &self.nodes {
            let (delta_rot, delta_pos) = match node.humanoid_bone {
                Some(bone) => {
                    bone_pose_delta(bone, pose, self.left_arm_x_sign, self.rest_arm_droop_deg)
                }
                None => (Quat::IDENTITY, Vec3::ZERO),
            };
            let local = Mat4::from_scale_rotation_translation(
                node.rest_scale,
                node.rest_rotation * delta_rot,
                node.rest_translation + delta_pos,
            );
            local_mats.push(local);
        }

        // Memoized parent-first world matrix evaluation (handles arbitrary glTF node ordering).
        let mut world_mats = vec![Mat4::IDENTITY; n];
        let mut computed = vec![false; n];
        for i in 0..n {
            compute_world_mat(i, &self.nodes, &local_mats, &mut world_mats, &mut computed);
        }

        self.skins
            .iter()
            .map(|skin| {
                skin.joints
                    .iter()
                    .enumerate()
                    .map(|(j_idx, &node_idx)| {
                        let world = world_mats.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
                        let ibm = skin
                            .inverse_bind_matrices
                            .get(j_idx)
                            .copied()
                            .unwrap_or(Mat4::IDENTITY);
                        world * ibm
                    })
                    .collect()
            })
            .collect()
    }
}

fn compute_world_mat(
    idx: usize,
    nodes: &[SkeletonNode],
    local_mats: &[Mat4],
    world_mats: &mut [Mat4],
    computed: &mut [bool],
) -> Mat4 {
    if computed[idx] {
        return world_mats[idx];
    }
    let world = match nodes[idx].parent {
        Some(p) if p < nodes.len() && p != idx => {
            let parent_w = compute_world_mat(p, nodes, local_mats, world_mats, computed);
            parent_w * local_mats[idx]
        }
        _ => local_mats[idx],
    };
    world_mats[idx] = world;
    computed[idx] = true;
    world
}

/// Applies Linear Blend Skinning (LBS) to `rest_vertices` using `joint_matrices` and writes into `out`.
pub fn apply_linear_blend_skinning(
    rest_vertices: &[MeshVertex],
    weights: &[VertexSkinWeights],
    joint_matrices: &[Mat4],
    out: &mut Vec<MeshVertex>,
) {
    out.clear();
    out.reserve(rest_vertices.len());

    for (v, w) in rest_vertices.iter().zip(weights.iter()) {
        let mut m = Mat4::ZERO;
        let mut w_sum = 0.0_f32;
        for k in 0..4 {
            let wt = w.weights[k];
            if wt > 1e-5 {
                let j = w.joints[k] as usize;
                if let Some(&jm) = joint_matrices.get(j) {
                    m += jm * wt;
                    w_sum += wt;
                }
            }
        }
        if w_sum < 1e-4 {
            m = Mat4::IDENTITY;
        } else if (w_sum - 1.0).abs() > 1e-3 {
            m *= 1.0 / w_sum;
        }

        let pos = m.transform_point3(Vec3::from_array(v.position));
        let rot3 = Mat3::from_mat4(m);
        let norm = (rot3 * Vec3::from_array(v.normal)).normalize_or(Vec3::Y);
        let tan = (rot3 * Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2])).normalize_or(Vec3::X);
        let smooth_n = (rot3 * Vec3::from_array(v.smooth_normal)).normalize_or(norm);

        out.push(MeshVertex {
            position: pos.to_array(),
            normal: norm.to_array(),
            uv: v.uv,
            tangent: [tan.x, tan.y, tan.z, v.tangent[3]],
            smooth_normal: smooth_n.to_array(),
        });
    }
}

fn deg_euler(x_deg: f32, y_deg: f32, z_deg: f32) -> Quat {
    Quat::from_euler(
        EulerRot::YXZ,
        y_deg.to_radians(),
        x_deg.to_radians(),
        z_deg.to_radians(),
    )
}

/// Computes local bone rotation & optional hip translation offset for each curated pose + live sliders.
fn bone_pose_delta(
    bone: HumanoidBone,
    pose: &PoseConfig,
    sx: f32,
    rest_arm_droop_deg: f32,
) -> (Quat, Vec3) {
    // `sx = +1.0` when Left arm extends along +X (VRM 1.0 / PMX); `-1.0` for VRM 0.x.
    // Subtract `rest_arm_droop_deg` so A-Pose MMD skeletons and T-Pose VRM skeletons reach the same world angle!
    let arm_extra = pose.arm_relax_deg - rest_arm_droop_deg;
    let (mut rot, pos) = match pose.preset {
        CharacterPose::TPose => (Quat::IDENTITY, Vec3::ZERO),

        CharacterPose::RelaxedStand => match bone {
            HumanoidBone::Hips => (deg_euler(0.0, -8.0, 1.5), Vec3::new(0.0, -0.008, 0.0)),
            HumanoidBone::Spine => (deg_euler(2.0, 4.0, -1.5), Vec3::ZERO),
            HumanoidBone::Chest => (deg_euler(1.0, 4.0, -1.0), Vec3::ZERO),
            HumanoidBone::Head => (deg_euler(-3.0, 4.0, 4.0), Vec3::ZERO),
            HumanoidBone::LeftShoulder => (deg_euler(0.0, 0.0, -6.0 * sx), Vec3::ZERO),
            HumanoidBone::RightShoulder => (deg_euler(0.0, 0.0, 6.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftUpperArm => (deg_euler(4.0, 6.0 * sx, -(66.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerArm => (deg_euler(0.0, 18.0 * sx, -6.0 * sx), Vec3::ZERO),
            HumanoidBone::RightUpperArm => (deg_euler(4.0, -6.0 * sx, (66.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::RightLowerArm => (deg_euler(0.0, -18.0 * sx, 6.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftUpperLeg => (deg_euler(-2.0, 4.0 * sx, 3.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerLeg => (deg_euler(4.0, 0.0, 0.0), Vec3::ZERO),
            HumanoidBone::RightUpperLeg => (deg_euler(3.0, -5.0 * sx, -3.5 * sx), Vec3::ZERO),
            HumanoidBone::RightLowerLeg => (deg_euler(5.0, 0.0, 0.0), Vec3::ZERO),
            _ => (Quat::IDENTITY, Vec3::ZERO),
        },

        CharacterPose::HeroicIdle => match bone {
            // Arknights: Endfield confident operator stance (3/4 turn + hand on hip!)
            HumanoidBone::Hips => (deg_euler(0.0, -20.0, 2.0), Vec3::new(0.0, -0.015, 0.0)),
            HumanoidBone::Spine => (deg_euler(-2.0, 7.0, -2.0), Vec3::ZERO),
            HumanoidBone::Chest => (deg_euler(-2.0, 7.0, -1.5), Vec3::ZERO),
            HumanoidBone::Neck => (deg_euler(-2.0, 5.0, 0.0), Vec3::ZERO),
            HumanoidBone::Head => (deg_euler(-3.0, 10.0, 3.0), Vec3::ZERO),
            HumanoidBone::LeftShoulder => (deg_euler(0.0, 0.0, -6.0 * sx), Vec3::ZERO),
            HumanoidBone::RightShoulder => (deg_euler(0.0, 0.0, 6.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftUpperArm => (deg_euler(6.0, 12.0 * sx, -(52.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerArm => (deg_euler(0.0, 68.0 * sx, -22.0 * sx), Vec3::ZERO),
            HumanoidBone::RightUpperArm => (deg_euler(6.0, -8.0 * sx, (68.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::RightLowerArm => (deg_euler(0.0, -22.0 * sx, 8.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftUpperLeg => (deg_euler(-6.0, 8.0 * sx, 6.5 * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerLeg => (deg_euler(8.0, 0.0, 0.0), Vec3::ZERO),
            HumanoidBone::RightUpperLeg => (deg_euler(8.0, -6.0 * sx, -6.5 * sx), Vec3::ZERO),
            HumanoidBone::RightLowerLeg => (deg_euler(6.0, 0.0, 0.0), Vec3::ZERO),
            _ => (Quat::IDENTITY, Vec3::ZERO),
        },

        CharacterPose::AnimeWave => match bone {
            // Cheerful anime greeting pose: right arm raised waving, cute head tilt!
            HumanoidBone::Hips => (deg_euler(0.0, 10.0, -2.0), Vec3::new(0.0, -0.01, 0.0)),
            HumanoidBone::Spine => (deg_euler(2.0, -4.0, 2.5), Vec3::ZERO),
            HumanoidBone::Chest => (deg_euler(-2.0, -4.0, 2.5), Vec3::ZERO),
            HumanoidBone::Head => (deg_euler(-3.0, -4.0, -9.0), Vec3::ZERO),
            HumanoidBone::LeftShoulder => (deg_euler(0.0, 0.0, -6.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftUpperArm => (deg_euler(6.0, 10.0 * sx, -(66.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerArm => (deg_euler(0.0, 24.0 * sx, -8.0 * sx), Vec3::ZERO),
            HumanoidBone::RightShoulder => (deg_euler(0.0, 0.0, -10.0 * sx), Vec3::ZERO),
            HumanoidBone::RightUpperArm => (
                deg_euler(-14.0, -14.0 * sx, -(36.0 + rest_arm_droop_deg) * sx),
                Vec3::ZERO,
            ),
            HumanoidBone::RightLowerArm => (deg_euler(0.0, -95.0 * sx, -14.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftUpperLeg => (deg_euler(3.0, 4.0 * sx, 4.0 * sx), Vec3::ZERO),
            HumanoidBone::RightUpperLeg => (deg_euler(-5.0, -5.0 * sx, -4.5 * sx), Vec3::ZERO),
            HumanoidBone::RightLowerLeg => (deg_euler(10.0, 0.0, 0.0), Vec3::ZERO),
            _ => (Quat::IDENTITY, Vec3::ZERO),
        },

        CharacterPose::ActionReady => match bone {
            // Dynamic low combat-ready stance
            HumanoidBone::Hips => (deg_euler(6.0, -26.0, 0.0), Vec3::new(0.0, -0.08, 0.0)),
            HumanoidBone::Spine => (deg_euler(9.0, 11.0, 0.0), Vec3::ZERO),
            HumanoidBone::Chest => (deg_euler(5.0, 13.0, 0.0), Vec3::ZERO),
            HumanoidBone::Head => (deg_euler(-12.0, 14.0, 0.0), Vec3::ZERO),
            HumanoidBone::LeftUpperArm => (deg_euler(-26.0, 30.0 * sx, -(44.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerArm => (deg_euler(0.0, 66.0 * sx, 0.0), Vec3::ZERO),
            HumanoidBone::RightUpperArm => (deg_euler(-22.0, -24.0 * sx, (48.0 + arm_extra) * sx), Vec3::ZERO),
            HumanoidBone::RightLowerArm => (deg_euler(0.0, -74.0 * sx, 0.0), Vec3::ZERO),
            HumanoidBone::LeftUpperLeg => (deg_euler(-22.0, 8.0 * sx, 10.0 * sx), Vec3::ZERO),
            HumanoidBone::LeftLowerLeg => (deg_euler(36.0, 0.0, 0.0), Vec3::ZERO),
            HumanoidBone::LeftFoot => (deg_euler(-14.0, 0.0, 0.0), Vec3::ZERO),
            HumanoidBone::RightUpperLeg => (deg_euler(14.0, -8.0 * sx, -10.0 * sx), Vec3::ZERO),
            HumanoidBone::RightLowerLeg => (deg_euler(26.0, 0.0, 0.0), Vec3::ZERO),
            HumanoidBone::RightFoot => (deg_euler(-18.0, 0.0, 0.0), Vec3::ZERO),
            _ => (Quat::IDENTITY, Vec3::ZERO),
        },
    };

    // Layer live interactive fine-tune sliders on top of any pose!
    match bone {
        HumanoidBone::Head => {
            rot *= deg_euler(pose.head_pitch_deg, pose.head_yaw_deg, 0.0);
        }
        HumanoidBone::Spine | HumanoidBone::Chest => {
            rot *= deg_euler(0.0, pose.torso_twist_deg * 0.5, 0.0);
        }
        _ => {}
    }

    (rot, pos)
}

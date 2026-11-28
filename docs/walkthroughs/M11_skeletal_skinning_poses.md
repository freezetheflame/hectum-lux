# M11 Walkthrough: glTF / VRM Skeletal Skinning, Humanoid Pose Presets & RT-Synced Posing

## 1. Milestone Goal & Visual Verification

Milestone 11 frees `.vrm` and `.glb` anime characters from their default T-Pose by implementing a full **glTF 2.0 / VRM Skeletal Skinning & Posing Engine** (`src/scene/skinning.rs`) that updates both the rasterized GPU vertex buffers AND the hardware Ray Tracing BLAS/TLAS in real time:
- **5 Curated Studio Pose Presets**: `Relaxed` (default natural stand), `Operator` (Endfield 3/4 confident idle), `Wave` (cheerful anime greeting), `Combat` (dynamic low guard), and `T-Pose` (rest bind pose).
- **4 Live Interactive Joint Sliders**: `Head Turn`, `Head Tilt`, `Arm Drop`, and `Torso Twist` directly inside the Studio Inspector (`CHARACTER POSE (SKINNING)`).
- **Universal Pipeline Sync**: Because Linear Blend Skinning updates the character's `CpuToGpu` vertex buffer and rebuilds its hardware BLAS/TLAS whenever the pose changes, **Genshin Toon**, **Endfield Style**, **Inverted-Hull Outlines**, **RTX RT Shadows**, and **Hardware Path Tracing** all automatically render the exact posed silhouette!

- **Build & Validation**: `cargo clippy --all-targets -- -D warnings` passed with 0 warnings; both `--style genshin --pose wave` and `--style endfield --pose operator` passed with **0 Vulkan Validation Layer errors/warnings**.

---

## 2. Core CG Math: Linear Blend Skinning (LBS)

1. **Skeleton Hierarchy (`SkeletonNode`)**: Extracts all glTF nodes (`parent`, `rest_translation`, `rest_rotation`, `rest_scale`), automatically mapping primary humanoid bones (`Hips`, `Spine`, `Chest`, `Head`, `Left/Right Shoulder/UpperArm/LowerArm/Hand/UpperLeg/LowerLeg/Foot`) while filtering out secondary hair/bust/twist helper bones and deduplicating so no joint ever double-rotates.
2. **Joint Matrix Palette**: For each skin $s$ and joint $j$:
   $$J_j = M_{\text{world}}(\text{joint}_j) \cdot \text{IBM}_j$$
   where $\text{IBM}_j$ is the joint's Inverse Bind Matrix transforming rest-pose vertices into joint-local space.
3. **Vertex Deformation**: Each vertex carries 4 joint indices (`JOINTS_0`) and 4 weights (`WEIGHTS_0`):
   $$M_{\text{skin}} = \sum_{k=0}^{3} w_k J_{j_k}, \quad p' = M_{\text{skin}} p, \quad n' = \text{normalize}(M_{\text{skin}, 3\times 3} n)$$

---

## 3. Key Files Touched

| File | Responsibility |
| :--- | :--- |
| [src/scene/skinning.rs](file:///d:/projects/my_renderer/src/scene/skinning.rs) | `HumanoidBone`, `CharacterPose`, `PoseConfig`, `SkeletonData::evaluate_skin_matrices`, `apply_linear_blend_skinning` |
| [src/scene/gltf_loader.rs](file:///d:/projects/my_renderer/src/scene/gltf_loader.rs) | `extract_skeleton` (node hierarchy + IBMs + deduplicated humanoid mapping) and `JOINTS_0` / `WEIGHTS_0` parsing |
| [src/renderer/mod.rs](file:///d:/projects/my_renderer/src/renderer/mod.rs) | `CpuToGpu` skinned vertex buffers, `ensure_gltf_pose_updated` (live LBS + BLAS/TLAS rebuild) |
| [src/ui_hud.rs](file:///d:/projects/my_renderer/src/ui_hud.rs) & [src/cli.rs](file:///d:/projects/my_renderer/src/cli.rs) | `CHARACTER POSE (SKINNING)` Inspector panel + `--pose` CLI flag |

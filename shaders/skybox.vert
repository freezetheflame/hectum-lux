#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

layout(push_constant, scalar) uniform SkyboxPushConstants {
    mat4 inv_view_proj;
    vec4 camera_pos;
    vec4 env_params; // x = env_intensity, y = env_rotation_rad, z = skybox_blur_lod, w = show_skybox
} pcs;

layout(location = 0) out vec3 v_ray_dir;

void main() {
    // Full-screen triangle covering [-1, +1]^2 in a single 3-vertex draw (zero vertex buffer!).
    vec2 ndc = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 1.0, 1.0); // Depth z_ndc = 1.0 (far plane, Early-Z culled behind meshes!)

    vec4 world_far = pcs.inv_view_proj * vec4(ndc, 1.0, 1.0);
    vec3 world_pos = world_far.xyz / world_far.w;
    v_ray_dir = world_pos - pcs.camera_pos.xyz;
}

#version 460
#extension GL_EXT_scalar_block_layout : require

layout(set = 0, binding = 1) uniform samplerCube u_prefiltered_env;

layout(push_constant, scalar) uniform SkyboxPushConstants {
    mat4 inv_view_proj;
    vec4 camera_pos;
    vec4 env_params; // x = env_intensity, y = env_rotation_rad, z = skybox_blur_lod, w = show_skybox
} pcs;

layout(location = 0) in vec3 v_ray_dir;
layout(location = 0) out vec4 out_color;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 rotate_y(vec3 v, float angle) {
    float s = sin(angle);
    float c = cos(angle);
    return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

void main() {
    if (pcs.env_params.w < 0.5) {
        discard;
    }
    vec3 dir = rotate_y(normalize(v_ray_dir), pcs.env_params.y);
    vec3 hdr = textureLod(u_prefiltered_env, dir, pcs.env_params.z).rgb * pcs.env_params.x;
    out_color = vec4(hdr, 1.0);
}

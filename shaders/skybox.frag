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
    vec3 ray = normalize(v_ray_dir);

    // Genshin Impact / Teyvat Mondstadt Soft Luminous Azure Sky Dome (`env_params.w > 1.5`)
    if (pcs.env_params.w > 1.5) {
        float h = clamp(ray.y, -0.15, 1.0);
        vec3 zenith_col  = vec3(0.08, 0.28, 0.78); // crisp Mondstadt azure
        vec3 mid_sky_col = vec3(0.28, 0.58, 0.96); // airy pastel sky blue
        vec3 horiz_col   = vec3(0.86, 0.92, 0.98); // soft sunlit atmospheric mist
        vec3 ground_col  = vec3(0.42, 0.56, 0.78); // clean distant horizon haze

        vec3 sky = (h >= 0.0)
            ? mix(horiz_col, mix(mid_sky_col, zenith_col, smoothstep(0.18, 0.85, h)), smoothstep(0.0, 0.42, h))
            : mix(horiz_col, ground_col, smoothstep(0.0, -0.15, h));

        // Subtle soft afternoon sun halo on the upper-right sky
        vec3 sun_hint = normalize(vec3(0.45, 0.58, 0.68));
        float sun_glow = pow(max(dot(ray, sun_hint), 0.0), 10.0) * 0.22;
        sky += vec3(1.0, 0.96, 0.84) * sun_glow;

        out_color = vec4(sky * clamp(pcs.env_params.x * 0.92, 0.55, 1.05), 1.0);
        return;
    }

    vec3 dir = rotate_y(ray, pcs.env_params.y);
    vec3 hdr = textureLod(u_prefiltered_env, dir, pcs.env_params.z).rgb * pcs.env_params.x;
    out_color = vec4(hdr, 1.0);
}

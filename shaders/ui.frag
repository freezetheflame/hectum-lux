#version 460

layout(set = 0, binding = 0) uniform sampler2D u_font_atlas;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color_linear;

layout(location = 0) out vec4 out_color;

vec4 srgb_texel_to_premultiplied_linear(vec4 srgb) {
    if (srgb.a <= 0.0) {
        return vec4(0.0);
    }
    vec3 unmul = clamp(srgb.rgb / srgb.a, 0.0, 1.0);
    bvec3 cutoff = lessThanEqual(unmul, vec3(0.04045));
    vec3 lower = unmul / 12.92;
    vec3 higher = pow((unmul + 0.055) / 1.055, vec3(2.4));
    vec3 linear_rgb = mix(higher, lower, cutoff);
    return vec4(linear_rgb * srgb.a, srgb.a);
}

void main() {
    vec4 tex_srgb = texture(u_font_atlas, v_uv);
    vec4 tex_linear = srgb_texel_to_premultiplied_linear(tex_srgb);
    out_color = v_color_linear * tex_linear;
}

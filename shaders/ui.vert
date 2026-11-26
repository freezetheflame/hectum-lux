#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

struct EguiVertex {
    vec2 pos;
    vec2 uv;
    uint color; // Packed premultiplied sRGB [R, G, B, A] in little-endian u32
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer EguiVertexBuffer {
    EguiVertex vertices[];
};

layout(push_constant, scalar) uniform UiPushConstants {
    EguiVertexBuffer vertex_buffer;
    vec2 screen_size_points;
} pcs;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color_linear;

vec4 unpack_premultiplied_srgb_to_linear(uint packed_rgba) {
    vec4 srgb = vec4(
        float(packed_rgba & 0xFFu),
        float((packed_rgba >> 8u) & 0xFFu),
        float((packed_rgba >> 16u) & 0xFFu),
        float((packed_rgba >> 24u) & 0xFFu)
    ) / 255.0;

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
    EguiVertex v = pcs.vertex_buffer.vertices[gl_VertexIndex];

    // Map egui logical points (top-left = 0,0, +Y down) to Vulkan clip space [-1, +1]
    vec2 ndc = 2.0 * v.pos / pcs.screen_size_points - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = v.uv;
    v_color_linear = unpack_premultiplied_srgb_to_linear(v.color);
}

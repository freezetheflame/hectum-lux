#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

struct MeshVertex {
    vec3 position;
    vec3 normal;
    vec2 uv;
    vec4 tangent;
    vec3 smooth_normal;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexBuffer {
    MeshVertex vertices[];
};

// 72 bytes total: 64-bit vertex BDA pointer + 4x4 light_mvp matrix (`light_view_proj * model`).
layout(push_constant, scalar) uniform ShadowPushConstants {
    VertexBuffer vertex_buffer;
    mat4 light_mvp;
} pcs;

void main() {
    MeshVertex v = pcs.vertex_buffer.vertices[gl_VertexIndex];
    gl_Position = pcs.light_mvp * vec4(v.position, 1.0);
}

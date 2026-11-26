#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

struct Vertex {
    vec3 position;
    vec3 color;
};

// Declares a 64-bit GPU virtual memory pointer type (`const Vertex*` in C++).
// `scalar` matches Rust's `#[repr(C)]` 4-byte float alignment (`sizeof(Vertex) == 24` bytes).
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexBuffer {
    Vertex vertices[];
};

// 8-byte Push Constant packet sent directly inside the command buffer.
layout(push_constant, scalar) uniform PushConstants {
    VertexBuffer vertex_buffer;
} pcs;

layout(location = 0) out vec3 v_color;

void main() {
    Vertex v = pcs.vertex_buffer.vertices[gl_VertexIndex];
    gl_Position = vec4(v.position, 1.0);
    v_color = v.color;
}

#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

struct MeshVertex {
    vec3 position;
    vec3 normal;
    vec2 uv;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexBuffer {
    MeshVertex vertices[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SceneDataBuffer {
    mat4 view_proj;
    mat4 light_view_proj;
    vec4 camera_pos;
    vec4 sun_dir_intensity;   // xyz = normalized direction TO sun, w = intensity
    vec4 sun_color;           // rgb = linear sun color
    vec4 sky_ambient;         // rgb = upper hemisphere ambient
    vec4 ground_ambient;      // rgb = lower hemisphere bounce ambient
    vec4 render_params;       // x = shadow_softness, y = shadows_enabled, z = debug_mode, w = z_near
};

// 112 bytes total (<= 128-byte universal Vulkan Push Constant limit).
layout(push_constant, scalar) uniform MeshPushConstants {
    SceneDataBuffer scene;
    VertexBuffer vertex_buffer;
    mat4 model;
    vec4 base_color_metallic; // rgb = linear albedo, a = metallic [0..1]
    vec4 material_params;     // x = roughness, y = is_grid, z = emissive, w = pattern_id
} pcs;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec3 v_local_pos;

void main() {
    MeshVertex v = pcs.vertex_buffer.vertices[gl_VertexIndex];

    vec4 world_pos = pcs.model * vec4(v.position, 1.0);

    mat3 m = mat3(pcs.model);
    mat3 cofactor_mat = mat3(
        cross(m[1], m[2]),
        cross(m[2], m[0]),
        cross(m[0], m[1])
    );
    vec3 world_normal = normalize(cofactor_mat * v.normal);

    gl_Position = pcs.scene.view_proj * world_pos;
    v_world_pos = world_pos.xyz;
    v_world_normal = world_normal;
    v_uv = v.uv;
    v_local_pos = v.position;
}

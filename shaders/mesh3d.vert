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

struct GpuPointLight {
    vec4 pos_radius;      // xyz = world position, w = attenuation radius
    vec4 color_intensity; // rgb = linear color, w = luminous intensity
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SceneDataBuffer {
    mat4 view_proj;
    mat4 light_view_proj;
    vec4 camera_pos;
    vec4 sun_dir_intensity;
    vec4 sun_color;
    vec4 sky_ambient;
    vec4 ground_ambient;
    vec4 render_params; // x = shadow_softness, y = shadows_enabled, z = debug_mode, w = env_intensity
    vec4 ibl_params;    // x = env_rotation_rad, y = skybox_blur_lod, z = show_skybox, w = specular_aa_strength
    vec4 screen_params; // x = inv_screen_w, y = inv_screen_h, z = point_light_count, w = 0
    uvec2 materials_addr;
    uvec2 _pad_materials;
    GpuPointLight point_lights[8];
    vec4 style_params;        // x = shading_style, y = toon_threshold, z = toon_feather, w = rim_strength
    vec4 shadow_tint_outline; // rgb = shadow_tint, w = outline_width_px
    vec4 outline_color_pad;   // rgb = outline_color, w = outline_enabled
};

// 128 bytes total (exact universal Vulkan Push Constant guarantee).
layout(push_constant, scalar) uniform MeshPushConstants {
    SceneDataBuffer scene;
    VertexBuffer vertex_buffer;
    mat4 model;
    vec4 base_color_metallic; // rgb = linear albedo, a = metallic [0..1]
    vec4 material_params;     // x = roughness, y = is_grid, z = emissive, w = pattern_id
    vec4 clearcoat_params;    // x = clearcoat [0..1], y = clearcoat_roughness, z = gltf_mat_idx (<0 studio), w = pad
} pcs;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec3 v_local_pos;
layout(location = 4) out vec4 v_world_tangent;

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
    vec3 world_tangent = normalize(m * v.tangent.xyz);

    gl_Position = pcs.scene.view_proj * world_pos;
    v_world_pos = world_pos.xyz;
    v_world_normal = world_normal;
    v_uv = v.uv;
    v_local_pos = v.position;
    v_world_tangent = vec4(world_tangent, v.tangent.w);
}

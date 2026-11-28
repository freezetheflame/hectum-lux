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

struct GpuPointLight {
    vec4 pos_radius;
    vec4 color_intensity;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexBuffer {
    MeshVertex vertices[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer SceneDataBuffer {
    mat4 view_proj;
    mat4 light_view_proj;
    vec4 camera_pos;
    vec4 sun_dir_intensity;
    vec4 sun_color;
    vec4 sky_ambient;
    vec4 ground_ambient;
    vec4 render_params;
    vec4 ibl_params;
    vec4 screen_params; // xy = inv_screen_size
    uvec2 materials_addr;
    uvec2 _pad_materials;
    GpuPointLight point_lights[8];
    vec4 style_params;        // x = shading_style, y = toon_threshold, z = toon_feather, w = rim_strength
    vec4 shadow_tint_outline; // rgb = shadow_tint, w = outline_width_px
    vec4 outline_color_pad;   // rgb = outline_color, w = outline_enabled
};

layout(push_constant, scalar) uniform MeshPushConstants {
    SceneDataBuffer scene;
    VertexBuffer vertex_buffer;
    mat4 model;
    vec4 base_color_metallic;
    vec4 material_params;
    vec4 clearcoat_params; // z = gltf_mat_idx (<0 studio)
} pcs;

layout(location = 0) out vec2 v_uv;

void main() {
    MeshVertex v = pcs.vertex_buffer.vertices[gl_VertexIndex];
    vec4 world_pos = pcs.model * vec4(v.position, 1.0);

    mat3 m = mat3(pcs.model);
    mat3 cofactor_mat = mat3(
        cross(m[1], m[2]),
        cross(m[2], m[0]),
        cross(m[0], m[1])
    );
    // Extrude along position-averaged `smooth_normal` (miHoYo / NiloCat technique):
    // eliminates split-seam cracks at UV/hard-edge boundaries!
    vec3 world_normal = normalize(cofactor_mat * v.smooth_normal);

    vec4 clip_pos = pcs.scene.view_proj * world_pos;
    vec4 clip_normal = pcs.scene.view_proj * vec4(world_normal, 0.0);

    // NiloCat camera-distance-compensated screen-space extrusion keeps anime ink crisp across zoom levels!
    vec2 screen_n = clip_normal.xy;
    float len2 = dot(screen_n, screen_n);
    vec2 offset_dir = (len2 > 1e-6) ? (screen_n * inversesqrt(len2)) : vec2(0.0);

    float width_px = pcs.scene.shadow_tint_outline.w;
    float dist_atten = clamp(1.65 / sqrt(max(clip_pos.w, 0.5)), 0.45, 1.15);
    vec2 ndc_offset = offset_dir * (width_px * 2.0 * dist_atten) * pcs.scene.screen_params.xy;

    clip_pos.xy += ndc_offset * clip_pos.w;
    gl_Position = clip_pos;
    v_uv = v.uv;
}

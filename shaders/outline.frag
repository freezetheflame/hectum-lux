#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require

const uint NO_TEXTURE = 0xFFFFFFFFu;

layout(set = 3, binding = 0) uniform sampler2D u_bindless_textures[];

struct GpuMaterial {
    vec4 base_color_factor;
    vec4 mr_ao_emissive; // z = alpha_cutoff
    uvec4 tex_indices;   // x = albedo
};

struct GpuPointLight {
    vec4 pos_radius;
    vec4 color_intensity;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer MaterialBuffer {
    GpuMaterial materials[];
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
    vec4 screen_params;
    MaterialBuffer materials;
    MaterialBuffer char_materials;
    GpuPointLight point_lights[8];
    vec4 style_params;
    vec4 shadow_tint_outline;
    vec4 outline_color_pad;
};

layout(push_constant, scalar) uniform MeshPushConstants {
    SceneDataBuffer scene;
    uvec2 vertex_buffer;
    mat4 model;
    vec4 base_color_metallic;
    vec4 material_params;
    vec4 clearcoat_params; // z = gltf_mat_idx, w = use_char_materials (>0.5)
} pcs;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 albedo = pcs.base_color_metallic.rgb;
    int gltf_mat_idx = int(pcs.clearcoat_params.z);
    int mat_class = 0;

    if (gltf_mat_idx >= 0) {
        GpuMaterial mat = (pcs.clearcoat_params.w > 0.5)
            ? pcs.scene.char_materials.materials[gltf_mat_idx]
            : pcs.scene.materials.materials[gltf_mat_idx];
        mat_class = int(mat.mr_ao_emissive.w + 0.5);

        // Soft Face-Free Outline Mode (`outline_color_pad.w > 1.5`):
        // Never draw a harsh dark sticker border around the character's face/skin!
        if (pcs.scene.outline_color_pad.w > 1.5 && mat_class == 1) {
            discard;
        }

        vec4 base_sample = mat.base_color_factor;
        if (mat.tex_indices.x != NO_TEXTURE) {
            base_sample *= texture(u_bindless_textures[nonuniformEXT(mat.tex_indices.x)], v_uv);
        }
        float alpha_cutoff = mat.mr_ao_emissive.z;
        if (alpha_cutoff > 0.0 && base_sample.a < alpha_cutoff) {
            discard;
        }
        albedo = base_sample.rgb;
    }

    // Soft anime colored lineart: naturally blends with surface albedo instead of harsh black!
    vec3 ink_tint = pcs.scene.outline_color_pad.rgb;
    float darken = (pcs.scene.outline_color_pad.w > 1.5) ? 0.48 : 0.34;
    vec3 ink_color = mix(albedo * darken, ink_tint, 0.18);
    out_color = vec4(ink_color, 1.0);
}

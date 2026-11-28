#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_ray_query : require

const float PI = 3.14159265359;
const float MAX_PREFILTER_LOD = 6.0;
const uint NO_TEXTURE = 0xFFFFFFFFu;

// Set 0: Directional Shadow Map
layout(set = 0, binding = 0) uniform sampler2DShadow u_shadow_map;

// Set 1: Split-Sum HDR Image-Based Lighting (IBL)
layout(set = 1, binding = 0) uniform samplerCube u_irradiance_map;
layout(set = 1, binding = 1) uniform samplerCube u_prefiltered_map;
layout(set = 1, binding = 2) uniform sampler2D u_brdf_lut;

// Set 2: Screen-Space Ambient Occlusion (SSAO)
layout(set = 2, binding = 0) uniform sampler2D u_ssao_map;

// Set 3: Vulkan 1.2 Bindless PBR Texture Array (up to 512 textures, 16x Anisotropic)
layout(set = 3, binding = 0) uniform sampler2D u_bindless_textures[];

// Set 4: Hardware Ray Tracing TLAS (toggleable RT Shadows via VK_KHR_ray_query!)
layout(set = 4, binding = 0) uniform accelerationStructureEXT u_tlas;

struct MeshVertex {
    vec3 position;
    vec3 normal;
    vec2 uv;
    vec4 tangent;
    vec3 smooth_normal;
};

struct GpuMaterial {
    vec4 base_color_factor; // linear RGBA factor
    vec4 mr_ao_emissive;    // x = metallic_factor, y = roughness_factor, z = alpha_cutoff, w = normal_scale
    uvec4 tex_indices;      // x = albedo, y = normal, z = metallic_roughness, w = occlusion
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexBuffer {
    MeshVertex vertices[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer MaterialBuffer {
    GpuMaterial materials[];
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
    vec4 ibl_params;    // x = env_rotation_rad, y = skybox_blur_lod, z = show_skybox, w = specular_aa
    vec4 screen_params; // x = inv_screen_w, y = inv_screen_h, z = point_light_count, w = 0
    MaterialBuffer materials;
    MaterialBuffer char_materials;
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
    vec4 material_params;  // x = roughness, y = is_grid, z = emissive, w = pattern_id
    vec4 clearcoat_params; // x = clearcoat [0..1], y = clearcoat_roughness, z = gltf_mat_idx (<0 studio), w = pad
} pcs;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec3 v_local_pos;
layout(location = 4) in vec4 v_world_tangent;

layout(location = 0) out vec4 out_color;

const vec2 POISSON_12[12] = vec2[](
    vec2(-0.326212, -0.405810),
    vec2(-0.840144, -0.073580),
    vec2(-0.695914,  0.457137),
    vec2(-0.203345,  0.620716),
    vec2( 0.962340, -0.194983),
    vec2( 0.473434, -0.480026),
    vec2( 0.519456,  0.767022),
    vec2( 0.185461, -0.893124),
    vec2( 0.507431,  0.064425),
    vec2( 0.896420,  0.412458),
    vec2(-0.321940, -0.932615),
    vec2(-0.791559, -0.597710)
);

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

float hash31(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise3d(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i + vec3(0,0,0)), hash31(i + vec3(1,0,0)), f.x),
            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
        f.z
    );
}

float fbm3d(vec3 p) {
    float sum = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; ++i) {
        sum += amp * noise3d(p);
        p *= 2.03;
        amp *= 0.5;
    }
    return sum;
}

vec3 eval_surface_pattern(vec3 base_color, int pattern_id, vec3 local_pos, inout float roughness) {
    if (pattern_id == 1) {
        float turb = fbm3d(local_pos * 3.4);
        float vein = abs(sin((local_pos.x * 3.2 + local_pos.y * 2.1 + local_pos.z * 1.6) + turb * 5.5));
        float dark_vein = pow(1.0 - vein, 7.0);
        float fine_vein = pow(1.0 - abs(sin(local_pos.y * 9.0 + turb * 9.0)), 12.0);
        vec3 vein_col = base_color * 0.22 + vec3(0.05, 0.06, 0.08);
        roughness = clamp(roughness + dark_vein * 0.18, 0.04, 1.0);
        return mix(base_color, vein_col, clamp(dark_vein * 0.85 + fine_vein * 0.35, 0.0, 1.0));
    } else if (pattern_id == 2) {
        vec3 scaled = local_pos * 5.0;
        vec3 fw = max(fwidth(scaled), vec3(1e-4));
        vec3 tri = (abs(fract(scaled * 0.5) - 0.5) - 0.25) / fw;
        vec3 s = clamp(tri, -0.5, 0.5) * 2.0;
        float checker = 0.5 + 0.5 * s.x * s.y * s.z;
        return mix(base_color * 0.24, base_color, checker);
    } else if (pattern_id == 3) {
        float y_scaled = local_pos.y * 14.0;
        float fw = max(fwidth(y_scaled), 1e-3);
        float stripe = smoothstep(0.0, fw * 1.5, abs(fract(y_scaled) - 0.5) - 0.08);
        return mix(vec3(0.95, 0.78, 0.32), base_color, stripe);
    }
    return base_color;
}

vec3 eval_studio_grid(vec3 base_floor, vec3 world_pos, float rim_ring) {
    vec2 coord = world_pos.xz;
    vec2 deriv = fwidth(coord);

    vec2 grid1 = abs(fract(coord - 0.5) - 0.5) / max(deriv, vec2(1e-4));
    float line1 = 1.0 - min(min(grid1.x, grid1.y), 1.0);

    vec2 coord5 = coord * 0.2;
    vec2 deriv5 = fwidth(coord5);
    vec2 grid5 = abs(fract(coord5 - 0.5) - 0.5) / max(deriv5, vec2(1e-4));
    float line5 = 1.0 - min(min(grid5.x, grid5.y), 1.0);

    float axis_z = 1.0 - min(abs(coord.x) / max(deriv.x * 1.6, 1e-4), 1.0);
    float axis_x = 1.0 - min(abs(coord.y) / max(deriv.y * 1.6, 1.6e-4), 1.0);

    float dist = length(world_pos.xz);
    float fade = exp(-dist * 0.12);

    vec3 col = base_floor;
    col = mix(col, vec3(0.09, 0.12, 0.18), line1 * 0.55 * fade);
    col = mix(col, vec3(0.18, 0.25, 0.38), line5 * 0.85 * fade);
    col = mix(col, vec3(0.68, 0.15, 0.20), axis_x * 0.85 * fade);
    col = mix(col, vec3(0.15, 0.38, 0.82), axis_z * 0.85 * fade);
    col = mix(col, vec3(0.22, 0.34, 0.55), rim_ring * 0.75);
    return col;
}

float compute_shadow_factor(vec3 world_pos, vec3 N, vec3 L) {
    if (pcs.scene.render_params.y < 0.5) {
        return 1.0;
    }

    // Toggleable Hardware Ray-Traced Sun Shadows (`screen_params.w > 0.5`) via RTX RT Cores!
    if (pcs.scene.screen_params.w > 0.5) {
        if (dot(N, L) <= 0.0) {
            return 0.0;
        }
        rayQueryEXT rq;
        rayQueryInitializeEXT(
            rq,
            u_tlas,
            gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
            0xFF,
            world_pos + N * 0.012,
            0.002,
            L,
            200.0
        );
        while (rayQueryProceedEXT(rq)) {}
        return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
            ? 1.0
            : 0.0;
    }

    float sin_theta = sqrt(max(1.0 - max(dot(N, L), 0.0) * max(dot(N, L), 0.0), 0.0));
    vec3 biased_pos = world_pos + N * (0.006 + 0.014 * sin_theta);

    vec4 light_clip = pcs.scene.light_view_proj * vec4(biased_pos, 1.0);
    vec3 light_ndc = light_clip.xyz / light_clip.w;

    vec2 shadow_uv = vec2(light_ndc.x * 0.5 + 0.5, 0.5 - light_ndc.y * 0.5);
    float receiver_z = light_ndc.z - 0.0006;

    if (receiver_z <= 0.0 || receiver_z >= 1.0) {
        return 1.0;
    }

    float softness = pcs.scene.render_params.x;
    vec2 texel_size = 1.0 / vec2(textureSize(u_shadow_map, 0));
    vec2 radius_uv = texel_size * (0.6 + softness * 1.4);

    float angle = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 2.0 * PI;
    float s = sin(angle);
    float c = cos(angle);
    mat2 rot = mat2(c, s, -s, c);

    float visibility = 0.0;
    for (int i = 0; i < 12; ++i) {
        vec2 offset = (rot * POISSON_12[i]) * radius_uv;
        visibility += texture(u_shadow_map, vec3(shadow_uv + offset, receiver_z));
    }
    return visibility / 12.0;
}

float distribution_ggx(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndoth = max(dot(N, H), 0.0);
    float denom = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

vec3 fresnel_schlick(float cos_theta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cos_theta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Tokuyoshi & Kaplanyan (JCGT 2021) Geometric Specular Anti-Aliasing:
// Suppresses crumpled-foil specular aliasing on bumpy scanned meshes like the Stanford Bunny!
float apply_geometric_specular_aa(vec3 raw_normal, float perceptual_roughness, float strength) {
    if (strength <= 0.001) {
        return perceptual_roughness;
    }
    vec3 dndu = dFdx(raw_normal);
    vec3 dndv = dFdy(raw_normal);
    float variance = strength * 0.35 * (dot(dndu, dndu) + dot(dndv, dndv));
    float kernel_roughness2 = min(2.0 * variance, 0.22);
    float alpha = perceptual_roughness * perceptual_roughness;
    float filtered_alpha2 = clamp(alpha * alpha + kernel_roughness2, 0.0, 1.0);
    return clamp(sqrt(sqrt(filtered_alpha2)), 0.04, 1.0);
}

// Sebastien Lagarde (Frostbite SIGGRAPH 2014) Specular Occlusion from Ambient Occlusion:
// Prevents bright skybox reflections from leaking inside occluded ear canals & leg creases!
float compute_specular_occlusion(float ndotv, float ao, float roughness) {
    return clamp(pow(ndotv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

void main() {
    float is_grid = pcs.material_params.y;
    float rim_ring = 0.0;
    int gltf_mat_idx = int(pcs.clearcoat_params.z);

    if (gltf_mat_idx < 0 && is_grid > 0.5 && pcs.scene.ibl_params.z > 0.5) {
        float r = length(v_world_pos.xz);
        if (r > 7.5) {
            discard;
        }
        float fw = max(fwidth(r), 1e-3);
        rim_ring = 1.0 - smoothstep(0.0, fw * 2.5, abs(r - 7.42) - 0.03);
    }

    vec3 N = normalize(v_world_normal);
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = normalize(pcs.scene.camera_pos.xyz - v_world_pos);
    vec3 L = normalize(pcs.scene.sun_dir_intensity.xyz);
    vec3 H = normalize(V + L);

    vec2 screen_uv = gl_FragCoord.xy * pcs.scene.screen_params.xy;
    vec2 ao_depth = textureLod(u_ssao_map, screen_uv, 0.0).rg;
    float ao = ao_depth.r;
    float my_lin_depth = ao_depth.g;

    vec3 albedo = pcs.base_color_metallic.rgb;
    float metallic = clamp(pcs.base_color_metallic.a, 0.0, 1.0);
    float raw_roughness = clamp(pcs.material_params.x, 0.04, 1.0);
    float emissive = pcs.material_params.z;
    int pattern_id = int(pcs.material_params.w + 0.5);
    float clearcoat = clamp(pcs.clearcoat_params.x, 0.0, 1.0);
    float clearcoat_roughness = clamp(pcs.clearcoat_params.y, 0.04, 0.6);
    int mat_class = 0;

    if (gltf_mat_idx >= 0) {
        // Bindless glTF 2.0 PBR Material Path (Environment OR Rigged Character via `clearcoat_params.w`)
        GpuMaterial mat = (pcs.clearcoat_params.w > 0.5)
            ? pcs.scene.char_materials.materials[gltf_mat_idx]
            : pcs.scene.materials.materials[gltf_mat_idx];
        mat_class = int(mat.mr_ao_emissive.w + 0.5);
        vec4 base_sample = mat.base_color_factor;
        if (mat.tex_indices.x != NO_TEXTURE) {
            base_sample *= texture(u_bindless_textures[nonuniformEXT(mat.tex_indices.x)], v_uv);
        }
        float alpha_cutoff = mat.mr_ao_emissive.z;
        if (alpha_cutoff > 0.0 && base_sample.a < alpha_cutoff) {
            discard;
        }
        albedo = base_sample.rgb;

        metallic = mat.mr_ao_emissive.x;
        raw_roughness = mat.mr_ao_emissive.y;
        if (mat.tex_indices.z != NO_TEXTURE) {
            vec4 mr_tex = texture(u_bindless_textures[nonuniformEXT(mat.tex_indices.z)], v_uv);
            raw_roughness *= mr_tex.g;
            metallic *= mr_tex.b;
        }
        metallic = clamp(metallic, 0.0, 1.0);
        raw_roughness = clamp(raw_roughness, 0.04, 1.0);

        if (mat.tex_indices.w != NO_TEXTURE) {
            float tex_ao = texture(u_bindless_textures[nonuniformEXT(mat.tex_indices.w)], v_uv).r;
            ao *= mix(1.0, tex_ao, 0.85);
        }

        if (mat.tex_indices.y != NO_TEXTURE) {
            vec3 map_n = texture(u_bindless_textures[nonuniformEXT(mat.tex_indices.y)], v_uv).xyz * 2.0 - 1.0;
            vec3 T = v_world_tangent.xyz - N * dot(N, v_world_tangent.xyz);
            float t_len2 = dot(T, T);
            if (t_len2 > 1e-6) {
                T *= inversesqrt(t_len2);
                vec3 B = cross(N, T) * v_world_tangent.w;
                N = normalize(T * map_n.x + B * map_n.y + N * map_n.z);
            }
        }
        emissive = 0.0;
        clearcoat = 0.0;
    } else if (is_grid > 0.5) {
        albedo = eval_studio_grid(albedo, v_world_pos, rim_ring);
    } else {
        albedo = eval_surface_pattern(albedo, pattern_id, v_local_pos, raw_roughness);
    }

    float env_rot = pcs.scene.ibl_params.x;
    float env_intensity = pcs.scene.render_params.w;
    int debug_mode = int(pcs.scene.render_params.z + 0.5);

    if (debug_mode == 1) {
        // SSAO X-Ray inspection!
        out_color = vec4(vec3(pow(ao, 2.2)), 1.0);
        return;
    }
    if (debug_mode == 2) {
        vec3 R_env = rotate_y(reflect(-V, N), env_rot);
        vec3 refl_hdr = textureLod(u_prefiltered_map, R_env, 0.0).rgb * env_intensity;
        out_color = vec4(aces_tonemap(refl_hdr), 1.0);
        return;
    }
    if (debug_mode == 3) {
        vec3 n_vis = N * 0.5 + 0.5;
        out_color = vec4(pow(clamp(n_vis, 0.0, 1.0), vec3(2.2)), 1.0);
        return;
    }

    float shadow = compute_shadow_factor(v_world_pos, N, L);

    if (debug_mode == 4) {
        float shade = mix(0.06, 1.0, shadow) * ao;
        out_color = vec4(vec3(shade), 1.0);
        return;
    }

    float roughness = apply_geometric_specular_aa(N, raw_roughness, pcs.scene.ibl_params.w);

    // 1. Direct Sun Light (Base Layer + Optional Clearcoat Glaze Layer!)
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float ndotv = max(dot(N, V), 1e-3);
    float ndotl = max(dot(N, L), 0.0);
    float vdoth = max(dot(V, H), 0.0);

    float NDF = distribution_ggx(N, H, roughness);
    float G = geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
    vec3 F_sun = fresnel_schlick(vdoth, F0);

    vec3 specular_sun = (NDF * G * F_sun) / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kD_sun = (vec3(1.0) - F_sun) * (1.0 - metallic);

    // Clearcoat layer (IOR = 1.5 -> F0 = 0.04, e.g. glazed porcelain / car lacquer)
    float cc_rough = apply_geometric_specular_aa(v_world_normal, clearcoat_roughness, pcs.scene.ibl_params.w * 0.5);
    float Fc_sun = fresnel_schlick(vdoth, vec3(0.04)).r * clearcoat;
    float Dc = distribution_ggx(N, H, cc_rough);
    float Gc = geometry_schlick_ggx(ndotv, cc_rough) * geometry_schlick_ggx(ndotl, cc_rough);
    float clearcoat_sun = (Dc * Gc * Fc_sun) / max(4.0 * ndotv * ndotl, 1e-4);

    vec3 sun_radiance = pcs.scene.sun_color.rgb * pcs.scene.sun_dir_intensity.w;
    vec3 direct_light = ((kD_sun * albedo / PI + specular_sun) * (1.0 - Fc_sun) + vec3(clearcoat_sun)) * sun_radiance * ndotl * shadow;

    // 2. Split-Sum IBL + Kulla-Conty Multiscattering + SSAO & Lagarde Specular Occlusion!
    vec3 N_env = rotate_y(N, env_rot);
    vec3 R_env = rotate_y(reflect(-V, N), env_rot);

    vec3 irradiance = texture(u_irradiance_map, N_env).rgb;
    vec3 prefiltered_color = textureLod(u_prefiltered_map, R_env, roughness * MAX_PREFILTER_LOD).rgb;
    vec2 env_brdf = texture(u_brdf_lut, vec2(ndotv, roughness)).rg;

    vec3 F_ibl = fresnel_schlick_roughness(ndotv, F0, roughness);
    vec3 FssEss = F_ibl * env_brdf.x + env_brdf.y;

    float Ess = env_brdf.x + env_brdf.y;
    float Ems = 1.0 - Ess;
    vec3 Favg = F0 + (1.0 - F0) / 21.0;
    vec3 Fms = FssEss * Favg / max(vec3(1.0) - Ems * Favg, vec3(1e-4));
    vec3 kD_ibl = max(vec3(1.0) - FssEss - Fms * Ems, vec3(0.0)) * (1.0 - metallic);

    float spec_ao = compute_specular_occlusion(ndotv, ao, roughness);
    float shadow_spec_occ = is_grid > 0.5 ? mix(0.35, 1.0, shadow) : mix(0.72, 1.0, shadow);
    float combined_spec_occ = spec_ao * shadow_spec_occ;

    vec3 base_spec_ibl = (FssEss * prefiltered_color + Fms * Ems * irradiance * ao) * combined_spec_occ;
    vec3 base_diff_ibl = kD_ibl * albedo * irradiance * ao * (is_grid > 0.5 ? mix(0.45, 1.0, shadow) : 1.0);

    // Clearcoat IBL reflection
    float Fc_ibl = fresnel_schlick_roughness(ndotv, vec3(0.04), cc_rough).r * clearcoat;
    vec3 cc_prefiltered = textureLod(u_prefiltered_map, R_env, cc_rough * MAX_PREFILTER_LOD).rgb;
    float cc_spec_occ = compute_specular_occlusion(ndotv, ao, cc_rough) * shadow_spec_occ;
    vec3 cc_spec_ibl = cc_prefiltered * Fc_ibl * cc_spec_occ;

    vec3 ibl_light = ((base_diff_ibl + base_spec_ibl) * (1.0 - Fc_ibl) + cc_spec_ibl) * env_intensity;

    // 3. Dynamic Point Lights (Sponza flickering fire braziers & accent lights)
    vec3 point_light_sum = vec3(0.0);
    int light_count = clamp(int(pcs.scene.screen_params.z + 0.5), 0, 8);
    for (int i = 0; i < light_count; ++i) {
        GpuPointLight pl = pcs.scene.point_lights[i];
        vec3 to_light = pl.pos_radius.xyz - v_world_pos;
        float dist = length(to_light);
        float radius = max(pl.pos_radius.w, 0.1);
        if (dist < radius) {
            vec3 Lp = to_light / max(dist, 1e-4);
            float ndotl_p = max(dot(N, Lp), 0.0);
            if (ndotl_p > 0.0) {
                float r_ratio = dist / radius;
                float r2 = r_ratio * r_ratio;
                float window = clamp(1.0 - r2 * r2, 0.0, 1.0);
                float atten = (window * window) / (dist * dist + 0.35);

                vec3 Hp = normalize(V + Lp);
                float vdoth_p = max(dot(V, Hp), 0.0);
                float NDF_p = distribution_ggx(N, Hp, roughness);
                float G_p = geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl_p, roughness);
                vec3 F_p = fresnel_schlick(vdoth_p, F0);
                vec3 spec_p = (NDF_p * G_p * F_p) / max(4.0 * ndotv * ndotl_p, 1e-4);
                vec3 kD_p = (vec3(1.0) - F_p) * (1.0 - metallic);
                vec3 rad_p = pl.color_intensity.rgb * pl.color_intensity.w * atten;
                point_light_sum += (kD_p * albedo / PI + spec_p) * rad_p * ndotl_p;
            }
        }
    }

    // Output pure linear HDR radiance into `R16G16B16A16_SFLOAT` (Bloom + ACES Tonemap run in Post-Process!)
    int shading_style = int(pcs.scene.style_params.x + 0.5);
    vec3 hdr_color = direct_light + point_light_sum + ibl_light + albedo * emissive;

    if (shading_style == 1 && is_grid < 0.5) {
        // --- STYLE 1: Arknights: Endfield Stylized Semi-Realistic PBR ---
        // Combines crisp PBR micro-detail + warm SSS terminator + clean silhouette rim lighting!
        float thresh = pcs.scene.style_params.y;
        float feather = max(pcs.scene.style_params.z, 0.08);
        float rim_str = pcs.scene.style_params.w;
        float raw_ndl = dot(N, L);
        float half_l = clamp(raw_ndl * 0.5 + 0.5, 0.0, 1.0);
        float sss_band = exp(-pow((half_l - thresh) / (feather * 1.35), 2.0)) * (1.0 - metallic);
        vec3 sss_glow = albedo * vec3(1.18, 0.62, 0.42) * sss_band * 0.24 * sun_radiance * mix(0.35, 1.0, shadow);

        // Cool stylized shadow tint lift so dark areas stay cinematic instead of muddy grey
        float shadow_mask = 1.0 - clamp(ndotl * shadow * 1.4, 0.0, 1.0);
        vec3 cool_lift = albedo * pcs.scene.shadow_tint_outline.rgb * shadow_mask * (1.0 - metallic) * 0.16 * env_intensity;

        // Crisp directional Fresnel rim light (separates character silhouette from dark industrial backgrounds)
        float rim_f = pow(clamp(1.0 - ndotv, 0.0, 1.0), 3.1);
        float rim_dir = smoothstep(-0.25, 0.55, raw_ndl);
        vec3 rim_col = mix(pcs.scene.sun_color.rgb, vec3(0.68, 0.85, 1.0), 0.35);
        vec3 endfield_rim = rim_col * rim_f * rim_dir * rim_str * mix(0.45, 1.0, ao) * 0.85;

        hdr_color = hdr_color + sss_glow + cool_lift + endfield_rim;
    } else if (shading_style == 2 && is_grid < 0.5) {
        // --- STYLE 2: Genshin Impact (Console-Grade Decoupled Pipeline) ---
        // Architecture from miHoYo's PlayStation/GDC talk:
        //   1) Environment (`!is_character`): Energy-conserving Stylized PBR + cool sky shadow lift
        //   2) Character (`is_character`):    Calibrated Multi-Stop Genshin Shadow Ramp + warm SSS
        //      terminator + hair angel-ring + tight edge rim (strictly < 1.0 linear so skin never blows out!)
        bool is_character = (pcs.clearcoat_params.w > 0.5);
        float thresh = pcs.scene.style_params.y;
        float feather = max(pcs.scene.style_params.z, 0.015);
        float rim_str = pcs.scene.style_params.w;

        if (!is_character) {
            // Stylized PBR Environment: keep physical /PI energy conservation so stone & grass never overexpose,
            // while lifting shadowed crevices with a clean Teyvat sky-blue tint!
            float shadow_mask = 1.0 - clamp(ndotl * shadow * 1.25, 0.0, 1.0);
            vec3 sky_lift = albedo * pcs.scene.shadow_tint_outline.rgb * shadow_mask * (1.0 - metallic) * 0.11 * env_intensity;
            hdr_color = hdr_color * 0.88 + sky_lift;
        } else {
            // Genshin Impact Character Material ID Shading (`mat_class`: 0 = Matte Cloth, 1 = Face/Skin, 2 = Hair, 3 = Metal/Leather)
            // High-key, bright, matte 2D-illustration aesthetic (zero plastic shine, zero muddy SSAO, clean SDF-style face!)
            float lit_energy = clamp(pcs.scene.sun_dir_intensity.w * 0.30 + env_intensity * 0.18, 0.78, 0.96);
            vec3 lit_col = albedo * mix(vec3(1.0), pcs.scene.sun_color.rgb, 0.08);

            // NiloCat / JasonMa / Genshin Screen-Space Depth-Offset Rim Light:
            // Samples linear depth offset along screen-space light direction for crisp, uniform-width anime rim!
            vec4 clip_cur = pcs.scene.view_proj * vec4(v_world_pos, 1.0);
            vec4 clip_lit = pcs.scene.view_proj * vec4(v_world_pos + L * 0.15, 1.0);
            vec2 ndc_cur = clip_cur.xy / max(clip_cur.w, 1e-4);
            vec2 ndc_lit = clip_lit.xy / max(clip_lit.w, 1e-4);
            vec2 rim_dir_ndc = ndc_lit - ndc_cur;
            float rlen = length(rim_dir_ndc);
            vec2 rim_dir_uv = (rlen > 1e-5) ? (rim_dir_ndc / rlen) : vec2(1.0, 0.0);
            // Convert NDC direction (+Y up) to Vulkan screen UV direction (+Y down)
            rim_dir_uv.y = -rim_dir_uv.y;
            float rim_px = mix(2.2, 3.0, clamp(rim_str, 0.0, 1.0));
            vec2 off_uv = clamp(screen_uv + rim_dir_uv * rim_px * pcs.scene.screen_params.xy, vec2(0.0), vec2(1.0));
            float off_lin_depth = textureLod(u_ssao_map, off_uv, 0.0).g;
            float depth_rim_mask = smoothstep(0.08, 0.26, off_lin_depth - my_lin_depth);

            if (mat_class == 1) {
                // --- GENSHIN SDF-STYLE FACE / SKIN SHADER ---
                // Project face normal onto the horizontal XZ plane (zero Y/nose/chin bumps!)
                // -> produces the iconic Genshin ultra-clean vertical left/right face shadow split!
                vec3 horiz_n = normalize(vec3(N.x, 0.0, N.z + 0.45 * (V.z >= 0.0 ? 1.0 : -1.0)));
                vec3 horiz_l = normalize(vec3(L.x, 0.0, L.z));
                float face_half_l = dot(horiz_n, horiz_l) * 0.5 + 0.5;
                float face_ramp = smoothstep(0.45, 0.54, face_half_l);

                // Warm luminous rosy-peach skin shadow (NEVER muddy grey/purple!) + ZERO self-shadow / SSAO / specular!
                vec3 warm_skin_shadow = albedo * vec3(0.95, 0.79, 0.76);
                vec3 face_diff = mix(warm_skin_shadow, lit_col, face_ramp);

                // Crisp Depth-Rim along the sunlit cheek/ear silhouette
                vec3 cel_rim = vec3(1.0, 0.96, 0.90) * depth_rim_mask * rim_str * 0.22;

                hdr_color = face_diff * lit_energy + cel_rim + albedo * emissive;
            } else {
                float raw_ndl = dot(N, L);
                float half_l = raw_ndl * 0.5 + 0.5;
                // Keep character cel boundary clean & painterly (gentle shadow hint, no jagged dark self-shadow blotches)
                float cel_val = min(half_l, mix(0.72, 1.0, shadow));
                float cel_ramp = smoothstep(thresh - feather, thresh + feather, cel_val);

                // Clean airy Genshin Shadow Ramp (warm rose-lavender shadow + soft coral SSS terminator)
                vec3 shadow_tint = pcs.scene.shadow_tint_outline.rgb;
                vec3 shadow_col = albedo * shadow_tint;

                float term_band = (1.0 - abs(cel_ramp * 2.0 - 1.0)) * (1.0 - metallic);
                vec3 cel_diff = mix(shadow_col, lit_col, cel_ramp)
                    + albedo * vec3(0.22, 0.08, 0.04) * term_band * 0.28;

                // Strictly matte cloth (ZERO plastic specular!); delicate hair sheen ONLY on hair; metal glint ONLY on true metal!
                vec3 cel_spec = vec3(0.0);
                vec3 metal_refl = vec3(0.0);
                vec3 sun_tint = mix(vec3(1.0), pcs.scene.sun_color.rgb, 0.35);

                if (mat_class == 2) {
                    // Subtle warm Kajiya-Kay Hair Angel-Ring (ONLY on hair!)
                    vec3 ref_axis = (abs(N.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
                    vec3 strand_t = normalize(cross(N, ref_axis) + N * 0.12);
                    float tdoth = dot(strand_t, H);
                    float sin_th = sqrt(max(1.0 - tdoth * tdoth, 0.0));
                    float angel_ring = smoothstep(0.70, 0.84, pow(sin_th, 44.0)) * smoothstep(0.30, 0.68, half_l);
                    cel_spec = mix(albedo, sun_tint, 0.45) * angel_ring * 0.14;
                } else if (mat_class == 3 && metallic > 0.45) {
                    float ndoth = max(dot(N, H), 0.0);
                    float spec_exp = mix(96.0, 24.0, roughness);
                    float spec_step = smoothstep(0.52, 0.64, pow(ndoth, spec_exp));
                    cel_spec = mix(sun_tint, albedo, metallic) * spec_step * 0.35;
                    metal_refl = min(base_spec_ibl * metallic * env_intensity * 0.35, vec3(0.50));
                }

                // Crisp uniform-width Screen-Space Depth-Rim (NiloCat / Genshin signature!)
                vec3 cel_rim = mix(albedo, vec3(1.0, 0.97, 0.90), 0.65) * depth_rim_mask * rim_str * 0.34;

                // Keep anime characters spotless (no muddy dark SSAO smudges on white lace or skin!)
                hdr_color = cel_diff * lit_energy * mix(0.96, 1.0, ao)
                    + cel_spec
                    + cel_rim
                    + metal_refl
                    + albedo * emissive;
            }
        }
    }

    out_color = vec4(hdr_color, 1.0);
}

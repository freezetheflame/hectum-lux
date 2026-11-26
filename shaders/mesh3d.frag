#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

const float PI = 3.14159265359;

// Hardware depth-comparison shadow map (`VK_COMPARE_OP_LESS_OR_EQUAL` + bilinear 2x2 PCF).
layout(set = 0, binding = 0) uniform sampler2DShadow u_shadow_map;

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
    vec4 sun_dir_intensity;
    vec4 sun_color;
    vec4 sky_ambient;
    vec4 ground_ambient;
    vec4 render_params; // x = shadow_softness, y = shadows_enabled, z = debug_mode, w = z_near
};

layout(push_constant, scalar) uniform MeshPushConstants {
    SceneDataBuffer scene;
    VertexBuffer vertex_buffer;
    mat4 model;
    vec4 base_color_metallic;
    vec4 material_params; // x = roughness, y = is_grid, z = emissive, w = pattern_id
} pcs;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec3 v_local_pos;

layout(location = 0) out vec4 out_color;

// 12-tap Poisson disk for smooth, noise-free soft studio shadow penumbra.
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

// 3D value noise for seamless procedural carved Carrara marble veins (zero UVs required!).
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
        // 3D Carved Carrara / Gold-Veined Marble
        float turb = fbm3d(local_pos * 3.4);
        float vein = abs(sin((local_pos.x * 3.2 + local_pos.y * 2.1 + local_pos.z * 1.6) + turb * 5.5));
        float dark_vein = pow(1.0 - vein, 7.0);
        float fine_vein = pow(1.0 - abs(sin(local_pos.y * 9.0 + turb * 9.0)), 12.0);
        vec3 vein_col = base_color * 0.22 + vec3(0.05, 0.06, 0.08);
        roughness = clamp(roughness + dark_vein * 0.18, 0.05, 1.0);
        return mix(base_color, vein_col, clamp(dark_vein * 0.85 + fine_vein * 0.35, 0.0, 1.0));
    } else if (pattern_id == 2) {
        // Crisp 3D Spatial Checkerboard (anti-aliased via screen-space derivatives)
        vec3 scaled = local_pos * 5.0;
        vec3 fw = max(fwidth(scaled), vec3(1e-4));
        vec3 tri = (abs(fract(scaled * 0.5) - 0.5) - 0.25) / fw;
        vec3 s = clamp(tri, -0.5, 0.5) * 2.0;
        float checker = 0.5 + 0.5 * s.x * s.y * s.z;
        return mix(base_color * 0.24, base_color, checker);
    } else if (pattern_id == 3) {
        // Anodized Contour Topographic Bands
        float y_scaled = local_pos.y * 14.0;
        float fw = max(fwidth(y_scaled), 1e-3);
        float stripe = smoothstep(0.0, fw * 1.5, abs(fract(y_scaled) - 0.5) - 0.08);
        return mix(vec3(0.95, 0.78, 0.32), base_color, stripe);
    }
    return base_color;
}

vec3 eval_studio_grid(vec3 base_floor, vec3 world_pos) {
    vec2 coord = world_pos.xz;
    vec2 deriv = fwidth(coord);

    vec2 grid1 = abs(fract(coord - 0.5) - 0.5) / max(deriv, vec2(1e-4));
    float line1 = 1.0 - min(min(grid1.x, grid1.y), 1.0);

    vec2 coord5 = coord * 0.2;
    vec2 deriv5 = fwidth(coord5);
    vec2 grid5 = abs(fract(coord5 - 0.5) - 0.5) / max(deriv5, vec2(1e-4));
    float line5 = 1.0 - min(min(grid5.x, grid5.y), 1.0);

    float axis_z = 1.0 - min(abs(coord.x) / max(deriv.x * 1.6, 1e-4), 1.0);
    float axis_x = 1.0 - min(abs(coord.y) / max(deriv.y * 1.6, 1e-4), 1.0);

    float dist = length(world_pos.xz);
    float fade = exp(-dist * 0.055);

    vec3 col = base_floor;
    col = mix(col, vec3(0.08, 0.11, 0.16), line1 * 0.55 * fade);
    col = mix(col, vec3(0.16, 0.22, 0.32), line5 * 0.85 * fade);
    col = mix(col, vec3(0.65, 0.14, 0.18), axis_x * 0.90 * fade);
    col = mix(col, vec3(0.14, 0.36, 0.78), axis_z * 0.90 * fade);
    return col;
}

// Evaluates Percentage-Closer Filtered (PCF) soft directional shadow visibility in [0.0..1.0].
float compute_shadow_factor(vec3 world_pos, vec3 N, vec3 L) {
    if (pcs.scene.render_params.y < 0.5) {
        return 1.0;
    }

    // Slope-scaled normal offset bias prevents "Shadow Acne" stripes on grazing curved surfaces!
    float sin_theta = sqrt(max(1.0 - max(dot(N, L), 0.0) * max(dot(N, L), 0.0), 0.0));
    vec3 biased_pos = world_pos + N * (0.006 + 0.014 * sin_theta);

    vec4 light_clip = pcs.scene.light_view_proj * vec4(biased_pos, 1.0);
    vec3 light_ndc = light_clip.xyz / light_clip.w;

    // Matches Pass 0 negative-height viewport: X in [-1,1]->[0,1], Y in [+1,-1]->[0,1]
    vec2 shadow_uv = vec2(light_ndc.x * 0.5 + 0.5, 0.5 - light_ndc.y * 0.5);
    float receiver_z = light_ndc.z - 0.0006;

    if (receiver_z <= 0.0 || receiver_z >= 1.0) {
        return 1.0;
    }

    float softness = pcs.scene.render_params.x;
    vec2 texel_size = 1.0 / vec2(textureSize(u_shadow_map, 0));
    vec2 radius_uv = texel_size * (0.6 + softness * 1.4);

    // Per-pixel random rotation angle breaks regular PCF banding into smooth penumbra.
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

void main() {
    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(pcs.scene.camera_pos.xyz - v_world_pos);
    vec3 L = normalize(pcs.scene.sun_dir_intensity.xyz);
    vec3 H = normalize(V + L);

    int debug_mode = int(pcs.scene.render_params.z + 0.5);

    // Educational CG Debug Views!
    if (debug_mode == 1) {
        // World-space surface normals mapped from [-1, +1] -> [0, 1] RGB
        vec3 n_vis = N * 0.5 + 0.5;
        // Convert display RGB to linear so sRGB swapchain shows exact intuitive [0..1] colors
        out_color = vec4(pow(clamp(n_vis, 0.0, 1.0), vec3(2.2)), 1.0);
        return;
    }

    float shadow = compute_shadow_factor(v_world_pos, N, L);

    if (debug_mode == 2) {
        // Pure Shadow Factor & NdotL Mask inspection
        float shade = mix(0.06, 1.0, shadow) * (0.25 + 0.75 * max(dot(N, L), 0.0));
        out_color = vec4(vec3(shade), 1.0);
        return;
    }

    if (debug_mode == 3) {
        // Linearized distance from camera visualization
        float dist = length(pcs.scene.camera_pos.xyz - v_world_pos);
        float norm_d = clamp(1.0 - dist / 16.0, 0.0, 1.0);
        vec3 depth_col = mix(vec3(0.02, 0.05, 0.14), vec3(0.25, 0.92, 0.98), norm_d * norm_d);
        out_color = vec4(depth_col, 1.0);
        return;
    }

    vec3 albedo = pcs.base_color_metallic.rgb;
    float metallic = clamp(pcs.base_color_metallic.a, 0.0, 1.0);
    float roughness = clamp(pcs.material_params.x, 0.05, 1.0);
    float is_grid = pcs.material_params.y;
    float emissive = pcs.material_params.z;
    int pattern_id = int(pcs.material_params.w + 0.5);

    if (is_grid > 0.5) {
        albedo = eval_studio_grid(albedo, v_world_pos);
    } else {
        albedo = eval_surface_pattern(albedo, pattern_id, v_local_pos, roughness);
    }

    // Cook-Torrance microfacet BRDF modulated by real-time PCF soft shadow factor
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float NDF = distribution_ggx(N, H, roughness);
    float ndotv = max(dot(N, V), 0.001);
    float ndotl = max(dot(N, L), 0.0);
    float G = geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
    vec3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);

    vec3 specular = (NDF * G * F) / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);

    vec3 sun_radiance = pcs.scene.sun_color.rgb * pcs.scene.sun_dir_intensity.w;
    vec3 direct_light = (kD * albedo / PI + specular) * sun_radiance * ndotl * shadow;

    // Ground contact ambient darkening near y = 0 + hemisphere sky/ground irradiance
    float hemi_factor = N.y * 0.5 + 0.5;
    vec3 ambient_irradiance = mix(pcs.scene.ground_ambient.rgb, pcs.scene.sky_ambient.rgb, hemi_factor);
    vec3 ambient_diffuse = kD * albedo * ambient_irradiance;
    vec3 rim_env = fresnel_schlick(ndotv, F0) * pcs.scene.sky_ambient.rgb * (1.0 - roughness * 0.7) * (0.35 + 0.65 * shadow);

    vec3 hdr_color = direct_light + ambient_diffuse + rim_env + albedo * emissive;
    vec3 ldr_linear = aces_tonemap(hdr_color);

    if (is_grid > 0.5) {
        float dist = length(v_world_pos.xz);
        float fog = clamp(1.0 - exp(-dist * dist * 0.0012), 0.0, 1.0);
        ldr_linear = mix(ldr_linear, pcs.scene.ground_ambient.rgb * 0.35, fog);
    }

    out_color = vec4(ldr_linear, 1.0);
}

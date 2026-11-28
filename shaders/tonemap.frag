#version 460
#extension GL_EXT_scalar_block_layout : require

layout(set = 0, binding = 0) uniform sampler2D u_hdr_scene;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;
layout(set = 0, binding = 2) uniform sampler2D u_depth;

layout(push_constant, scalar) uniform TonemapPush {
    vec4 params;       // x = exposure, y = bloom_intensity, z = bloom_enabled, w = debug_mode
    vec4 lens_params;  // x = vignette, y = dof_strength, z = focus_dist, w = dof_active (0 in PT)
    vec4 style_params; // x = tonemap_mode (0 = ACES Filmic, 1 = GT Anime Filmic)
} pcs;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const vec2 BOKEH_8[8] = vec2[](
    vec2( 1.000,  0.000),
    vec2( 0.707,  0.707),
    vec2( 0.000,  1.000),
    vec2(-0.707,  0.707),
    vec2(-1.000,  0.000),
    vec2(-0.707, -0.707),
    vec2( 0.000, -1.000),
    vec2( 0.707, -0.707)
);

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Gran Turismo / Uchimura (2017) Anime-Friendly Filmic Tonemapper:
// Preserves crisp skin tones & vibrant anime hues without ACES's chalky highlight desaturation!
float gt_tonemap_scalar(float x) {
    const float P = 1.0;  // max display brightness
    const float a = 1.0;  // contrast
    const float m = 0.22; // linear section start
    const float l = 0.40; // linear section length
    const float c = 1.33; // black tightness
    const float b = 0.0;  // pedestal

    float l0 = ((P - m) * l) / a;
    float S0 = m + l0;
    float S1 = m + a * l0;
    float C2 = (a * P) / (P - S1);
    float CP = -C2 / P;

    float w0 = 1.0 - smoothstep(0.0, m, x);
    float w2 = step(m + l0, x);
    float w1 = 1.0 - w0 - w2;

    float T = m * pow(max(x, 0.0) / m, c) + b;
    float L = m + a * (x - m);
    float S = P - (P - S1) * exp(CP * (x - S0));
    return clamp(T * w0 + L * w1 + S * w2, 0.0, 1.0);
}

vec3 gt_tonemap(vec3 x) {
    vec3 mapped = vec3(
        gt_tonemap_scalar(x.r),
        gt_tonemap_scalar(x.g),
        gt_tonemap_scalar(x.b)
    );
    // Subtle Genshin-style vibrance boost on midtones without clipping already-saturated colors
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    float max_c = max(mapped.r, max(mapped.g, mapped.b));
    float min_c = min(mapped.r, min(mapped.g, mapped.b));
    float sat = max_c - min_c;
    float vibrance = 0.10 * (1.0 - sat);
    return clamp(mix(vec3(luma), mapped, 1.0 + vibrance), 0.0, 1.0);
}

float linearize_depth(float z_ndc) {
    const float z_near = 0.1;
    const float z_far = 250.0;
    return (z_near * z_far) / max(z_far - z_ndc * (z_far - z_near), 1e-4);
}

void main() {
    vec3 hdr = textureLod(u_hdr_scene, v_uv, 0.0).rgb;

    // Debug X-Ray views bypass bloom, DoF, vignette & exposure so raw passes stay exact!
    if (pcs.params.w > 0.5) {
        out_color = vec4(hdr, 1.0);
        return;
    }

    // Optional Camera Depth-of-Field (8-tap bokeh disc blur outside focal plane)
    float dof_strength = pcs.lens_params.y * pcs.lens_params.w;
    if (dof_strength > 0.01) {
        float raw_z = textureLod(u_depth, v_uv, 0.0).r;
        float dist = linearize_depth(raw_z);
        float focus_dist = max(pcs.lens_params.z, 0.5);
        float coc = clamp(abs(dist - focus_dist) / max(focus_dist * 0.75, 0.6), 0.0, 1.0) * dof_strength;
        if (coc > 0.02) {
            vec2 texel = 1.0 / vec2(textureSize(u_hdr_scene, 0));
            vec2 radius = texel * (coc * 6.5);
            vec3 acc = hdr;
            for (int i = 0; i < 8; ++i) {
                acc += textureLod(u_hdr_scene, v_uv + BOKEH_8[i] * radius, 0.0).rgb;
            }
            hdr = acc / 9.0;
        }
    }

    if (pcs.params.z > 0.5) {
        vec3 bloom = textureLod(u_bloom, v_uv, 0.0).rgb;
        hdr += bloom * pcs.params.y;
    }

    vec3 exposed = hdr * max(pcs.params.x, 0.05);
    vec3 ldr = (pcs.style_params.x > 0.5)
        ? gt_tonemap(exposed)
        : aces_tonemap(exposed);

    // Subtle photographic lens vignette
    float vig_str = clamp(pcs.lens_params.x, 0.0, 1.0);
    if (vig_str > 0.001) {
        vec2 centered = (v_uv - 0.5) * vec2(1.42, 1.0);
        float vig = 1.0 - smoothstep(0.42, 1.28, length(centered)) * vig_str * 0.65;
        ldr *= vig;
    }

    out_color = vec4(ldr, 1.0);
}

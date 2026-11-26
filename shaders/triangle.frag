#version 460

// Smoothly interpolated across the triangle interior by the hardware rasterizer
// using barycentric coordinates (lambda_0 * c_0 + lambda_1 * c_1 + lambda_2 * c_2).
layout(location = 0) in vec3 v_color;

// Output linear-space RGBA color to attachment 0 (`B8G8R8A8_SRGB`).
// GPU ROP hardware automatically encodes linear -> sRGB when writing to the swapchain.
layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(v_color, 1.0);
}

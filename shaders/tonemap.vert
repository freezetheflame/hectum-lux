#version 460

layout(location = 0) out vec2 v_uv;

void main() {
    // Full-screen triangle covering clip-space [-1, 1] with zero vertex buffer fetches.
    // Vulkan's positive-height viewport maps clip Y=-1 to top (UV.y=0) and Y=+1 to bottom (UV.y=1).
    vec2 pos = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    v_uv = pos * 0.5 + 0.5;
}

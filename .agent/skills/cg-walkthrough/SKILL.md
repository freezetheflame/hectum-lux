---
name: cg-walkthrough
description: Generate a structured learning walkthrough after completing a milestone, explaining the GPU pipeline stages touched, math formulas, Rust design choices vs C++, and a RenderDoc inspection checklist.
---

# Milestone CG & Rust Walkthrough

Generate a concise Markdown document saved under `docs/walkthroughs/M<N>_<topic>.md` containing:

1. **Pipeline Data Flow**: Trace how bytes moved from CPU structs -> GPU Buffers/Images -> Shader Stages -> Screen in this milestone.
2. **Core CG Principles & Math**: Explain the key graphics theory implemented (e.g., coordinate spaces, memory barriers, barycentric interpolation, depth test) without fluff.
3. **Rust vs. C++ Design Notes**: Highlight 2–3 notable Rust design choices made in this milestone (e.g., how `Drop` order or `ManuallyDrop` prevented a Vulkan resource leak, or how `unsafe` was isolated) compared to how C++ typically solves it.
4. **RenderDoc Inspection Checklist**: Give the user 3 specific things to click and verify in RenderDoc (e.g., Event Browser draw call, Mesh Viewer post-VS coordinates, Texture Viewer depth attachment) to confirm the theory with their own eyes.

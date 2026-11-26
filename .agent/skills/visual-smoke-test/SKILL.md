---
name: visual-smoke-test
description: Capture a rendered frame as a PNG screenshot and visually inspect it for graphics bugs like black screens, inverted winding order, broken depth testing, or color space issues.
---

# Visual Smoke Test Workflow

Use this skill after any change that affects rendered pixels:

1. **Capture Frame**: Run the renderer with the screenshot dump flag (e.g., `cargo run -- --frames 3 --screenshot artifacts/latest_frame.png`) which copies the rendered image to a host-visible buffer and saves it as PNG.
2. **Inspect Image**: Read `artifacts/latest_frame.png` and verify against the expected milestone visual target:
   - Is the clear color / background correct (no accidental black screen or sRGB gamma washout)?
   - Are geometry silhouettes, winding order, and depth occlusion visually accurate?
   - Are there any flickering, NaN pixels, or UV inversion artifacts?
3. **Report**: Summarize what is visible in the frame and confirm pass/fail before concluding the task.

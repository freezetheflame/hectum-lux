use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

/// Decoded linear floating-point RGBA32F equirectangular environment panorama.
pub struct HdrImage {
    pub width: u32,
    pub height: u32,
    /// Linear HDR `[R, G, B, 1.0]` pixels (`width * height` elements).
    pub pixels_rgba32f: Vec<[f32; 4]>,
}

pub fn resolve_env_path(file_name: &str) -> Result<PathBuf> {
    let direct = Path::new(file_name);
    if direct.exists() {
        return Ok(direct.to_path_buf());
    }

    let workspace_candidate = Path::new("assets").join("env").join(file_name);
    if workspace_candidate.exists() {
        return Ok(workspace_candidate);
    }

    if let Ok(exe_path) = env::current_exe() {
        if let Some(root_dir) = exe_path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
        {
            let exe_candidate = root_dir.join("assets").join("env").join(file_name);
            if exe_candidate.exists() {
                return Ok(exe_candidate);
            }
        }
    }

    bail!("could not find HDR environment file '{file_name}' under 'assets/env/'")
}

/// Pure-Rust decoder for Greg Ward's Radiance `.hdr` (`#?RADIANCE` / `#?RGBE`) format,
/// supporting adaptive scanline Run-Length Encoding (RLE) and RGBE shared-exponent unpacking.
pub fn load_radiance_hdr(file_name: &str) -> Result<HdrImage> {
    let path = resolve_env_path(file_name)?;
    let bytes = fs::read(&path)
        .with_context(|| format!("failed to read HDR file '{}'", path.display()))?;

    let mut cursor = 0usize;

    // 1. Read ASCII header lines until an empty line (`\n\n`).
    loop {
        let line = read_ascii_line(&bytes, &mut cursor)
            .ok_or_else(|| anyhow!("unexpected EOF in HDR header '{}'", path.display()))?;
        if line.is_empty() {
            break;
        }
    }

    // 2. Read resolution line, typically `-Y <height> +X <width>`.
    let res_line = read_ascii_line(&bytes, &mut cursor)
        .ok_or_else(|| anyhow!("missing resolution line in HDR '{}'", path.display()))?;
    let parts: Vec<&str> = res_line.split_whitespace().collect();
    if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
        bail!(
            "unsupported HDR orientation '{}' in '{}' (expected '-Y <H> +X <W>')",
            res_line,
            path.display()
        );
    }
    let height: usize = parts[1].parse().context("invalid HDR height")?;
    let width: usize = parts[3].parse().context("invalid HDR width")?;
    if width == 0 || height == 0 {
        bail!("zero-sized HDR image '{}'", path.display());
    }

    let mut pixels_rgba32f = Vec::with_capacity(width * height);
    let mut scanline = vec![[0u8; 4]; width];

    // 3. Decode scanlines (adaptive RLE when width in 8..=0x7fff and header is [2, 2, hi, lo]).
    for _y in 0..height {
        if cursor + 4 > bytes.len() {
            bail!("unexpected EOF reading HDR scanline in '{}'", path.display());
        }

        let b0 = bytes[cursor];
        let b1 = bytes[cursor + 1];
        let b2 = bytes[cursor + 2];
        let b3 = bytes[cursor + 3];

        let is_new_rle =
            (8..=0x7fff).contains(&width) && b0 == 2 && b1 == 2 && (((b2 as usize) << 8) | (b3 as usize)) == width;

        if is_new_rle {
            cursor += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < width {
                    if cursor >= bytes.len() {
                        bail!("unexpected EOF in HDR RLE stream");
                    }
                    let code = bytes[cursor] as usize;
                    cursor += 1;
                    if code > 128 {
                        // Run of identical byte values
                        let count = code - 128;
                        if cursor >= bytes.len() || x + count > width {
                            bail!("corrupt RLE run in HDR '{}'", path.display());
                        }
                        let val = bytes[cursor];
                        cursor += 1;
                        for item in scanline.iter_mut().skip(x).take(count) {
                            item[ch] = val;
                        }
                        x += count;
                    } else {
                        // Literal sequence of `code` bytes
                        let count = code;
                        if count == 0 || cursor + count > bytes.len() || x + count > width {
                            bail!("corrupt RLE literal span in HDR '{}'", path.display());
                        }
                        for (i, item) in scanline.iter_mut().skip(x).take(count).enumerate() {
                            item[ch] = bytes[cursor + i];
                        }
                        cursor += count;
                        x += count;
                    }
                }
            }
        } else {
            // Uncompressed flat RGBE scanline
            let needed = width * 4;
            if cursor + needed > bytes.len() {
                bail!("unexpected EOF in uncompressed HDR scanline");
            }
            for (x, item) in scanline.iter_mut().enumerate() {
                let base = cursor + x * 4;
                *item = [
                    bytes[base],
                    bytes[base + 1],
                    bytes[base + 2],
                    bytes[base + 3],
                ];
            }
            cursor += needed;
        }

        for &[r, g, b, e] in &scanline {
            pixels_rgba32f.push(rgbe_to_linear_rgba(r, g, b, e));
        }
    }

    log::info!(
        "Loaded Radiance HDR '{}': {}x{} ({} float texels)",
        file_name,
        width,
        height,
        pixels_rgba32f.len()
    );

    Ok(HdrImage {
        width: width as u32,
        height: height as u32,
        pixels_rgba32f,
    })
}

#[inline]
fn rgbe_to_linear_rgba(r: u8, g: u8, b: u8, e: u8) -> [f32; 4] {
    if e == 0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    // Radiance RGBE shared exponent: value = (mantissa + 0.5) / 256.0 * 2^(e - 128)
    let scale = f32::exp2(f32::from(e) - 128.0 - 8.0);
    // Clamp extreme solar disk spikes (> 60.0) so finite-sample GGX importance sampling stays firefly-free!
    let max_hdr = 60.0_f32;
    [
        ((f32::from(r) + 0.5) * scale).min(max_hdr),
        ((f32::from(g) + 0.5) * scale).min(max_hdr),
        ((f32::from(b) + 0.5) * scale).min(max_hdr),
        1.0,
    ]
}

fn read_ascii_line<'a>(bytes: &'a [u8], cursor: &mut usize) -> Option<&'a str> {
    if *cursor >= bytes.len() {
        return None;
    }
    let start = *cursor;
    while *cursor < bytes.len() && bytes[*cursor] != b'\n' {
        *cursor += 1;
    }
    let mut end = *cursor;
    if *cursor < bytes.len() && bytes[*cursor] == b'\n' {
        *cursor += 1;
    }
    if end > start && bytes[end - 1] == b'\r' {
        end -= 1;
    }
    std::str::from_utf8(&bytes[start..end]).ok()
}

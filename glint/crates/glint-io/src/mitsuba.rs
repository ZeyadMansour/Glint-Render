//! Export a Glint scene for Mitsuba 3 (reference renders of glTF scenes).
//!
//! Writes a directory with one OBJ per material (per-corner `v/vt/vn`, so triangle
//! corners are not shared), one PNG per base-colour texture (sRGB, the texture size
//! Glint samples), and `scene.json` with the material table. The Python side
//! (`tests/scripts/render_mitsuba_scene.py`) builds the Mitsuba scene from it.
//!
//! Only diffuse materials are exported faithfully: Mitsuba's principled and GGX
//! models are not Glint's, so comparisons use `--diffuse-only` renders on both sides.

use std::{fmt::Write as _, fs, path::Path};

use crate::IoError;
use glint_core::{Scene, math::*, settings::TEXTURE_SIZE_PX};

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    crate::linear_to_srgb(c)
}

/// Write `scene` (triangles, materials, base-colour textures, camera, environment)
/// into `dir`. Spheres and instances are not exported (not used by glTF scenes).
pub fn export(
    scene: &Scene,
    dir: impl AsRef<Path>,
    width: u32,
    height: u32,
) -> Result<(), IoError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    // Base-colour textures as PNG. A material's factor is folded into its texture in
    // linear light (as Glint does at shading time), so Mitsuba needs no scale term;
    // textures are therefore written per material.
    let size = TEXTURE_SIZE_PX;
    let mut texture_file = vec![None; scene.materials.len()];
    for (m, mat) in scene.materials.iter().enumerate() {
        let Some(tex) = mat.base_tex else { continue };
        let factor = mat.albedo;
        let src = &scene.base_textures[tex as usize];
        let scaled: Vec<u8> = src
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| {
                let mut out = [0u8, 0, 0, px[3]];
                for c in 0..3 {
                    let lin = srgb_to_linear(px[c] as f32 / 255.0) * factor[c];
                    out[c] = (linear_to_srgb(lin.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
                }
                out
            })
            .collect();
        let name = format!("base_m{m}.png");
        image::save_buffer(
            dir.join(&name),
            &scaled,
            size,
            size,
            image::ColorType::Rgba8,
        )
        .map_err(|e| IoError::Format(e.to_string()))?;
        texture_file[m] = Some(name);
    }
    // Group triangles by material and write one OBJ per material.
    let mut by_material: Vec<Vec<usize>> = vec![Vec::new(); scene.materials.len()];
    for (i, t) in scene.triangles.iter().enumerate() {
        by_material[t.material as usize].push(i);
    }
    let mut json_mats = Vec::new();
    for (m, tris) in by_material.iter().enumerate() {
        if tris.is_empty() {
            continue;
        }
        let mat = &scene.materials[m];
        let mut obj = String::new();
        for &ti in tris {
            let t = &scene.triangles[ti];
            let flat = normalize(cross(sub(t.v[1], t.v[0]), sub(t.v[2], t.v[0])));
            let uv = t.uv.unwrap_or([[0.0, 0.0]; 3]);
            for k in 0..3 {
                let p = t.v[k];
                let n = t.n.map_or(flat, |n| normalize(n[k]));
                let _ = writeln!(obj, "v {:.7} {:.7} {:.7}", p[0], p[1], p[2]);
                // glTF UVs have v = 0 at the top row; Mitsuba's bitmap lookup needs v flipped.
                let _ = writeln!(obj, "vt {:.7} {:.7}", uv[k][0], 1.0 - uv[k][1]);
                let _ = writeln!(obj, "vn {:.7} {:.7} {:.7}", n[0], n[1], n[2]);
            }
        }
        // Triangle t uses vertices 3t+1..3t+3 (OBJ indices are 1-based).
        for ti in 0..tris.len() {
            let b = 3 * ti + 1;
            let _ = writeln!(
                obj,
                "f {b}/{b}/{b} {}/{}/{} {}/{}/{}",
                b + 1,
                b + 1,
                b + 1,
                b + 2,
                b + 2,
                b + 2
            );
        }
        let file = format!("material_{m}.obj");
        fs::write(dir.join(&file), obj)?;
        let base = texture_file[m]
            .as_ref()
            .map_or("null".to_string(), |f| format!("\"{f}\""));
        json_mats.push(format!(
            "{{\"index\":{m},\"obj\":\"{file}\",\"albedo\":[{:?},{:?},{:?}],\"base_texture\":{base},\"emission\":[{:?},{:?},{:?}],\"metallic\":{:?},\"roughness\":{:?},\"specular\":{:?}}}",
            mat.albedo[0], mat.albedo[1], mat.albedo[2], mat.emission[0], mat.emission[1], mat.emission[2],
            mat.metallic, mat.roughness, mat.specular
        ));
    }
    let cam = &scene.camera;
    let json = format!(
        "{{\"width\":{},\"height\":{},\"camera\":{{\"origin\":[{:?},{:?},{:?}],\"target\":[{:?},{:?},{:?}],\"up\":[{:?},{:?},{:?}],\"vfov_deg\":{:?}}},\"environment\":[{:?},{:?},{:?}],\"materials\":[{}]}}\n",
        width,
        height,
        cam.origin[0],
        cam.origin[1],
        cam.origin[2],
        cam.target[0],
        cam.target[1],
        cam.target[2],
        cam.up[0],
        cam.up[1],
        cam.up[2],
        cam.vfov_deg,
        scene.environment[0],
        scene.environment[1],
        scene.environment[2],
        json_mats.join(",")
    );
    fs::write(dir.join("scene.json"), json)?;
    Ok(())
}

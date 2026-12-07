//! glTF import integration test. Runs on `tests/assets/DamagedHelmet.glb`
//! (fetch with `tests/scripts/fetch_assets.sh`); skipped when it is absent,
//! unless `GLINT_REQUIRE_ASSETS=1` (set in CI when the assets are present).

use std::path::PathBuf;

fn helmet() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/assets/DamagedHelmet.glb");
    if p.exists() {
        return Some(p);
    }
    assert!(
        std::env::var("GLINT_REQUIRE_ASSETS").as_deref() != Ok("1"),
        "GLINT_REQUIRE_ASSETS=1 but {} is missing",
        p.display()
    );
    eprintln!("skipping: run tests/scripts/fetch_assets.sh");
    None
}

#[test]
fn damaged_helmet_loads_with_expected_geometry() {
    let Some(path) = helmet() else { return };
    let g = glint_io::gltf::load(&path).unwrap();
    // 46,356 indices = 15,452 triangles (the sample has no separate index stream to drop).
    let n = g.scene.triangles.len();
    assert_eq!(n, 15_452, "triangle count");
    // Metallic-roughness factors are read (the helmet is a metal).
    assert!(g.scene.materials.iter().any(|m| m.metallic > 0.5));
    // Its emissive factor is multiplied by an emissive texture, which is now sampled.
    assert!(
        g.scene
            .materials
            .iter()
            .any(|m| m.emissive_tex.is_some() && m.emission.iter().any(|&e| e > 0.0))
    );
    assert!(!g.scene.emissive_textures.is_empty());
    for c in 0..3 {
        assert!(g.bounds_min[c].is_finite() && g.bounds_max[c] > g.bounds_min[c]);
    }
}

#[test]
fn framed_helmet_has_a_single_overhead_emitter() {
    let Some(path) = helmet() else { return };
    let mut g = glint_io::gltf::load(&path).unwrap();
    g.frame(4.0, 0.05);
    let gpu = g.scene.to_gpu();
    // The overhead quad (two triangles) plus the helmet's emissive panels.
    assert!(
        gpu.emitters.len() >= 2 + 1000,
        "emitters {}",
        gpu.emitters.len()
    );
    assert!(gpu.light_area > 0.0);
}

/// Sponza (Khronos sample): 25 materials, textured with base colour and
/// metallic-roughness maps, one mesh. Skipped unless the assets are fetched.
#[test]
fn sponza_loads_with_textures() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/assets/Sponza/Sponza.gltf");
    if !p.exists() {
        assert!(
            std::env::var("GLINT_REQUIRE_ASSETS").as_deref() != Ok("1"),
            "GLINT_REQUIRE_ASSETS=1 but Sponza is missing"
        );
        eprintln!("skipping: run tests/scripts/fetch_assets.sh");
        return;
    }
    let g = glint_io::gltf::load(&p).unwrap();
    eprintln!(
        "Sponza: {} triangles, {} materials, {} base / {} metallic-roughness / {} normal textures",
        g.scene.triangles.len(),
        g.scene.materials.len(),
        g.scene.base_textures.len(),
        g.scene.mr_textures.len(),
        g.scene.normal_textures.len()
    );
    // Mesh nodes are instances of prototypes now, so count baked and instanced triangles together.
    let total: usize =
        g.scene.triangles.len() + g.scene.prototypes.iter().map(Vec::len).sum::<usize>();
    assert!(total > 200_000, "triangles {total}");
    assert!(
        g.scene.base_textures.len() >= 20,
        "base textures {}",
        g.scene.base_textures.len()
    );
    assert!(g.scene.materials.iter().any(|m| m.base_tex.is_some()));
    // Sponza supplies TANGENT: the per-vertex tangent path runs on real geometry.
    let has_tangents = g
        .scene
        .triangles
        .iter()
        .chain(g.scene.prototypes.iter().flatten())
        .any(|t| t.tan.is_some());
    assert!(has_tangents);
}

/// Minimal glTF with one emissive triangle and KHR_materials_emissive_strength.
/// The triangle's geometry lives in a base64 data URI.
#[test]
fn emissive_strength_extension_scales_emission() {
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bytes: Vec<u8> = positions.iter().flat_map(|f| f.to_le_bytes()).collect();
    let uri = format!("data:application/octet-stream;base64,{}", base64(&bytes));
    let doc = format!(
        r#"{{
  "asset": {{"version": "2.0"}},
  "extensionsUsed": ["KHR_materials_emissive_strength"],
  "scene": 0,
  "scenes": [{{"nodes": [0]}}],
  "nodes": [{{"mesh": 0}}],
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "material": 0}}]}}],
  "materials": [{{
    "emissiveFactor": [1.0, 0.5, 0.0],
    "extensions": {{"KHR_materials_emissive_strength": {{"emissiveStrength": 4.0}}}}
  }}],
  "accessors": [{{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0, 0, 0], "max": [1, 1, 0]}}],
  "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": 36}}],
  "buffers": [{{"byteLength": 36, "uri": "{uri}"}}]
}}"#
    );
    let dir = std::env::temp_dir().join("glint-emissive-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("emissive.gltf");
    std::fs::write(&path, doc).unwrap();
    let g = glint_io::gltf::load(&path).unwrap();
    let e = g.scene.materials[0].emission;
    assert!(
        (e[0] - 4.0).abs() < 1e-6 && (e[1] - 2.0).abs() < 1e-6 && e[2].abs() < 1e-6,
        "{e:?}"
    );
}

/// Standard base64 (RFC 4648), for the embedded test buffer.
fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for k in 0..4 {
            if k <= c.len() {
                out.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Regression: with no light, `frame()` must not add an opaque overhead panel,
/// which would occlude the environment for every upward ray (this hid the sky
/// in Sponza renders). Asset-gated.
#[test]
fn zero_light_framing_adds_no_occluding_panel() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/assets/Sponza/Sponza.gltf");
    if !p.exists() {
        assert!(
            std::env::var("GLINT_REQUIRE_ASSETS").as_deref() != Ok("1"),
            "GLINT_REQUIRE_ASSETS=1 but Sponza is missing"
        );
        eprintln!("skipping: run tests/scripts/fetch_assets.sh");
        return;
    }
    let mut g = glint_io::gltf::load(&p).unwrap();
    let before = g.scene.triangles.len();
    g.frame(0.0, 0.5);
    assert_eq!(
        g.scene.triangles.len(),
        before,
        "zero-light frame added geometry"
    );
    assert_eq!(g.scene.environment, [0.5; 3]);
    // With light, exactly one panel (two triangles) is added.
    g.frame(4.0, 0.5);
    assert_eq!(g.scene.triangles.len(), before + 2);
}

/// The in-memory loader (used by the browser build) must produce the same scene
/// as the path loader. Asset-gated.
#[test]
fn load_from_memory_matches_path_load() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/assets/Sponza");
    let gltf = dir.join("Sponza.gltf");
    if !gltf.exists() {
        return;
    }
    let mut resources = std::collections::HashMap::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let p = entry.unwrap().path();
        if !p.is_file() {
            continue;
        }
        if p.extension().and_then(|e| e.to_str()) != Some("gltf") {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            resources.insert(name, std::fs::read(&p).unwrap());
        }
    }
    let json = std::fs::read(&gltf).unwrap();
    let mem = glint_io::gltf::load_from_memory(&json, &resources).unwrap();
    let path = glint_io::gltf::load(&gltf).unwrap();
    assert_eq!(mem.scene.triangles.len(), path.scene.triangles.len());
    assert_eq!(mem.scene.materials.len(), path.scene.materials.len());
    assert_eq!(
        mem.scene.base_textures.len(),
        path.scene.base_textures.len()
    );
    assert_eq!(mem.bounds_min, path.bounds_min);
}

/// Diagnostic (ignored): where binary-BVH traversal spends its work on Sponza. Counts box
/// tests, interior-node visits and triangle tests per camera ray, on the Sponza courtyard view.
#[test]
#[ignore]
fn diagnose_sponza_traversal_work() {
    use glint_core::{bvh, intersect, math::*};
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/assets/Sponza/Sponza.gltf");
    if !p.exists() {
        return;
    }
    let mut g = glint_io::gltf::load(&p).unwrap();
    g.frame(0.0, 0.5);
    let mut tris = g.scene.triangles.clone();
    let nodes = bvh::build(&mut tris);
    let origin = [0.0f32, 2.0, 0.0];
    let target = [-10.0f32, 2.0, 0.0];
    let fwd = normalize(sub(target, origin));
    let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
    let up = cross(right, fwd);
    let th = (50f32.to_radians() * 0.5).tan();
    let (mut boxes, mut interior, mut tri_tests, mut rays) = (0u64, 0u64, 0u64, 0u64);
    for j in 0..64 {
        for i in 0..64 {
            let ndc = [(i as f32 + 0.5) / 32.0 - 1.0, 1.0 - (j as f32 + 0.5) / 32.0];
            let d = normalize(add(
                fwd,
                add(scale(right, ndc[0] * th), scale(up, ndc[1] * th)),
            ));
            let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
            let mut best = f32::INFINITY;
            let mut stack = vec![0usize];
            while let Some(idx) = stack.pop() {
                let n = &nodes[idx];
                boxes += 1;
                if intersect::ray_aabb(origin, inv, n.bmin, n.bmax, best).is_none() {
                    continue;
                }
                if n.count > 0 {
                    for k in n.left_first..n.left_first + n.count {
                        tri_tests += 1;
                        if let Some(t) = intersect::ray_triangle(origin, d, &tris[k as usize], best)
                        {
                            best = best.min(t);
                        }
                    }
                } else {
                    interior += 1;
                    let (l, r) = (n.left_first as usize, n.left_first as usize + 1);
                    boxes += 2;
                    let tl = intersect::ray_aabb(origin, inv, nodes[l].bmin, nodes[l].bmax, best);
                    let tr = intersect::ray_aabb(origin, inv, nodes[r].bmin, nodes[r].bmax, best);
                    match (tl, tr) {
                        (Some(a), Some(b)) => {
                            let (near, far) = if a <= b { (l, r) } else { (r, l) };
                            stack.push(far);
                            stack.push(near);
                        }
                        (Some(_), None) => stack.push(l),
                        (None, Some(_)) => stack.push(r),
                        (None, None) => {}
                    }
                }
            }
            rays += 1;
        }
    }
    let r = rays as f64;
    eprintln!(
        "per ray: box tests {:.1}, interior visits {:.1}, triangle tests {:.1}",
        boxes as f64 / r,
        interior as f64 / r,
        tri_tests as f64 / r
    );
}

/// Loaded mesh nodes are named, editable objects, and moving one changes its transform only.
#[test]
fn loaded_objects_are_named_and_movable() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web/public/models/blocks.gltf");
    let g = glint_io::gltf::load(&p).unwrap();
    assert!(!g.scene.objects.is_empty(), "blocks.gltf has mesh nodes");
    let mut scene = g.scene.clone();
    let object = scene.objects[0].clone();
    let before = scene.instances[object.instance as usize].transform;
    let mut moved = before;
    moved[3][0] += 10.0;
    scene
        .set_instance_transform(object.instance, moved)
        .unwrap();
    assert_eq!(scene.instances[object.instance as usize].transform, moved);
    assert_eq!(scene.objects[0], object, "the object keeps its identity");
    assert!(scene.set_instance_transform(u32::MAX, moved).is_err());
}

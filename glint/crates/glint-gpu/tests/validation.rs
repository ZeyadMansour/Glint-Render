//! M1 validation gates (brief §11), run on whatever adapter is available
//! (Mesa lavapipe in CI; `GLINT_REQUIRE_GPU=1` turns "no adapter" into a failure).
//!
//! * white furnace (convex and enclosed, i.e. with interreflection),
//! * BVH traversal == brute force, tiling invariance, determinism,
//! * convergence slope (error ∝ N^-1/2),
//! * agreement with a Mitsuba 3 reference of the Cornell box
//!   (`tests/golden/`, regenerate with `tests/scripts/render_mitsuba.py`).

use glint_core::{RenderSettings, Scene, metrics};
use glint_gpu::{ContextOptions, GpuContext, PathTracer, PathTracerOptions};

fn ctx() -> Option<GpuContext> {
    let opts = ContextOptions {
        allow_software: true,
        ..Default::default()
    };
    match pollster::block_on(GpuContext::new(&opts)) {
        Ok(c) => Some(c),
        Err(e) if std::env::var("GLINT_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("skipping GPU test: {e}");
            None
        }
        Err(e) => panic!("GLINT_REQUIRE_GPU=1 but no adapter: {e}"),
    }
}

fn render(
    ctx: &GpuContext,
    scene: &Scene,
    (w, h, seed): (u32, u32, u32),
    spp: u32,
    opts: PathTracerOptions,
) -> Vec<f32> {
    let settings = RenderSettings {
        width: w,
        height: h,
        seed,
    };
    let mut pt = pollster::block_on(PathTracer::new(ctx, scene, settings, opts)).unwrap();
    pt.render_samples(ctx, spp);
    let img = pollster::block_on(pt.read_image(ctx)).unwrap();
    assert!(ctx.take_errors().is_empty());
    img
}

fn px(img: &[f32], w: u32, x: u32, y: u32) -> [f32; 3] {
    let i = ((y * w + x) * 3) as usize;
    [img[i], img[i + 1], img[i + 2]]
}

#[test]
fn white_furnace_convex_sphere_is_exactly_white() {
    let Some(ctx) = ctx() else { return };
    // Albedo 1 under unit environment: every path returns exactly 1.
    let img = render(
        &ctx,
        &Scene::furnace_sphere(1.0),
        (48, 48, 1),
        4,
        Default::default(),
    );
    let worst = img.iter().map(|v| (v - 1.0).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "max deviation from 1.0: {worst}");
}

#[test]
fn furnace_albedo_half_gives_half_on_sphere_and_one_outside() {
    let Some(ctx) = ctx() else { return };
    let img = render(
        &ctx,
        &Scene::furnace_sphere(0.5),
        (48, 48, 1),
        4,
        Default::default(),
    );
    for c in px(&img, 48, 24, 24) {
        assert!((c - 0.5).abs() < 1e-4, "centre {c}");
    }
    for c in px(&img, 48, 0, 0) {
        assert!((c - 1.0).abs() < 1e-6, "corner {c}");
    }
}

#[test]
fn enclosed_furnace_with_interreflection_converges_to_one() {
    let Some(ctx) = ctx() else { return };
    // L = e / (1 - rho) = 0.5 / 0.5 = 1, through Russian roulette and 32 bounces.
    let img = render(
        &ctx,
        &Scene::furnace_enclosure(0.5),
        (48, 48, 7),
        256,
        Default::default(),
    );
    let mean = metrics::mean_rgb(&img);
    for m in mean {
        assert!(
            (m - 1.0).abs() < 0.005,
            "mean radiance {m}, expected 1.0 ± 0.5%"
        );
    }
    let worst = img.iter().map(|v| (v - 1.0).abs()).fold(0.0f32, f32::max);
    assert!(worst < 0.1, "worst pixel deviates by {worst}");
}

#[test]
fn bvh_traversal_equals_brute_force() {
    let Some(ctx) = ctx() else { return };
    let s = Scene::cornell_box();
    let bvh = render(
        &ctx,
        &s,
        (64, 64, 3),
        8,
        PathTracerOptions {
            use_bvh: true,
            ..Default::default()
        },
    );
    let brute = render(
        &ctx,
        &s,
        (64, 64, 3),
        8,
        PathTracerOptions {
            use_bvh: false,
            ..Default::default()
        },
    );
    let differing = bvh
        .iter()
        .zip(&brute)
        .filter(|(a, b)| (*a - *b).abs() > 1e-4)
        .count();
    assert!(
        differing * 1000 <= bvh.len(),
        "{differing}/{} values differ between BVH and brute force",
        bvh.len()
    );
}

#[test]
fn bvh_traversal_equals_brute_force_on_triangle_soup() {
    let Some(ctx) = ctx() else { return };
    let s = Scene::triangle_soup(3000, 1);
    let dims = (96, 96, 4);
    let bvh = render(
        &ctx,
        &s,
        dims,
        4,
        PathTracerOptions {
            use_bvh: true,
            ..Default::default()
        },
    );
    let brute = render(
        &ctx,
        &s,
        dims,
        4,
        PathTracerOptions {
            use_bvh: false,
            ..Default::default()
        },
    );
    // The soup must actually be visible (not an all-background image).
    let covered = bvh
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| (p[0] - 1.0).abs() > 1e-3)
        .count();
    assert!(covered > 96 * 96 / 4, "soup covers only {covered} pixels");
    let differing = bvh
        .iter()
        .zip(&brute)
        .filter(|(a, b)| (*a - *b).abs() > 1e-4)
        .count();
    assert!(
        differing * 1000 <= bvh.len(),
        "{differing}/{} values differ between BVH and brute force",
        bvh.len()
    );
}

#[test]
fn tiling_does_not_change_the_image() {
    let Some(ctx) = ctx() else { return };
    let s = Scene::cornell_box();
    let a = render(
        &ctx,
        &s,
        (70, 50, 5),
        4,
        PathTracerOptions {
            tile_size: 16,
            ..Default::default()
        },
    );
    let b = render(
        &ctx,
        &s,
        (70, 50, 5),
        4,
        PathTracerOptions {
            tile_size: 128,
            ..Default::default()
        },
    );
    assert_eq!(a, b, "tile size must not affect results");
}

#[test]
fn rendering_is_deterministic_and_seed_dependent() {
    let Some(ctx) = ctx() else { return };
    let s = Scene::cornell_box();
    let a = render(&ctx, &s, (32, 32, 11), 4, Default::default());
    let b = render(&ctx, &s, (32, 32, 11), 4, Default::default());
    let c = render(&ctx, &s, (32, 32, 12), 4, Default::default());
    assert_eq!(a, b, "same seed must give identical images");
    assert_ne!(a, c, "different seed must give a different image");
}

const GOLDEN_W: u32 = 128;
const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/golden/cornell_128_mitsuba_32768spp.pfm"
);

fn golden() -> Option<Vec<f32>> {
    match glint_io::read_pfm(GOLDEN) {
        Ok((w, h, img)) if (w, h) == (GOLDEN_W, GOLDEN_W) => Some(img),
        Ok(_) => panic!("golden has unexpected size"),
        Err(e) => {
            assert!(
                std::env::var("GLINT_REQUIRE_GPU").as_deref() != Ok("1"),
                "golden image missing: {e}"
            );
            eprintln!("skipping: golden image unavailable: {e}");
            None
        }
    }
}

/// Error vs. reference must fall at least like N^-1/2 (slope ≤ -0.42 on log-log)
/// until the reference's own noise floor. Owen-scrambled Sobol converges faster than
/// N^-1/2, so the slope is steeper than -0.5; a bias floor would flatten it towards 0.
#[test]
fn error_converges_with_inverse_sqrt_n_slope() {
    let Some(ctx) = ctx() else { return };
    let Some(reference) = golden() else { return };
    let scene = Scene::cornell_box();
    let ns = [16u32, 64, 256];
    let errs: Vec<f64> = ns
        .iter()
        .map(|&n| {
            let img = render(
                &ctx,
                &scene,
                (GOLDEN_W, GOLDEN_W, 21),
                n,
                Default::default(),
            );
            metrics::rmse(&img, &reference)
        })
        .collect();
    let slope = (errs[2].ln() - errs[0].ln()) / ((ns[2] as f64).ln() - (ns[0] as f64).ln());
    eprintln!("rmse at {ns:?} spp: {errs:.5?}; log-log slope {slope:.3}");
    assert!(
        (-1.0..=-0.42).contains(&slope),
        "slope {slope}, expected at most -0.42"
    );
}

/// The Glint image must be statistically indistinguishable from Mitsuba's.
///
/// Per-pixel comparison is meaningless at this noise level, so images are
/// reduced to 16×16 block means. The Glint-vs-reference block RMS is then
/// compared with the RMS expected from noise alone, measured from two
/// independent Glint renders (`(a-b)/√2`). A ratio near 1 means no bias.
#[test]
fn cornell_box_matches_mitsuba_reference() {
    let Some(ctx) = ctx() else { return };
    let Some(reference) = golden() else { return };
    let scene = Scene::cornell_box();
    let spp = 1024;
    let a = render(
        &ctx,
        &scene,
        (GOLDEN_W, GOLDEN_W, 31),
        spp,
        Default::default(),
    );
    let b = render(
        &ctx,
        &scene,
        (GOLDEN_W, GOLDEN_W, 32),
        spp,
        Default::default(),
    );

    let grid = 16;
    let (ba, bb, br) = (
        metrics::block_means(&a, GOLDEN_W as usize, GOLDEN_W as usize, grid),
        metrics::block_means(&b, GOLDEN_W as usize, GOLDEN_W as usize, grid),
        metrics::block_means(&reference, GOLDEN_W as usize, GOLDEN_W as usize, grid),
    );
    let noise = metrics::rmse(&ba, &bb) / 2f64.sqrt();
    let err = metrics::rmse(&ba, &br);
    let ratio = err / noise;
    let (ma, mr) = (metrics::mean_rgb(&a), metrics::mean_rgb(&reference));
    eprintln!("block rmse vs ref {err:.5}, noise-only {noise:.5}, ratio {ratio:.2}");
    eprintln!("mean rgb glint {ma:.4?} reference {mr:.4?}");
    eprintln!(
        "full-res: rmse {:.4} relMSE {:.4} PSNR {:.2} dB SSIM {:.4}",
        metrics::rmse(&a, &reference),
        metrics::rel_mse(&a, &reference),
        metrics::psnr(&a, &reference, 1.0),
        metrics::ssim(&a, &reference, GOLDEN_W as usize, GOLDEN_W as usize, 1.0)
    );
    assert!(
        ratio < 1.5,
        "block error {ratio:.2}× the noise floor: renders differ systematically"
    );
    for c in 0..3 {
        let rel = (ma[c] - mr[c]).abs() / mr[c];
        assert!(
            rel < 0.01,
            "channel {c}: mean differs by {:.2}%",
            rel * 100.0
        );
    }
}

/// White furnace for a rough conductor (brief §11). A convex unit-Fresnel
/// conductor of roughness 1 under a uniform environment of 1 must be white at its
/// centre once Kulla-Conty multiple-scattering compensation is applied. The
/// uncompensated model reads 0.3115 there (Mitsuba `roughconductor`), so this test
/// also checks that compensation is active on the GPU.
#[test]
fn rough_conductor_furnace_is_white_with_compensation() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::furnace_sphere(1.0);
    scene.materials[0].metallic = 1.0;
    scene.materials[0].roughness = 1.0;
    let (w, h) = (64u32, 64u32);
    let img = render(&ctx, &scene, (w, h, 9), 512, Default::default());
    let mut sum = 0.0f64;
    for y in 28..36 {
        for x in 28..36 {
            sum += px(&img, w, x, y)[0] as f64;
        }
    }
    let mean = sum / 64.0;
    eprintln!("rough conductor centre albedo {mean:.4} (uncompensated 0.3115)");
    assert!(
        (mean - 1.0).abs() < 0.03,
        "centre albedo {mean}, expected 1.0 ± 0.03"
    );
}

/// Texture path end to end: a unit quad whose base-colour texture is solid red,
/// under a uniform environment of 1, must read exactly red. One bounce is
/// enough, and cosine sampling makes the estimate exact for every sample.
#[test]
fn textured_quad_samples_base_colour_texture() {
    let Some(ctx) = ctx() else { return };
    let size = glint_core::settings::TEXTURE_SIZE_PX as usize;
    let red: Vec<u8> = (0..size * size).flat_map(|_| [255u8, 0, 0, 255]).collect();
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 3.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let m = scene.add_material([1.0; 3], [0.0; 3]);
    scene.materials[m as usize].base_tex = Some(0);
    scene.base_textures.push(red);
    scene.environment = [1.0; 3];
    let v = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[1], v[2]],
        material: m,
        n: None,
        uv: Some([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
    });
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[2], v[3]],
        material: m,
        n: None,
        uv: Some([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    });
    let opts = PathTracerOptions {
        max_bounces: 1,
        ..Default::default()
    };
    let img = render(&ctx, &scene, (16, 16, 2), 8, opts);
    let c = px(&img, 16, 8, 8);
    assert!(
        (c[0] - 1.0).abs() < 1e-3 && c[1].abs() < 1e-3 && c[2].abs() < 1e-3,
        "{c:?}"
    );
}

/// Direct lighting from a small square emitter onto a diffuse plane, against the
/// closed form. For a point under the centre of a square light of half-width `a`
/// at height `h` (radiance `L`), the irradiance is `E = L·h²·∫ dA / r⁴`, and a
/// Lambertian plane of albedo ρ shows `ρ/π · E`. The light is small relative to
/// the plane, so BSDF sampling rarely finds it: this is the scene where a broken
/// MIS weight shows up (see docs/validation.md).
#[test]
fn direct_lighting_from_small_square_light_matches_closed_form() {
    let Some(ctx) = ctx() else { return };
    let (albedo, radiance, a, h) = (0.5f32, 2.0f32, 1.0f64, 1.0f64);
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.5, 0.0],
        target: [0.0; 3],
        up: [0.0, 0.0, -1.0],
        vfov_deg: 1.0,
    });
    let plane = scene.add_material([albedo; 3], [0.0; 3]);
    let light = scene.add_material([0.0; 3], [radiance; 3]);
    let p = 4.0;
    scene.add_quad(
        [-p, 0.0, -p],
        [-p, 0.0, p],
        [p, 0.0, p],
        [p, 0.0, -p],
        plane,
    );
    let (ha, hf) = (a as f32, h as f32);
    scene.add_quad_facing(
        [[-ha, hf, -ha], [ha, hf, -ha], [ha, hf, ha], [-ha, hf, ha]],
        [0.0; 3],
        light,
    );
    // Closed form by midpoint quadrature over the emitter.
    let n = 1500;
    let mut integral = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let x = -a + 2.0 * a * (i as f64 + 0.5) / n as f64;
            let z = -a + 2.0 * a * (j as f64 + 0.5) / n as f64;
            let r2 = x * x + z * z + h * h;
            integral += 1.0 / (r2 * r2);
        }
    }
    let da = (2.0 * a / n as f64).powi(2);
    let e = radiance as f64 * h * h * integral * da;
    let expected = albedo as f64 / std::f64::consts::PI * e;

    let opts = PathTracerOptions {
        max_bounces: 1,
        ..Default::default()
    };
    let img = render(&ctx, &scene, (4, 4, 3), 1024, opts);
    let mean = metrics::mean_rgb(&img)[0];
    eprintln!("direct radiance: rendered {mean:.5}, closed form {expected:.5}");
    assert!(
        (mean - expected).abs() < 0.02 * expected,
        "rendered {mean}, closed form {expected}"
    );
}

/// Emissive texture path: a quad whose emissive texture is solid (0.5, 0, 0) and
/// whose factor is 1, seen directly, must read exactly that radiance.
#[test]
fn emissive_texture_multiplies_emission() {
    let Some(ctx) = ctx() else { return };
    let size = glint_core::settings::TEXTURE_SIZE_PX as usize;
    let tex: Vec<u8> = (0..size * size).flat_map(|_| [128u8, 0, 0, 255]).collect();
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 3.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let m = scene.add_material([0.0; 3], [1.0, 1.0, 1.0]);
    scene.materials[m as usize].emissive_tex = Some(0);
    scene.emissive_textures.push(tex);
    let v = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[1], v[2]],
        material: m,
        n: None,
        uv: Some([uv[0], uv[1], uv[2]]),
    });
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[2], v[3]],
        material: m,
        n: None,
        uv: Some([uv[0], uv[2], uv[3]]),
    });
    let img = render(&ctx, &scene, (16, 16, 4), 4, Default::default());
    let c = px(&img, 16, 8, 8);
    // sRGB texel 128 decodes to ≈ 0.2158 in linear light.
    let want = 0.2158f32;
    assert!((c[0] - want).abs() < 2e-3 && c[1].abs() < 1e-3, "{c:?}");
}

/// Mip maps remove aliasing: a fine checkerboard viewed at about 64 texels per
/// pixel is nearly uniform with mips, and noisy (0/1 per pixel) without them.
/// One sample per pixel is used, since supersampling would average the aliasing away.
#[test]
fn mip_maps_suppress_checkerboard_aliasing() {
    let Some(ctx) = ctx() else { return };
    let size = glint_core::settings::TEXTURE_SIZE_PX as usize;
    let checker: Vec<u8> = (0..size * size)
        .flat_map(|i| {
            let (x, y) = (i % size, i / size);
            let v = if (x / 8 + y / 8) % 2 == 0 { 255u8 } else { 0 };
            [v, v, v, 255]
        })
        .collect();
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 1.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 90.0,
    });
    let m = scene.add_material([1.0; 3], [0.0; 3]);
    scene.materials[m as usize].base_tex = Some(0);
    scene.base_textures.push(checker);
    scene.environment = [1.0; 3];
    let v = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[1], v[2]],
        material: m,
        n: None,
        uv: Some([uv[0], uv[1], uv[2]]),
    });
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[2], v[3]],
        material: m,
        n: None,
        uv: Some([uv[0], uv[2], uv[3]]),
    });
    let std_of = |img: &[f32]| {
        let vals: Vec<f64> = img.as_chunks::<3>().0.iter().map(|p| p[0] as f64).collect();
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64).sqrt()
    };
    let mips = render(
        &ctx,
        &scene,
        (16, 16, 6),
        1,
        PathTracerOptions {
            max_bounces: 1,
            mipmaps: true,
            ..Default::default()
        },
    );
    let flat = render(
        &ctx,
        &scene,
        (16, 16, 6),
        1,
        PathTracerOptions {
            max_bounces: 1,
            mipmaps: false,
            ..Default::default()
        },
    );
    let (s_mip, s_flat) = (std_of(&mips), std_of(&flat));
    eprintln!("pixel std: mips {s_mip:.4}, no mips {s_flat:.4}");
    assert!(
        s_mip < 0.05,
        "with mips the checker should average out: std {s_mip}"
    );
    assert!(
        s_flat > 0.25,
        "without mips the checker must alias: std {s_flat}"
    );
}

/// Owen-scrambled Sobol beats hash randomness at equal sample counts.
#[test]
fn sobol_has_lower_error_than_hash_sampling() {
    let Some(ctx) = ctx() else { return };
    let Some(reference) = golden() else { return };
    let scene = Scene::cornell_box();
    let sobol = render(
        &ctx,
        &scene,
        (GOLDEN_W, GOLDEN_W, 41),
        64,
        Default::default(),
    );
    let hash = render(
        &ctx,
        &scene,
        (GOLDEN_W, GOLDEN_W, 41),
        64,
        PathTracerOptions {
            use_sobol: false,
            ..Default::default()
        },
    );
    let (es, eh) = (
        metrics::rmse(&sobol, &reference),
        metrics::rmse(&hash, &reference),
    );
    eprintln!("rmse at 64 spp: sobol {es:.5}, hash {eh:.5}");
    assert!(es < 0.85 * eh, "sobol {es} should beat hash {eh}");
}

/// An environment map of constant radiance 1 is the white furnace again: a convex
/// albedo-0.5 sphere must read 0.5 at its centre and 1 everywhere else. This
/// exercises environment NEE, escape MIS and the shadow rays together.
#[test]
fn uniform_environment_map_is_a_white_furnace() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::furnace_sphere(0.5);
    scene.envmap = Some(glint_core::envmap::EnvMap::new(
        64,
        32,
        vec![[1.0; 3]; 64 * 32],
    ));
    let (w, h) = (32u32, 32u32);
    let img = render(&ctx, &scene, (w, h, 5), 256, Default::default());
    let centre = px(&img, w, 16, 16)[0];
    let corner = px(&img, w, 0, 0)[0];
    eprintln!("env furnace: centre {centre:.4} (0.5), corner {corner:.4} (1)");
    assert!((centre - 0.5).abs() < 0.01, "centre {centre}");
    assert!((corner - 1.0).abs() < 1e-3, "corner {corner}");
}

/// NEE to a non-uniform sky (sun disc) agrees with BSDF-only sampling. Both are
/// unbiased, so the means must match; NEE is far less noisy, and the sun is found
/// by the shadow rays and the MIS weights rather than by luck.
#[test]
fn sky_nee_matches_bsdf_only_sampling() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.5, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, -1.0],
        vfov_deg: 60.0,
    });
    let m = scene.add_material([0.6, 0.5, 0.4], [0.0; 3]);
    let p = 6.0;
    scene.add_quad([-p, 0.0, -p], [-p, 0.0, p], [p, 0.0, p], [p, 0.0, -p], m);
    scene.envmap = Some(glint_core::envmap::EnvMap::procedural_sky(
        128,
        64,
        [0.4, 0.8, 0.3],
        40.0,
    ));
    let opts = |nee| PathTracerOptions {
        max_bounces: 1,
        use_nee: nee,
        ..Default::default()
    };
    let with_nee = render(&ctx, &scene, (16, 16, 2), 512, opts(true));
    let bsdf_only = render(&ctx, &scene, (16, 16, 2), 4096, opts(false));
    let (a, b) = (metrics::mean_rgb(&with_nee), metrics::mean_rgb(&bsdf_only));
    eprintln!("sky mean: nee {a:.4?}, bsdf-only {b:.4?}");
    for c in 0..3 {
        assert!(
            (a[c] - b[c]).abs() < 0.03 * b[c].max(0.05),
            "channel {c}: nee {} vs bsdf {}",
            a[c],
            b[c]
        );
    }
}

/// Triangles of an axis-aligned box (yawed) using material `material` of `scene`.
fn box_prototype(half: [f32; 3], material: u32) -> Vec<glint_core::Triangle> {
    let mut tmp = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 1.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let m0 = tmp.add_material([1.0; 3], [0.0; 3]);
    tmp.add_box([0.0; 3], half, 0.0, m0);
    tmp.triangles
        .into_iter()
        .map(|t| glint_core::Triangle {
            tan: None,
            material,
            ..t
        })
        .collect()
}

/// Column-major affine matrix of a yaw rotation and a translation.
fn yaw_transform(yaw: f32, t: [f32; 3]) -> [[f32; 4]; 4] {
    let (s, c) = yaw.sin_cos();
    [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

/// Instanced geometry renders like the same geometry flattened into static triangles:
/// the two-level BVH (TLAS over BLAS) must find the same closest hits, and shading
/// must transform normals and tangents consistently.
#[test]
fn instanced_geometry_matches_flattened_geometry() {
    let Some(ctx) = ctx() else { return };
    let mut base = Scene::cornell_box();
    let mat = base.add_material([0.7, 0.3, 0.2], [0.0; 3]);
    let proto = base
        .add_prototype(box_prototype([0.25, 0.4, 0.25], mat))
        .unwrap();
    let transforms: Vec<[[f32; 4]; 4]> = (0..3)
        .map(|k| {
            yaw_transform(
                0.4 * k as f32,
                [-0.5 + 0.5 * k as f32, 0.4, 0.05 * k as f32],
            )
        })
        .collect();
    let mut instanced = base.clone();
    for m in &transforms {
        instanced.add_instance(proto, *m);
    }
    let mut flat = base.clone();
    for m in &transforms {
        for t in box_prototype([0.25, 0.4, 0.25], mat) {
            let v = t.v.map(|p| {
                [0, 1, 2].map(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r])
            });
            flat.triangles.push(glint_core::Triangle {
                tan: None,
                v,
                material: mat,
                n: None,
                uv: None,
            });
        }
    }
    let spp = 64;
    let a = render(&ctx, &instanced, (48, 48, 8), spp, Default::default());
    let b = render(&ctx, &flat, (48, 48, 8), spp, Default::default());
    let diff: f64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs() as f64)
        .sum::<f64>()
        / a.len() as f64;
    eprintln!("instanced vs flattened: mean |diff| {diff:.6}");
    assert!(diff < 0.01, "mean difference {diff}");
    assert!(metrics::mean_rgb(&a)[0] > 0.05, "image should not be empty");
}

/// 100 000 instances: the two-level structure builds and renders. Prints the build
/// and render times (software adapter; not a performance figure).
#[test]
fn hundred_thousand_instances_build_and_render() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 12.0, 70.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 40.0,
    });
    let light = scene.add_material([0.0; 3], [8.0; 3]);
    let mat = scene.add_material([0.5, 0.6, 0.8], [0.0; 3]);
    scene.add_quad(
        [-60.0, 30.0, -60.0],
        [60.0, 30.0, -60.0],
        [60.0, 30.0, 60.0],
        [-60.0, 30.0, 60.0],
        light,
    );
    let proto = scene
        .add_prototype(box_prototype([0.4, 0.4, 0.4], mat))
        .unwrap();
    let side = 317; // 317² ≈ 100 k
    for i in 0..side * side {
        let (x, z) = (i % side, i / side);
        let t = [x as f32 * 0.5 - 79.0, 0.4, z as f32 * 0.5 - 79.0];
        scene.add_instance(proto, yaw_transform((i % 7) as f32 * 0.3, t));
    }
    let t0 = std::time::Instant::now();
    let gpu = scene.to_gpu();
    let build = t0.elapsed();
    let t1 = std::time::Instant::now();
    let img = render(&ctx, &scene, (64, 64, 3), 1, Default::default());
    let render_time = t1.elapsed();
    eprintln!(
        "100k instances: {} triangles, CPU build {:.2} s, GPU render (1 spp, 64²) {:.2} s",
        gpu.triangles.len(),
        build.as_secs_f64(),
        render_time.as_secs_f64()
    );
    // Instances share their prototype's triangles: the triangle buffer holds the box
    // (12) and the light (2); the aux header records every placed instance.
    assert_eq!(
        gpu.triangles.len(),
        14,
        "prototype triangles are stored once"
    );
    // Every placed instance, plus the static light as instance 0.
    assert_eq!(
        gpu.aux[0][1] as usize,
        side * side + 1,
        "instance count in the aux header"
    );
    let lit = img
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[2] > 0.01)
        .count();
    assert!(lit > 0, "some instanced geometry must be visible");
}

/// The wavefront kernel (queues, compaction, indirect dispatch) computes the same
/// image as the megakernel: same operations, same sampler dimensions, so results must
/// agree to float rounding.
#[test]
fn wavefront_matches_megakernel() {
    let Some(ctx) = ctx() else { return };
    let scene = Scene::cornell_box();
    let (w, h, seed) = (64u32, 64u32, 17u32);
    let settings = glint_core::RenderSettings {
        width: w,
        height: h,
        seed,
    };
    let mut wf = pollster::block_on(glint_gpu::PathTracer::new(
        &ctx,
        &scene,
        settings,
        PathTracerOptions {
            wavefront: true,
            ..Default::default()
        },
    ))
    .unwrap();
    assert!(
        wf.uses_wavefront(),
        "lavapipe should allow the wavefront's storage buffers"
    );
    wf.render_samples(&ctx, 4);
    let a = pollster::block_on(wf.read_image(&ctx)).unwrap();
    let errs_wf = ctx.take_errors();
    eprintln!("wavefront GPU errors: {errs_wf:?}");

    let mut mk = pollster::block_on(glint_gpu::PathTracer::new(
        &ctx,
        &scene,
        settings,
        PathTracerOptions {
            wavefront: false,
            ..Default::default()
        },
    ))
    .unwrap();
    mk.render_samples(&ctx, 4);
    let b = pollster::block_on(mk.read_image(&ctx)).unwrap();
    let errs_mk = ctx.take_errors();
    eprintln!("megakernel GPU errors: {errs_mk:?}");

    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!("wavefront vs megakernel: worst |difference| {worst:e}");
    assert!(errs_wf.is_empty() && errs_mk.is_empty(), "GPU errors");
    assert!(worst < 1e-4, "wavefront differs from megakernel by {worst}");
}

/// Light through an aperture: a Lambertian floor (albedo 0.5) under an opaque ceiling
/// at height 3 with a 1×1 hole, under a uniform environment of 1. Only paths that
/// escape through the hole contribute, so the centre radiance is the view-factor
/// integral of the aperture (computed by quadrature) times albedo. Diagnostic for
/// BSDF-sampled escapes through openings (the case that dominates interior scenes).
#[test]
fn light_through_aperture_matches_form_factor() {
    let Some(ctx) = ctx() else { return };
    let (albedo, h, half) = (0.5f32, 3.0f64, 0.5f64);
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.2, 0.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, -1.0],
        vfov_deg: 1.0,
    });
    let floor = scene.add_material([albedo; 3], [0.0; 3]);
    let ceiling = scene.add_material([0.0; 3], [0.0; 3]);
    let (f, big) = (h as f32, 20.0f32);
    // Floor at y = 0.
    scene.add_quad(
        [-big, 0.0, -big],
        [-big, 0.0, big],
        [big, 0.0, big],
        [big, 0.0, -big],
        floor,
    );
    // Ceiling at y = h with a 1×1 hole (four strips around it).
    let hv = half as f32;
    let c = |x: f32, z: f32| [x, f, z];
    scene.add_quad_facing(
        [c(-big, -big), c(big, -big), c(big, -hv), c(-big, -hv)],
        [0.0, 0.0, 0.0],
        ceiling,
    );
    scene.add_quad_facing(
        [c(-big, hv), c(big, hv), c(big, big), c(-big, big)],
        [0.0, 0.0, 0.0],
        ceiling,
    );
    scene.add_quad_facing(
        [c(-big, -hv), c(-hv, -hv), c(-hv, hv), c(-big, hv)],
        [0.0, 0.0, 0.0],
        ceiling,
    );
    scene.add_quad_facing(
        [c(hv, -hv), c(big, -hv), c(big, hv), c(hv, hv)],
        [0.0, 0.0, 0.0],
        ceiling,
    );
    // Four black walls close the room so the hole is the only opening.
    let mid = [0.0, f * 0.5, 0.0];
    scene.add_quad_facing(
        [
            [-big, 0.0, -big],
            [-big, 0.0, big],
            [-big, f, big],
            [-big, f, -big],
        ],
        mid,
        ceiling,
    );
    scene.add_quad_facing(
        [
            [big, 0.0, -big],
            [big, 0.0, big],
            [big, f, big],
            [big, f, -big],
        ],
        mid,
        ceiling,
    );
    scene.add_quad_facing(
        [
            [-big, 0.0, -big],
            [big, 0.0, -big],
            [big, f, -big],
            [-big, f, -big],
        ],
        mid,
        ceiling,
    );
    scene.add_quad_facing(
        [
            [-big, 0.0, big],
            [big, 0.0, big],
            [big, f, big],
            [-big, f, big],
        ],
        mid,
        ceiling,
    );
    scene.environment = [1.0; 3];
    // Quadrature of E = ∫_hole cosθ_s cosθ_l / r² dA with cosθ_s = cosθ_l = h / r.
    let n = 1000;
    let mut e = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let x = -half + 2.0 * half * (i as f64 + 0.5) / n as f64;
            let z = -half + 2.0 * half * (j as f64 + 0.5) / n as f64;
            let r2 = x * x + z * z + h * h;
            e += h * h / (r2 * r2);
        }
    }
    e *= (2.0 * half / n as f64).powi(2);
    let expected = albedo as f64 / std::f64::consts::PI * e;
    let img = render(
        &ctx,
        &scene,
        (8, 8, 9),
        2048,
        PathTracerOptions {
            max_bounces: 1,
            ..Default::default()
        },
    );
    let mean = metrics::mean_rgb(&img)[0];
    eprintln!("aperture: rendered {mean:.6}, form factor {expected:.6}");
    assert!(
        (mean - expected).abs() < 0.05 * expected,
        "rendered {mean}, expected {expected}"
    );
}

/// White furnace with a smooth glass sphere: glass absorbs nothing and the
/// environment is uniform 1, so every pixel must be 1. Checks that reflection
/// and refraction conserve energy, including entering and leaving the sphere.
#[test]
fn glass_sphere_white_furnace() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 5.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let glass = scene.add_glass(1.5);
    scene.add_sphere([0.0; 3], 1.0, glass);
    scene.environment = [1.0; 3];
    let img = render(
        &ctx,
        &scene,
        (32, 32, 3),
        512,
        PathTracerOptions {
            max_bounces: 64,
            ..Default::default()
        },
    );
    let mean = metrics::mean_rgb(&img);
    eprintln!("glass furnace: mean {mean:?}");
    for (c, m) in mean.iter().enumerate() {
        assert!((m - 1.0).abs() < 0.01, "channel {c}: {m} (all {mean:?})");
    }
}

/// Scene for the spectral tests: a glass sphere in front of a white emitter that covers
/// the left half of the background (its edge sits behind the sphere's centre).
fn spectral_edge_scene(cauchy_b: f32, emitter: bool) -> Scene {
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 5.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let glass = scene.add_dispersive_glass(1.5, cauchy_b);
    scene.add_sphere([0.0; 3], 1.0, glass);
    if emitter {
        let white = scene.add_material([0.0; 3], [1.0; 3]);
        scene.add_quad_facing(
            [
                [-10.0, -10.0, -3.0],
                [0.0, -10.0, -3.0],
                [0.0, 10.0, -3.0],
                [-10.0, 10.0, -3.0],
            ],
            [0.0, 0.0, 5.0],
            white,
        );
    }
    scene
}

/// Spectral furnace: dispersive glass under a uniform environment of 1 must still
/// average to 1 (the hero-wavelength estimator is unbiased, and white balance maps 1 to 1).
#[test]
fn spectral_dispersive_furnace() {
    let Some(ctx) = ctx() else { return };
    let mut scene = spectral_edge_scene(0.0148, false);
    scene.environment = [1.0; 3];
    let img = render(
        &ctx,
        &scene,
        (32, 32, 5),
        1024,
        PathTracerOptions {
            max_bounces: 64,
            spectral: true,
            ..Default::default()
        },
    );
    let mean = metrics::mean_rgb(&img);
    eprintln!("spectral dispersive furnace: mean {mean:?}");
    for (c, m) in mean.iter().enumerate() {
        assert!((m - 1.0).abs() < 0.03, "channel {c}: {m} (all {mean:?})");
    }
}

/// Dispersion produces colour fringes at a sharp edge seen through glass; without
/// dispersion the same scene is grey. Measures mean |R − B| over the image.
#[test]
fn dispersion_makes_colour_fringes() {
    let Some(ctx) = ctx() else { return };
    let chroma = |cauchy_b: f32| {
        let scene = spectral_edge_scene(cauchy_b, true);
        let img = render(
            &ctx,
            &scene,
            (64, 64, 9),
            1024,
            PathTracerOptions {
                max_bounces: 16,
                spectral: true,
                ..Default::default()
            },
        );
        let n = (img.len() / 3) as f64;
        let mut acc = 0.0f64;
        for p in img.as_chunks::<3>().0.iter() {
            acc += (p[0] - p[2]).abs() as f64;
        }
        acc / n
    };
    let grey = chroma(0.0);
    let dispersive = chroma(0.0148);
    eprintln!("chroma: no dispersion {grey:.5}, dispersive {dispersive:.5}");
    assert!(
        dispersive > 2.0 * grey + 0.002,
        "dispersive {dispersive} vs grey {grey}"
    );
}

/// Coloured diffuse sphere under a uniform environment of 1: a convex object sees only
/// the environment, so each pixel on the sphere is exactly its albedo. Checks the
/// spectral uplifting pipeline (per-wavelength albedo) against the RGB path.
#[test]
fn spectral_uplifted_albedo_matches_rgb() {
    let Some(ctx) = ctx() else { return };
    let albedo = [0.8f32, 0.3, 0.2];
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 5.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let m = scene.add_material(albedo, [0.0; 3]);
    scene.add_sphere([0.0; 3], 1.0, m);
    scene.environment = [1.0; 3];
    let centre_mean = |img: &[f32], w: u32, h: u32| {
        // Central 16x16 pixels, all on the sphere.
        let mut acc = [0.0f64; 3];
        let mut n = 0.0f64;
        for y in h / 2 - 8..h / 2 + 8 {
            for x in w / 2 - 8..w / 2 + 8 {
                let o = 3 * (y * w + x) as usize;
                let p = [img[o], img[o + 1], img[o + 2]];
                for c in 0..3 {
                    acc[c] += p[c] as f64;
                }
                n += 1.0;
            }
        }
        acc.map(|v| (v / n) as f32)
    };
    let spectral = render(
        &ctx,
        &scene,
        (32, 32, 4),
        1024,
        PathTracerOptions {
            max_bounces: 2,
            spectral: true,
            ..Default::default()
        },
    );
    let rgb = render(
        &ctx,
        &scene,
        (32, 32, 4),
        64,
        PathTracerOptions {
            max_bounces: 2,
            ..Default::default()
        },
    );
    let s = centre_mean(&spectral, 32, 32);
    let r = centre_mean(&rgb, 32, 32);
    eprintln!("albedo {albedo:?}: spectral {s:?}, rgb {r:?}");
    for c in 0..3 {
        assert!(
            (s[c] - albedo[c]).abs() < 0.02,
            "spectral channel {c}: {s:?}"
        );
        assert!((r[c] - albedo[c]).abs() < 0.02, "rgb channel {c}: {r:?}");
    }
}

/// Regression: spectral and RGB agree through glass over a diffuse backdrop, with Russian
/// roulette on. (A double division of the spectral weight by the roulette probability made
/// spectral 10% brighter here.)
#[test]
fn spectral_glass_over_diffuse_matches_rgb() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 5.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let back = scene.add_material([0.5; 3], [0.0; 3]);
    let glass = scene.add_glass(1.5046);
    scene.add_quad_facing(
        [
            [-10.0, -10.0, -3.0],
            [10.0, -10.0, -3.0],
            [10.0, 10.0, -3.0],
            [-10.0, 10.0, -3.0],
        ],
        [0.0, 0.0, 5.0],
        back,
    );
    scene.add_sphere([0.0; 3], 1.0, glass);
    scene.environment = [1.0; 3];
    let disk = |img: &[f32]| {
        let mut acc = 0.0f64;
        let mut n = 0.0;
        for y in 0..64u32 {
            for x in 0..64u32 {
                let dx = x as f32 + 0.5 - 32.0;
                let dy = y as f32 + 0.5 - 32.0;
                if dx * dx + dy * dy < 20.0 * 20.0 {
                    acc += img[3 * (y * 64 + x) as usize + 1] as f64;
                    n += 1.0;
                }
            }
        }
        acc / n
    };
    let opts = |spectral| PathTracerOptions {
        max_bounces: 16,
        spectral,
        ..Default::default()
    };
    let s = disk(&render(&ctx, &scene, (64, 64, 2), 512, opts(true)));
    let r = disk(&render(&ctx, &scene, (64, 64, 2), 512, opts(false)));
    eprintln!("glass over diffuse: spectral {s:.4} rgb {r:.4}");
    assert!((s / r - 1.0).abs() < 0.01, "spectral {s} vs rgb {r}");
}

/// Textured spectral material: a coloured base-colour texture under a uniform environment of 1
/// reads back its colour (a single diffuse bounce), in spectral mode and in RGB mode.
#[test]
fn spectral_textured_albedo_matches_rgb() {
    let Some(ctx) = ctx() else { return };
    let size = glint_core::settings::TEXTURE_SIZE_PX as usize;
    let target = [0.8f32, 0.3, 0.2];
    // Texels are sRGB-encoded; encode the linear target.
    let enc = |l: f32| {
        let s = if l <= 0.003_130_8 {
            12.92 * l
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    };
    let texel = [enc(target[0]), enc(target[1]), enc(target[2]), 255];
    let tex: Vec<u8> = (0..size * size).flat_map(|_| texel).collect();
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 3.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let m = scene.add_material([1.0; 3], [0.0; 3]);
    scene.materials[m as usize].base_tex = Some(0);
    scene.base_textures.push(tex);
    let v = [
        [-1.0f32, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[1], v[2]],
        material: m,
        n: None,
        uv: Some([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
    });
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[2], v[3]],
        material: m,
        n: None,
        uv: Some([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    });
    scene.environment = [1.0; 3];
    let centre = |img: &[f32], w: u32, h: u32| {
        let mut acc = [0.0f64; 3];
        let mut n = 0.0f64;
        for y in h / 2 - 8..h / 2 + 8 {
            for x in w / 2 - 8..w / 2 + 8 {
                let o = 3 * (y * w + x) as usize;
                for c in 0..3 {
                    acc[c] += img[o + c] as f64;
                }
                n += 1.0;
            }
        }
        acc.map(|a| (a / n) as f32)
    };
    let spectral = render(
        &ctx,
        &scene,
        (32, 32, 6),
        1024,
        PathTracerOptions {
            max_bounces: 2,
            spectral: true,
            ..Default::default()
        },
    );
    let rgb = render(
        &ctx,
        &scene,
        (32, 32, 6),
        64,
        PathTracerOptions {
            max_bounces: 2,
            ..Default::default()
        },
    );
    let s = centre(&spectral, 32, 32);
    let r = centre(&rgb, 32, 32);
    eprintln!("textured albedo: spectral {s:?}, rgb {r:?}, target {target:?}");
    for c in 0..3 {
        assert!(
            (s[c] - target[c]).abs() < 0.02,
            "spectral channel {c}: {s:?}"
        );
        assert!((r[c] - target[c]).abs() < 0.02, "rgb channel {c}: {r:?}");
    }
}

/// Wavefront with glass and spectral transport: a dispersive glass sphere under a uniform
/// environment must still average 1.
#[test]
fn wavefront_spectral_dispersive_furnace() {
    let Some(ctx) = ctx() else { return };
    let mut scene = spectral_edge_scene(0.0148, false);
    scene.environment = [1.0; 3];
    let img = render(
        &ctx,
        &scene,
        (32, 32, 5),
        1024,
        PathTracerOptions {
            max_bounces: 64,
            spectral: true,
            wavefront: true,
            ..Default::default()
        },
    );
    let mean = metrics::mean_rgb(&img);
    eprintln!("wavefront spectral dispersive furnace: mean {mean:?}");
    for (c, m) in mean.iter().enumerate() {
        assert!((m - 1.0).abs() < 0.03, "channel {c}: {m} (all {mean:?})");
    }
}

/// The wavefront and the megakernel agree on spectral transport through glass over a diffuse
/// backdrop (both with Russian roulette on).
#[test]
fn wavefront_spectral_matches_megakernel() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 5.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let back = scene.add_material([0.8, 0.3, 0.2], [0.0; 3]);
    let glass = scene.add_dispersive_glass(1.5046, 0.0042);
    scene.add_quad_facing(
        [
            [-10.0, -10.0, -3.0],
            [10.0, -10.0, -3.0],
            [10.0, 10.0, -3.0],
            [-10.0, 10.0, -3.0],
        ],
        [0.0, 0.0, 5.0],
        back,
    );
    scene.add_sphere([0.0; 3], 1.0, glass);
    scene.environment = [1.0; 3];
    let opts = |wavefront| PathTracerOptions {
        max_bounces: 16,
        spectral: true,
        wavefront,
        ..Default::default()
    };
    let mega = render(&ctx, &scene, (64, 64, 3), 512, opts(false));
    let wf = render(&ctx, &scene, (64, 64, 3), 512, opts(true));
    let disk = |img: &[f32]| {
        let mut acc = [0.0f64; 3];
        let mut n = 0.0;
        for y in 0..64u32 {
            for x in 0..64u32 {
                let dx = x as f32 + 0.5 - 32.0;
                let dy = y as f32 + 0.5 - 32.0;
                if dx * dx + dy * dy < 20.0 * 20.0 {
                    let o = 3 * (y * 64 + x) as usize;
                    for c in 0..3 {
                        acc[c] += img[o + c] as f64;
                    }
                    n += 1.0;
                }
            }
        }
        acc.map(|v| v / n)
    };
    let m = disk(&mega);
    let w = disk(&wf);
    eprintln!("disk: megakernel {m:?}, wavefront {w:?}");
    for c in 0..3 {
        assert!(
            (w[c] / m[c] - 1.0).abs() < 0.02,
            "channel {c}: wavefront {w:?} vs megakernel {m:?}"
        );
    }
}

/// Ray counter: a diffuse quad under a uniform environment, with next-event estimation off.
/// Each sample traces two queries per pixel (the hit, then the escaping bounce), so the count
/// must be exactly 2 · pixels · samples.
#[test]
fn ray_counter_matches_hand_count() {
    let Some(ctx) = ctx() else { return };
    let mut scene = Scene::new(glint_core::Camera {
        origin: [0.0, 0.0, 3.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    let m = scene.add_material([0.5; 3], [0.0; 3]);
    let v = [
        [-1.0f32, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[1], v[2]],
        material: m,
        n: None,
        uv: None,
    });
    scene.triangles.push(glint_core::Triangle {
        tan: None,
        v: [v[0], v[2], v[3]],
        material: m,
        n: None,
        uv: None,
    });
    scene.environment = [1.0; 3];
    let settings = RenderSettings {
        width: 16,
        height: 16,
        seed: 1,
    };
    let opts = PathTracerOptions {
        max_bounces: 8,
        use_nee: false,
        count_rays: true,
        ..Default::default()
    };
    let mut pt = pollster::block_on(PathTracer::new(&ctx, &scene, settings, opts)).unwrap();
    pt.clear_ray_counts(&ctx);
    pt.render_samples(&ctx, 8);
    let counted = pollster::block_on(pt.ray_count(&ctx)).unwrap();
    eprintln!("rays counted {counted}, expected {}", 2 * 16 * 16 * 8);
    assert_eq!(counted, 2 * 16 * 16 * 8);
}

/// Runtime controls used by the browser API (M7): moving the camera, changing the bounce limit
/// or the environment must give exactly the image of a tracer built with those values, and must
/// restart accumulation.
#[test]
fn runtime_controls_match_a_fresh_tracer() {
    let Some(ctx) = ctx() else { return };
    let base = Scene::cornell_box();
    let mut moved = base.clone();
    moved.camera.origin = [0.1, 0.55, 2.2];
    moved.camera.target = [0.0, 0.45, 0.0];
    moved.camera.vfov_deg = 45.0;
    moved.environment = [0.2, 0.3, 0.4];
    let size = (48, 40, 9);
    let opts = PathTracerOptions {
        max_bounces: 3,
        ..Default::default()
    };
    let want = render(&ctx, &moved, size, 4, opts);

    let settings = RenderSettings {
        width: size.0,
        height: size.1,
        seed: size.2,
    };
    let mut pt =
        pollster::block_on(PathTracer::new(&ctx, &base, settings, Default::default())).unwrap();
    pt.render_samples(&ctx, 3);
    pt.set_camera(&ctx, moved.camera);
    assert_eq!(pt.samples(), 0, "set_camera must restart accumulation");
    pt.set_max_bounces(3);
    pt.set_environment(moved.environment);
    pt.render_samples(&ctx, 4);
    let got = pollster::block_on(pt.read_image(&ctx)).unwrap();
    assert!(ctx.take_errors().is_empty());
    assert_eq!(pt.camera(), moved.camera);
    assert_eq!(got, want, "runtime controls must equal a fresh tracer");
}

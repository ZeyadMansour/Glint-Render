//! Clean held-out scenes for the neural denoiser.
//!
//! These four scenes use families that neither `Scene::random_room` nor the builtins produce:
//! a side-wall light with metallic spheres, a checker floor with a glass sphere, dim tall boxes
//! under a small light, and two dispersive glass spheres of different IOR. They are not in the
//! training data, so they are fair tests of generalisation.
//!
//! Ignored by default (renders 1024 spp references). Run with:
//!   cargo test -q -p glint-gpu --test heldout_scenes -- --ignored --nocapture
//! Set `GLINT_DUMP_DIR` to also write display-domain images for FLIP (`tests/scripts/flip_score.py`).

use glint_core::{Camera, RenderSettings, Scene, metrics};
use glint_gpu::{ContextOptions, GpuContext, PathTracer, PathTracerOptions};

const W: u32 = 128;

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

/// Display transform used for comparisons (Reinhard then 2.2 gamma).
fn display(img: &[f32]) -> Vec<f32> {
    img.iter()
        .map(|&x| {
            let v = x.max(0.0);
            (v / (1.0 + v)).powf(1.0 / 2.2)
        })
        .collect()
}

fn camera(origin: [f32; 3], target: [f32; 3], vfov_deg: f32) -> Camera {
    Camera {
        origin,
        target,
        up: [0.0, 1.0, 0.0],
        vfov_deg,
    }
}

/// Side-wall light: a long emitter on the right wall, two metallic spheres, one rough dielectric.
fn side_light() -> Scene {
    let mut s = Scene::new(camera([0.0, 1.1, 3.6], [0.0, 0.9, 0.0], 42.0));
    let grey = s.add_material([0.6, 0.6, 0.6], [0.0; 3]);
    let centre = [0.0, 1.0, 0.0];
    let (x0, x1, y0, y1, z0, z1) = (-1.0f32, 1.0, 0.0, 2.0, -1.0, 1.0);
    let walls = [
        ([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]),
        ([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]),
        ([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]),
        ([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]),
        ([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]),
    ];
    for (a, b, c, d) in walls {
        s.add_quad_facing([a, b, c, d], centre, grey);
    }
    // Long, warm emitter on the right wall.
    let lamp = s.add_material([0.0; 3], [9.0, 7.5, 6.0]);
    s.add_quad_facing(
        [
            [0.999, 0.4, -0.7],
            [0.999, 1.6, -0.7],
            [0.999, 1.6, 0.7],
            [0.999, 0.4, 0.7],
        ],
        centre,
        lamp,
    );
    let gold = s.add_principled([0.9, 0.7, 0.35], 1.0, 0.1, 0.5);
    s.add_sphere([-0.35, 0.45, -0.1], 0.42, gold);
    let rough = s.add_principled([0.2, 0.3, 0.7], 0.0, 0.45, 0.5);
    s.add_sphere([0.4, 0.3, 0.25], 0.3, rough);
    s
}

/// Checker floor, one glass sphere, small high-power ceiling light.
fn checker_glass() -> Scene {
    let mut s = Scene::new(camera([0.0, 1.2, 4.0], [0.0, 0.6, 0.0], 40.0));
    let white = s.add_material([0.8, 0.8, 0.8], [0.0; 3]);
    let black = s.add_material([0.05, 0.05, 0.05], [0.0; 3]);
    let centre = [0.0, 1.0, 0.0];
    // Floor checker, 8×8 cells over [-1, 1]².
    let cell = 0.25f32;
    for i in 0..8 {
        for j in 0..8 {
            let m = if (i + j) % 2 == 0 { white } else { black };
            let (x, z) = (-1.0 + i as f32 * cell, -1.0 + j as f32 * cell);
            s.add_quad_facing(
                [
                    [x, 0.0, z],
                    [x + cell, 0.0, z],
                    [x + cell, 0.0, z + cell],
                    [x, 0.0, z + cell],
                ],
                [0.0, 1.0, 0.0],
                m,
            );
        }
    }
    // Back, ceiling and sides: plain grey.
    let grey = s.add_material([0.5, 0.5, 0.5], [0.0; 3]);
    let (x0, x1, y1, z0, z1) = (-1.0f32, 1.0, 2.0, -1.0, 1.0);
    s.add_quad_facing(
        [[x0, 0.0, z0], [x1, 0.0, z0], [x1, y1, z0], [x0, y1, z0]],
        centre,
        grey,
    );
    s.add_quad_facing(
        [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
        centre,
        grey,
    );
    s.add_quad_facing(
        [[x0, 0.0, z0], [x0, y1, z0], [x0, y1, z1], [x0, 0.0, z1]],
        centre,
        grey,
    );
    s.add_quad_facing(
        [[x1, 0.0, z0], [x1, y1, z0], [x1, y1, z1], [x1, 0.0, z1]],
        centre,
        grey,
    );
    let lamp = s.add_material([0.0; 3], [40.0, 38.0, 36.0]);
    s.add_quad_facing(
        [
            [-0.12, 1.98, -0.12],
            [0.12, 1.98, -0.12],
            [0.12, 1.98, 0.12],
            [-0.12, 1.98, 0.12],
        ],
        centre,
        lamp,
    );
    let glass = s.add_glass(1.5);
    s.add_sphere([0.0, 0.5, 0.0], 0.45, glass);
    s
}

/// Dim room, three tall boxes, small bright emitter low in one corner.
fn dim_tall_boxes() -> Scene {
    let mut s = Scene::new(camera([0.3, 1.0, 3.8], [0.0, 0.9, 0.0], 38.0));
    let dark = s.add_material([0.12, 0.12, 0.12], [0.0; 3]);
    let centre = [0.0, 1.0, 0.0];
    let (x0, x1, y0, y1, z0, z1) = (-1.0f32, 1.0, 0.0, 2.0, -1.0, 1.0);
    let walls = [
        ([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]),
        ([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]),
        ([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]),
        ([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]),
        ([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]),
    ];
    for (a, b, c, d) in walls {
        s.add_quad_facing([a, b, c, d], centre, dark);
    }
    let lamp = s.add_material([0.0; 3], [60.0, 50.0, 40.0]);
    s.add_quad_facing(
        [
            [-0.96, 0.25, 0.9],
            [-0.9, 0.25, 0.9],
            [-0.9, 0.31, 0.9],
            [-0.96, 0.31, 0.9],
        ],
        centre,
        lamp,
    );
    let white = s.add_material([0.75, 0.75, 0.75], [0.0; 3]);
    let red = s.add_material([0.6, 0.12, 0.1], [0.0; 3]);
    s.add_box([-0.45, 0.9, -0.3], [0.2, 0.9, 0.2], 15.0, white);
    s.add_box([0.25, 0.55, -0.5], [0.18, 0.55, 0.18], -25.0, red);
    s.add_box([0.1, 1.25, 0.25], [0.12, 1.25, 0.12], 40.0, white);
    s
}

/// Striped backdrop and two dispersive glass spheres of different IOR side by side.
fn dispersive_pair() -> Scene {
    let mut s = Scene::new(camera([0.0, 0.0, 5.0], [0.0; 3], 32.0));
    let lit = s.add_material([0.0; 3], [1.0; 3]);
    let dark = s.add_material([0.0; 3], [0.0; 3]);
    let towards = [0.0, 0.0, 5.0];
    // Vertical stripes, 0.5 units wide, alternately lit and dark.
    for j in 0..16 {
        let x0 = -4.0 + j as f32 * 0.5;
        let mat = if j % 2 == 0 { lit } else { dark };
        s.add_quad_facing(
            [
                [x0, -3.0, -3.0],
                [x0 + 0.5, -3.0, -3.0],
                [x0 + 0.5, 3.0, -3.0],
                [x0, 3.0, -3.0],
            ],
            towards,
            mat,
        );
    }
    let water_like = s.add_dispersive_glass(1.33, 0.003);
    let dense = s.add_dispersive_glass(1.8, 0.02);
    s.add_sphere([-0.55, 0.0, 0.0], 0.5, water_like);
    s.add_sphere([0.55, 0.0, 0.0], 0.5, dense);
    s
}

/// One held-out scene: a name and a builder.
type Case = (&'static str, fn() -> Scene);

const CASES: [Case; 4] = [
    ("side-light", side_light),
    ("checker-glass", checker_glass),
    ("dim-tall-boxes", dim_tall_boxes),
    ("dispersive-pair", dispersive_pair),
];

#[test]
#[ignore]
fn heldout_new_scenes_neural_vs_fallback() {
    let Some(ctx) = ctx() else { return };
    let dump = std::env::var("GLINT_DUMP_DIR").ok();
    for (name, build) in CASES {
        let scene = build();
        let opts = PathTracerOptions {
            denoise: true,
            denoise_neural: true,
            ..Default::default()
        };
        let mut pt = pollster::block_on(PathTracer::new(
            &ctx,
            &scene,
            RenderSettings {
                width: W,
                height: W,
                seed: 78,
            },
            opts,
        ))
        .unwrap();
        pt.render_samples(&ctx, 16);
        let noisy = pollster::block_on(pt.read_image(&ctx)).unwrap();
        let fallback = pollster::block_on(pt.denoised(&ctx)).unwrap();
        let neural = pollster::block_on(pt.denoised_neural(&ctx)).unwrap();

        let mut rp = pollster::block_on(PathTracer::new(
            &ctx,
            &scene,
            RenderSettings {
                width: W,
                height: W,
                seed: 77,
            },
            PathTracerOptions::default(),
        ))
        .unwrap();
        rp.render_samples(&ctx, 1024);
        let reference = pollster::block_on(rp.read_image(&ctx)).unwrap();
        assert!(ctx.take_errors().is_empty());

        let r = display(&reference);
        let n = W as usize;
        let (dn, df) = (display(&noisy), display(&fallback));
        eprintln!(
            "{name:<16} PSNR noisy {:.2} | fallback {:.2} | neural {:.2} dB; \
             SSIM {:.4} | {:.4} | {:.4}",
            metrics::psnr(&dn, &r, 1.0),
            metrics::psnr(&df, &r, 1.0),
            metrics::psnr(&neural, &r, 1.0),
            metrics::ssim(&dn, &r, n, n, 1.0),
            metrics::ssim(&df, &r, n, n, 1.0),
            metrics::ssim(&neural, &r, n, n, 1.0),
        );

        if let Some(dir) = &dump {
            let write = |tag: &str, img: &[f32]| {
                let bytes: Vec<u8> = img.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/{name}_{tag}.f32"), bytes).unwrap();
            };
            write("reference", &r);
            write("noisy", &dn);
            write("fallback", &df);
            write("neural", &neural);
        }
    }
}

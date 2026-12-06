//! M5 fallback denoiser gates (AOV pass + à-trous filter) on the Cornell box.
//!
//! The reference is the converged Mitsuba render in `tests/golden/`. The denoiser must improve
//! PSNR and SSIM over the noisy input it was given, and must leave the accumulation buffer
//! untouched. Skips when no adapter or no golden image is available (as validation.rs does).

use glint_core::{RenderSettings, Scene, metrics};
use glint_gpu::{ContextOptions, GpuContext, PathTracer, PathTracerOptions};

const W: u32 = 128;
const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/golden/cornell_128_mitsuba_32768spp.pfm"
);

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

/// Display transform for comparisons: Reinhard (x / (1 + x)) then a 2.2 gamma. Peak-normalised
/// PSNR on linear HDR radiance is dominated by the light source, so metrics use this instead.
fn display(img: &[f32]) -> Vec<f32> {
    img.iter()
        .map(|&x| {
            let v = x.max(0.0);
            (v / (1.0 + v)).powf(1.0 / 2.2)
        })
        .collect()
}

fn golden() -> Option<Vec<f32>> {
    match glint_io::read_pfm(GOLDEN) {
        Ok((w, h, img)) if (w, h) == (W, W) => Some(img),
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

#[test]
fn denoiser_beats_its_noisy_input_on_cornell() {
    let Some(ctx) = ctx() else { return };
    let Some(reference) = golden() else { return };
    let settings = RenderSettings {
        width: W,
        height: W,
        seed: 41,
    };
    let opts = PathTracerOptions {
        denoise: true,
        ..Default::default()
    };
    let mut pt =
        pollster::block_on(PathTracer::new(&ctx, &Scene::cornell_box(), settings, opts)).unwrap();
    pt.render_samples(&ctx, 16);
    let noisy = pollster::block_on(pt.read_image(&ctx)).unwrap();
    let accum_before = pollster::block_on(pt.read_accum(&ctx)).unwrap();

    let denoised = pollster::block_on(pt.denoised(&ctx)).unwrap();
    assert!(ctx.take_errors().is_empty());
    assert_eq!(denoised.len(), noisy.len());
    assert!(denoised.iter().all(|v| v.is_finite()), "non-finite output");

    // The accumulation (ground truth) is unchanged by denoising.
    let accum_after = pollster::block_on(pt.read_accum(&ctx)).unwrap();
    assert_eq!(
        accum_before, accum_after,
        "denoising modified the accumulation buffer"
    );

    let r = display(&reference);
    let (dn, dd) = (display(&noisy), display(&denoised));
    let psnr_noisy = metrics::psnr(&dn, &r, 1.0);
    let psnr_den = metrics::psnr(&dd, &r, 1.0);
    let ssim_noisy = metrics::ssim(&dn, &r, W as usize, W as usize, 1.0);
    let ssim_den = metrics::ssim(&dd, &r, W as usize, W as usize, 1.0);
    eprintln!(
        "16 spp: PSNR noisy {psnr_noisy:.2} dB -> denoised {psnr_den:.2} dB; \
         SSIM {ssim_noisy:.4} -> {ssim_den:.4}"
    );
    assert!(
        psnr_den > psnr_noisy + 1.0,
        "denoised PSNR {psnr_den:.2} dB does not beat noisy {psnr_noisy:.2} dB by 1 dB"
    );
    assert!(
        ssim_den > ssim_noisy,
        "denoised SSIM {ssim_den:.4} does not beat noisy {ssim_noisy:.4}"
    );
}

/// Diagnostic (ignored): PSNR/SSIM over edge-stop settings on the Cornell development scene.
#[test]
#[ignore]
fn sweep_denoise_settings() {
    use glint_gpu::denoise::DenoiseSettings;
    let Some(ctx) = ctx() else { return };
    let Some(reference) = golden() else { return };
    let r = display(&reference);
    let settings = RenderSettings {
        width: W,
        height: W,
        seed: 41,
    };
    let opts = PathTracerOptions {
        denoise: true,
        ..Default::default()
    };
    let mut pt =
        pollster::block_on(PathTracer::new(&ctx, &Scene::cornell_box(), settings, opts)).unwrap();
    pt.render_samples(&ctx, 16);
    let noisy = pollster::block_on(pt.read_image(&ctx)).unwrap();
    let dn = display(&noisy);
    eprintln!(
        "noisy: PSNR {:.2} SSIM {:.4}",
        metrics::psnr(&dn, &r, 1.0),
        metrics::ssim(&dn, &r, W as usize, W as usize, 1.0)
    );
    for sc in [0.02f32, 0.05, 0.1, 0.2, 0.4] {
        for sd in [0.05f32, 0.2] {
            let s = DenoiseSettings {
                sigma_color: sc,
                sigma_depth: sd,
                ..Default::default()
            };
            pt.set_denoise_settings(&ctx, s).unwrap();
            let out = pollster::block_on(pt.denoised(&ctx)).unwrap();
            let d = display(&out);
            eprintln!(
                "sigma_color {sc:<5} sigma_depth {sd:<5}: PSNR {:.2} SSIM {:.4}",
                metrics::psnr(&d, &r, 1.0),
                metrics::ssim(&d, &r, W as usize, W as usize, 1.0)
            );
        }
    }
}

/// Held-out scenes (not used for tuning): 16 spp denoised against a 1024 spp Glint reference of
/// each scene. Diagnostic (ignored): run with `--ignored --nocapture`.
#[test]
#[ignore]
fn heldout_scenes_denoise_fallback() {
    let Some(ctx) = ctx() else { return };
    for name in ["furnace-inside", "glass-edge", "glass-prism"] {
        let scene = Scene::builtin(name).expect("builtin scene");
        let render = |spp: u32, seed: u32, denoise: bool| {
            let opts = PathTracerOptions {
                denoise,
                ..Default::default()
            };
            let settings = RenderSettings {
                width: W,
                height: W,
                seed,
            };
            let mut pt = pollster::block_on(PathTracer::new(&ctx, &scene, settings, opts)).unwrap();
            pt.render_samples(&ctx, spp);
            let noisy = pollster::block_on(pt.read_image(&ctx)).unwrap();
            let den = denoise.then(|| pollster::block_on(pt.denoised(&ctx)).unwrap());
            (noisy, den)
        };
        let (reference, _) = render(1024, 77, false);
        let (noisy, den) = render(16, 78, true);
        let den = den.unwrap();
        let r = display(&reference);
        let (dn, dd) = (display(&noisy), display(&den));
        eprintln!(
            "{name:<15} 16 spp: PSNR {:.2} -> {:.2} dB; SSIM {:.4} -> {:.4}",
            metrics::psnr(&dn, &r, 1.0),
            metrics::psnr(&dd, &r, 1.0),
            metrics::ssim(&dn, &r, W as usize, W as usize, 1.0),
            metrics::ssim(&dd, &r, W as usize, W as usize, 1.0),
        );
    }
}

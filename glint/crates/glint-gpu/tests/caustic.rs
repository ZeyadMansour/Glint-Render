//! M6 caustic measurements on the `glass-water-caustic` scene.
//!
//! Brief §5.6 asks for an equal-time comparison against the baseline. For each configuration
//! this test renders K independent seeds at S samples per pixel and reports:
//!   * `var`: the mean over a floor region under the water sphere of the per-pixel variance
//!     across seeds (luminance, unbiased, K − 1 denominator);
//!   * `t`: wall-clock seconds per run (render + readback, after pipeline creation);
//!   * `eff = var · t`: the equal-time efficiency figure, lower is better, since variance per
//!     unit time scales as var·t for the same estimator;
//!   * `bias`: mean over the same region of (run mean − reference), where the reference is a
//!     long render with a separate seed.
//!
//! Ignored by default (renders many samples). Run with:
//!   cargo test -q --release -p glint-gpu --test caustic -- --ignored --nocapture
//! Environment: GLINT_CAUSTIC_SPP (default 64), GLINT_CAUSTIC_SEEDS (default 8),
//! GLINT_CAUSTIC_REF_SPP (default 2048), GLINT_CAUSTIC_SEED0 (first seed of the measured
//! renders, default 0; set it to repeat a measurement on fresh seeds). Timings on the
//! software adapter are indicative only.

use std::time::Instant;

use glint_core::{RenderSettings, Scene};
use glint_gpu::{ContextOptions, GpuContext, PathTracer, PathTracerOptions};

const W: usize = 128;
/// Floor region under the water sphere, in pixels: x0, y0 (inclusive) to x1, y1 (exclusive).
const ROI: (usize, usize, usize, usize) = (48, 74, 80, 88);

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

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Render one seed at `spp` samples. Returns the image (RGB f32) and seconds for render + readback.
fn render(ctx: &GpuContext, seed: u32, spp: u32, opts: &PathTracerOptions) -> (Vec<f32>, f64) {
    let scene = Scene::glass_water_caustic();
    let mut pt = pollster::block_on(PathTracer::new(
        ctx,
        &scene,
        RenderSettings {
            width: W as u32,
            height: W as u32,
            seed,
        },
        *opts,
    ))
    .unwrap();
    let t0 = Instant::now();
    pt.render_samples(ctx, spp);
    let img = pollster::block_on(pt.read_image(ctx)).unwrap();
    (img, t0.elapsed().as_secs_f64())
}

/// Luminance of pixel `i` (RGB f32 layout, row-major).
fn lum(img: &[f32], i: usize) -> f32 {
    0.2126 * img[3 * i] + 0.7152 * img[3 * i + 1] + 0.0722 * img[3 * i + 2]
}

fn roi_indices() -> Vec<usize> {
    let (x0, y0, x1, y1) = ROI;
    (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| y * W + x))
        .collect()
}

#[test]
#[ignore]
fn caustic_baseline_equal_time() {
    let Some(ctx) = ctx() else { return };
    let spp = env_u32("GLINT_CAUSTIC_SPP", 64);
    let seeds = env_u32("GLINT_CAUSTIC_SEEDS", 8);
    let ref_spp = env_u32("GLINT_CAUSTIC_REF_SPP", 2048);
    let opts = PathTracerOptions::default();
    let idx = roi_indices();

    // Reference: one long render with a seed outside the measured set.
    let (reference, ref_secs) = render(&ctx, 9_999, ref_spp, &opts);
    let ref_lum: Vec<f32> = idx.iter().map(|&i| lum(&reference, i)).collect();
    let ref_mean = ref_lum.iter().sum::<f32>() / ref_lum.len() as f32;
    eprintln!("reference: {ref_spp} spp in {ref_secs:.2} s, ROI mean luminance {ref_mean:.4}");

    let mut runs = Vec::new();
    let mut secs = 0.0;
    for seed in 0..seeds {
        let (img, t) = render(&ctx, seed, spp, &opts);
        secs += t;
        runs.push(img);
    }
    let t_run = secs / seeds as f64;

    // Per-pixel mean and unbiased variance across seeds, averaged over the ROI.
    let mut var_sum = 0.0f64;
    let mut bias_sum = 0.0f64;
    for (k, &i) in idx.iter().enumerate() {
        let vals: Vec<f32> = runs.iter().map(|r| lum(r, i)).collect();
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var =
            vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (vals.len() - 1) as f32;
        var_sum += var as f64;
        bias_sum += (mean - ref_lum[k]) as f64;
    }
    let n = idx.len() as f64;
    let var = var_sum / n;
    let bias = bias_sum / n;
    eprintln!(
        "baseline: {spp} spp × {seeds} seeds | var {var:.5} | t {t_run:.4} s/run | eff var·t {:.6} | bias {bias:+.5}",
        var * t_run
    );
    assert!(ctx.take_errors().is_empty());
}

/// Per-configuration statistics over the ROI.
struct Stats {
    /// Mean over ROI pixels of the per-pixel variance across seeds.
    var: f64,
    /// Mean over the ROI of (run mean − reference).
    bias: f64,
    /// Standard error of `bias` from the spread of per-seed ROI means (run noise only).
    bias_se: f64,
    /// Seconds per run.
    t: f64,
}

fn measure(
    ctx: &GpuContext,
    opts: &PathTracerOptions,
    spp: u32,
    seeds: u32,
    ref_lum: &[f32],
) -> Stats {
    let idx = roi_indices();
    let mut runs = Vec::new();
    let mut secs = 0.0;
    // Warm-up render: pipeline compilation is excluded from the timings.
    let _ = render(ctx, 77_777, 1, opts);
    let seed0 = env_u32("GLINT_CAUSTIC_SEED0", 0);
    for seed in seed0..seed0 + seeds {
        let (img, t) = render(ctx, seed, spp, opts);
        secs += t;
        runs.push(img);
    }
    let mut var_sum = 0.0f64;
    let mut bias_sum = 0.0f64;
    for (k, &i) in idx.iter().enumerate() {
        let vals: Vec<f32> = runs.iter().map(|r| lum(r, i)).collect();
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var =
            vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (vals.len() - 1) as f32;
        var_sum += var as f64;
        bias_sum += (mean - ref_lum[k]) as f64;
    }
    let n = idx.len() as f64;
    let roi_means: Vec<f64> = runs
        .iter()
        .map(|r| idx.iter().map(|&i| lum(r, i) as f64).sum::<f64>() / n)
        .collect();
    let mm = roi_means.iter().sum::<f64>() / seeds as f64;
    let sd2 = roi_means.iter().map(|m| (m - mm) * (m - mm)).sum::<f64>() / (seeds - 1) as f64;
    Stats {
        var: var_sum / n,
        bias: bias_sum / n,
        bias_se: (sd2 / seeds as f64).sqrt(),
        t: secs / seeds as f64,
    }
}

/// MNEE (FLAG_MNEE) against the baseline at equal samples and equal time. The reference is a
/// long baseline render, so the MNEE bias column also checks that the two estimators agree.
#[test]
#[ignore]
fn caustic_mnee_vs_baseline() {
    let Some(ctx) = ctx() else { return };
    let spp = env_u32("GLINT_CAUSTIC_SPP", 64);
    let seeds = env_u32("GLINT_CAUSTIC_SEEDS", 8);
    let ref_spp = env_u32("GLINT_CAUSTIC_REF_SPP", 2048);
    let base = PathTracerOptions::default();
    let mnee = PathTracerOptions {
        mnee: true,
        ..Default::default()
    };
    let idx = roi_indices();
    let (reference, ref_secs) = render(&ctx, 9_999, ref_spp, &base);
    let ref_lum: Vec<f32> = idx.iter().map(|&i| lum(&reference, i)).collect();
    let ref_mean = ref_lum.iter().sum::<f32>() / ref_lum.len() as f32;
    // Standard error of the reference, from its own variance at ref_spp (via the baseline
    // per-sample variance measured below).
    eprintln!("reference: {ref_spp} spp in {ref_secs:.2} s, ROI mean luminance {ref_mean:.4}");

    let b = measure(&ctx, &base, spp, seeds, &ref_lum);
    // The reference's own noise: the baseline's per-seed ROI-mean spread scaled to ref_spp.
    let ref_se = b.bias_se * (seeds as f64 * spp as f64 / ref_spp as f64).sqrt();
    let show = |name: &str, spp: u32, s: &Stats| {
        let se = (s.bias_se * s.bias_se + ref_se * ref_se).sqrt();
        eprintln!(
            "{name}: {spp} spp | var {:.5} | t {:.4} s | var·t {:.6} | bias {:+.5} ± {se:.5} ({:+.1}σ)",
            s.var,
            s.t,
            s.var * s.t,
            s.bias,
            s.bias / se
        );
    };
    show("baseline", spp, &b);
    let m = measure(&ctx, &mnee, spp, seeds, &ref_lum);
    show("mnee    ", spp, &m);
    eprintln!(
        "equal-spp variance reduction {:.2}x | equal-time (var·t) reduction {:.2}x",
        b.var / m.var,
        (b.var * b.t) / (m.var * m.t)
    );
    // Equal-time check by construction: give MNEE the spp it can afford in the baseline's time.
    let spp_eq = ((spp as f64) * b.t / m.t).floor().max(1.0) as u32;
    let e = measure(&ctx, &mnee, spp_eq, seeds, &ref_lum);
    show("mnee eqt", spp_eq, &e);
    eprintln!(
        "equal-time: mnee {spp_eq} spp in {:.4} s vs baseline {spp} spp in {:.4} s | variance reduction {:.2}x",
        e.t,
        b.t,
        b.var / e.var
    );
    assert!(ctx.take_errors().is_empty());
}

/// All M6 techniques against the baseline: equal samples, then equal time (each technique
/// gets the samples it can afford in the baseline's time). Reference: a long baseline render.
#[test]
#[ignore]
fn caustic_techniques() {
    let Some(ctx) = ctx() else { return };
    let spp = env_u32("GLINT_CAUSTIC_SPP", 64);
    let seeds = env_u32("GLINT_CAUSTIC_SEEDS", 8);
    let ref_spp = env_u32("GLINT_CAUSTIC_REF_SPP", 2048);
    let base = PathTracerOptions::default();
    let configs = [
        (
            "mnee",
            PathTracerOptions {
                mnee: true,
                ..Default::default()
            },
        ),
        (
            "guiding",
            PathTracerOptions {
                guiding: true,
                ..Default::default()
            },
        ),
        (
            "mnee+guiding",
            PathTracerOptions {
                mnee: true,
                guiding: true,
                ..Default::default()
            },
        ),
    ];
    let idx = roi_indices();
    let (reference, ref_secs) = render(&ctx, 9_999, ref_spp, &base);
    let ref_lum: Vec<f32> = idx.iter().map(|&i| lum(&reference, i)).collect();
    let ref_mean = ref_lum.iter().sum::<f32>() / ref_lum.len() as f32;
    eprintln!("reference: {ref_spp} spp in {ref_secs:.2} s, ROI mean luminance {ref_mean:.4}");
    let b = measure(&ctx, &base, spp, seeds, &ref_lum);
    let ref_se = b.bias_se * (seeds as f64 * spp as f64 / ref_spp as f64).sqrt();
    let row = |name: &str, spp: u32, s: &Stats, vb: f64| {
        let se = (s.bias_se * s.bias_se + ref_se * ref_se).sqrt();
        eprintln!(
            "| {name:<22} | {spp:>4} | {:>8.5} | {:>7.4} | {:>9.6} | {:>5.2}x | {:+.5} ± {se:.5} ({:+.1}σ) |",
            s.var,
            s.t,
            s.var * s.t,
            vb / s.var,
            s.bias,
            s.bias / se
        );
    };
    eprintln!("| config | spp | var | t (s) | var·t | var reduction | bias vs reference |");
    eprintln!("|---|---|---|---|---|---|---|");
    row("baseline", spp, &b, b.var);
    for (name, opts) in &configs {
        let m = measure(&ctx, opts, spp, seeds, &ref_lum);
        row(&format!("{name} (equal spp)"), spp, &m, b.var);
        let spp_eq = ((spp as f64) * b.t / m.t).floor().max(1.0) as u32;
        let e = measure(&ctx, opts, spp_eq, seeds, &ref_lum);
        row(&format!("{name} (equal time)"), spp_eq, &e, b.var);
    }
    assert!(ctx.take_errors().is_empty());
}

/// Unbiasedness of the M6 techniques: the ROI mean over `chunks` independent long renders of
/// each estimator, with its standard error from the chunk spread, compared with the baseline's.
/// (The single-reference bias column above is itself noisy: the baseline is heavy-tailed.)
#[test]
#[ignore]
fn caustic_unbiased() {
    let Some(ctx) = ctx() else { return };
    let spp = env_u32("GLINT_UNBIASED_SPP", 1024);
    let chunks = env_u32("GLINT_UNBIASED_CHUNKS", 16);
    // Seed offset: use a fresh range for an independent run (default: the original 50 000).
    let seed0 = env_u32("GLINT_UNBIASED_SEED", 50_000);
    let idx = roi_indices();
    let roi_mean =
        |img: &[f32]| idx.iter().map(|&i| lum(img, i) as f64).sum::<f64>() / idx.len() as f64;
    let run = |opts: &PathTracerOptions| {
        let means: Vec<f64> = (0..chunks)
            .map(|c| roi_mean(&render(&ctx, seed0 + c, spp, opts).0))
            .collect();
        let m = means.iter().sum::<f64>() / chunks as f64;
        let v = means.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (chunks - 1) as f64;
        (m, (v / chunks as f64).sqrt())
    };
    let only = std::env::var("GLINT_UNBIASED_ONLY").unwrap_or_default();
    let (mb, sb) = if let Ok(v) = std::env::var("GLINT_UNBIASED_BASE") {
        // A previously measured baseline "mean,se" (saves re-rendering it).
        let mut it = v.split(',').map(|x| x.parse::<f64>().unwrap());
        (it.next().unwrap(), it.next().unwrap())
    } else {
        run(&PathTracerOptions::default())
    };
    eprintln!("baseline     : ROI mean {mb:.5} ± {sb:.5} ({chunks} × {spp} spp)");
    for (name, opts) in [
        (
            "mnee",
            PathTracerOptions {
                mnee: true,
                ..Default::default()
            },
        ),
        (
            "guiding",
            PathTracerOptions {
                guiding: true,
                ..Default::default()
            },
        ),
        (
            "mnee+guiding",
            PathTracerOptions {
                mnee: true,
                guiding: true,
                ..Default::default()
            },
        ),
    ] {
        if !only.is_empty() && only != name {
            continue;
        }
        let (m, s) = run(&opts);
        let se = (s * s + sb * sb).sqrt();
        eprintln!(
            "{name:<13}: ROI mean {m:.5} ± {s:.5} | difference {:+.5} ± {se:.5} ({:+.1}σ)",
            m - mb,
            (m - mb) / se
        );
    }
    assert!(ctx.take_errors().is_empty());
}

/// Diagnostic: where in the image MNEE and the baseline differ. Prints an 8×8-pixel block
/// map of (mnee − baseline) / standard error, from independent chunks.
#[test]
#[ignore]
fn caustic_mnee_difference_map() {
    let Some(ctx) = ctx() else { return };
    let spp = env_u32("GLINT_UNBIASED_SPP", 512);
    let chunks = env_u32("GLINT_UNBIASED_CHUNKS", 8);
    const B: usize = 8;
    let nb = W / B;
    let blocks = |img: &[f32]| -> Vec<f64> {
        let mut v = vec![0.0; nb * nb];
        for y in 0..W {
            for x in 0..W {
                v[(y / B) * nb + x / B] += lum(img, y * W + x) as f64 / (B * B) as f64;
            }
        }
        v
    };
    let stats = |opts: &PathTracerOptions| {
        let runs: Vec<Vec<f64>> = (0..chunks)
            .map(|c| blocks(&render(&ctx, 50_000 + c, spp, opts).0))
            .collect();
        let n = chunks as f64;
        (0..nb * nb)
            .map(|k| {
                let m = runs.iter().map(|r| r[k]).sum::<f64>() / n;
                let v = runs.iter().map(|r| (r[k] - m) * (r[k] - m)).sum::<f64>() / (n - 1.0);
                (m, v / n)
            })
            .collect::<Vec<_>>()
    };
    let b = stats(&PathTracerOptions::default());
    let m = stats(&PathTracerOptions {
        mnee: true,
        ..Default::default()
    });
    eprintln!("block mean luminance (baseline), then (mnee - baseline)/se, rows top to bottom:");
    for y in 0..nb {
        let row: Vec<String> = (0..nb)
            .map(|x| format!("{:5.2}", b[y * nb + x].0))
            .collect();
        eprintln!("{}", row.join(" "));
    }
    for y in 0..nb {
        let row: Vec<String> = (0..nb)
            .map(|x| {
                let k = y * nb + x;
                format!(
                    "{:+5.1}",
                    (m[k].0 - b[k].0) / (m[k].1 + b[k].1).sqrt().max(1e-9)
                )
            })
            .collect();
        eprintln!("{}", row.join(" "));
    }
    assert!(ctx.take_errors().is_empty());
}

/// Diagnostic: render one MNEE sample and write the raw RGB f32 image (little-endian, row-major,
/// 128 × 128) to the path in GLINT_DUMP. Used by tests/scripts/mnee_rootcheck, which patches the
/// kernel so each pixel reports solver root counts for one (floor point, light point) pair.
#[test]
#[ignore]
fn caustic_dump() {
    let Some(ctx) = ctx() else { return };
    let Ok(path) = std::env::var("GLINT_DUMP") else {
        eprintln!("GLINT_DUMP not set; nothing to do");
        return;
    };
    let opts = PathTracerOptions {
        mnee: true,
        ..Default::default()
    };
    let (img, _) = render(&ctx, 1, 1, &opts);
    let bytes: Vec<u8> = img.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    eprintln!("wrote {} floats to {path}", img.len());
    assert!(ctx.take_errors().is_empty());
}

# Validation

Every rendering feature is validated against an independent reference or an
analytic answer before it is optimised (brief §11). This page lists the gates
that exist today and how to reproduce them.

## Gates (all run in CI on Mesa lavapipe, `GLINT_REQUIRE_GPU=1`)

| Test (`crates/glint-gpu/tests/validation.rs`) | What it proves | Pass criterion |
|---|---|---|
| `white_furnace_convex_sphere_is_exactly_white` | cosine sampling normalisation: albedo 1 under unit light loses/gains no energy | every pixel within 1e-4 of 1.0 |
| `furnace_albedo_half_…` | albedo is applied exactly once per bounce | sphere 0.5, background 1.0 |
| `enclosed_furnace_with_interreflection_…` | multi-bounce transport + Russian roulette are unbiased: closed cube, ρ = 0.5, emission 0.5 ⇒ L = e/(1-ρ) = 1 | image mean within 0.5% of 1 (measured error ≪ that) |
| `bvh_traversal_equals_brute_force` (+ `_on_triangle_soup`) | GPU BVH traversal returns the same closest hit as testing every triangle (44-triangle Cornell box and a 3000-triangle random soup) | ≤ 0.1% of values differ by more than 1e-4 |
| `tiling_does_not_change_the_image` | tiled dispatch is invisible (16 px vs 128 px tiles) | bit-identical |
| `rendering_is_deterministic_and_seed_dependent` | determinism contract | same seed ⇒ identical, new seed ⇒ different |
| `error_converges_with_inverse_sqrt_n_slope` | no bias floor at 16–256 spp | log-log RMSE slope in [-0.58, -0.42] (measured -0.499) |
| `cornell_box_matches_mitsuba_reference` | agreement with Mitsuba 3 | see below |

CPU-side unit tests (`glint-core`, 19 tests): BVH invariants (every triangle
reachable exactly once, child bounds nested in parent bounds, empty and
degenerate inputs), BVH == brute force on random rays, ray/triangle and
ray/sphere edge cases including a 100k-ray crack test along a shared edge, and
the image metrics. `glint-shaders` asserts that every shared struct has the
same size and member offsets in Rust and WGSL.

### How the Mitsuba comparison works

Per-pixel comparison is meaningless at 1024 spp without next-event estimation,
so both images are reduced to 16×16 block means. The Glint-vs-Mitsuba block RMS
is compared with the RMS expected from noise alone, measured from two
independent Glint renders, `rms(a-b)/√2`. A ratio near 1 means the difference
is noise; bias pushes it above 1. The gate is ratio < 1.5 and per-channel mean
within 1%.

| Metric (1024 spp vs 32768 spp reference, 128×128) | Value |
|---|---|
| block RMS ÷ noise-only RMS | **1.03** |
| mean RGB, Glint | 0.4434, 0.3531, 0.2096 |
| mean RGB, Mitsuba | 0.4433, 0.3531, 0.2095 |
| full-resolution RMSE / relMSE | 0.035 / 0.0166 |
| PSNR / SSIM (display range, noisy input) | 29.2 dB / 0.75 |

The full-resolution numbers are dominated by Glint's noise (BSDF sampling only
until NEE lands in M2); they are recorded as the baseline for the M2 gate.

### Negative controls (the gates can fail)

Run during M1 by editing the shader and restoring it:

| Injected bug | Result |
|---|---|
| throughput × 1.02 per bounce | enclosed furnace fails: mean 1.0197 |
| uniform-radius instead of cosine-weighted hemisphere sampling | Mitsuba gate fails: ratio 24.2, mean RGB off by 2% |

## Matching conventions between Glint and Mitsuba

* Diffuse surfaces scatter on both sides (`twosided` BSDF in Mitsuba).
* Area emitters radiate from the front side `cross(v1-v0, v2-v0)`.
* Light quad albedo is 0 (it only emits).
* Mitsuba's `max_depth` = Glint `max_bounces + 1` (32 + 1).
* Box pixel filter of width 1; vertical field of view.
* Both renderers read the *same* scene, serialised by `glint scene-dump`.

## Regenerating the reference

```sh
python3 -m pip install mitsuba numpy          # tested with Mitsuba 3.9.1
cargo run --release -p glint-cli -- scene-dump cornell --width 128 --height 128 > tests/scenes/cornell_128.json
python3 tests/scripts/render_mitsuba.py tests/scenes/cornell_128.json \
        tests/golden/cornell_128_mitsuba_32768spp.pfm 32768   # about 10 minutes on 4 cores
```

Images are stored as little-endian PFM (`glint compare a.pfm b.pfm` prints the
metrics). pbrt-v4 is not yet used as a second reference.

## M2 additions

| Test | What it proves | Result |
|---|---|---|
| `ggx_albedo_matches_mitsuba` (CPU, glint-core) | GGX + VNDF directional albedo | 0.302–0.307 vs Mitsuba 0.3115 (alpha 1); within 0.02 at alpha 0.5 (ref 0.6960) |
| `rough_conductor_sphere_matches_mitsuba_directional_albedo` (GPU) | the GPU BSDF against Mitsuba | 0.3101 vs 0.3115 |
| `energy_never_exceeds_one` | energy conservation | E ≤ 1.01 across metal/rough/specular cases |
| `reciprocity`, `pdf_integral_equals_valid_sample_fraction`, `sampled_pdf_matches_pdf_function` | the sampling density is exact and consistent | within 2% / 1e-4 |
| `lambert_is_exact_at_grazing_angles` | regression for the Fresnel leak | exact Lambert at z = 0.02 … 0.5 |
| `error_converges_with_inverse_sqrt_n_slope` (with NEE) | convergence | slope −0.503 |
| `cornell_box_matches_mitsuba_reference` (with NEE) | agreement with Mitsuba | block ratio 1.18; mean 0.4432 vs 0.4433 |

NEE vs BSDF-only error against the golden image: see `docs/reports/M2.md`.

**Known gap:** a negative control that breaks the NEE MIS weight shifts the
Cornell mean by only 0.2%, which the current gates do not catch. A sensitive
test needs a poor-BSDF-sampling scene; it is not written yet.

## Not yet covered

FLIP, pbrt-v4 references, a CPU-vs-GPU kernel oracle for intersection (the
Mitsuba comparison and brute-force equality cover it indirectly), and Sobol
sampler uniformity tests (the sampler is PCG until then).

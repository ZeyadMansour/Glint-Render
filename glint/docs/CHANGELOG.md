# Changelog

## M7 — Product polish (in progress, 2026-12-04)

* Public TypeScript API: scene loading (URL, files, .glb bytes, material hook), camera and
  pointer controls, lighting and render settings, display settings without restart, stop
  conditions, PNG / 16-bit PNG / EXR export, resize, reconfigure, events, typed `GlintError`s.
* Engine: runtime camera, bounce limit and environment; exposure and tone map in the present
  pass; render loop paced on GPU completion (at most two frames in flight).
* Three.js and Babylon.js adapters; library build (`dist-lib`) usable without a bundler.
* Gallery demo app and docs site (`docs/guide/`, rendered into `dist/docs/`).
* Browser tests for the API (28), adapters (9), gallery (9) and quickstart (3), added to CI.
* CI green again (native and web): Rust 1.100 clippy fixes, asset script path, and a Vulkan
  driver for Chromium in the web job. Device-loss recovery reports an error after 5 minutes
  without a new device. See `docs/reports/M7.md`.
* Browser API: HDR environment maps (`setEnvironmentMap`, `setSky`), stop at a noise target
  (`targetNoise`, `noiseEstimate`), spectral mode (`spectral: true`).
* Glint Render, the installable web app (`web/app.html`): scenes, HDR / sky lighting, render
  until clean, PNG / EXR export, works offline after the first visit, installs on iPhone.
  Live at https://glint-render.pages.dev (Cloudflare Pages). CI deploys it from a fast site
  build on pushes to the Glint branch or main; the browser tests run in parallel.

## M6 — Caustics research (2026-12-04)

* Manifold NEE through glass spheres (`PathTracerOptions::mnee`, CLI `--mnee`, web mode bit 32):
  planar root finding, exact ray-differential Jacobian, MIS with ownership decided on the chain
  itself (MNEE_JAC_MAX = 2). 3.1–3.8× lower variance at equal time on `glass-water-caustic`
  (software adapter), about 4.7–5.3× derived for an iPhone GPU; unbiased.
* Path guiding (`PathTracerOptions::guiding`, CLI `--guiding`, web mode bit 64): unbiased, but no
  gain on this scene (0.43–0.56× at equal time).
* `GlintWeb.createBuiltin` and the phone benchmark page `web/bench.html`.
* MNEE root check against a dense f64 ground truth (`tests/scripts/mnee_rootcheck`).
* Write-ups in `docs/research/`; report in `docs/reports/M6.md`.

## M5 — Denoising (2026-12-02)

* AOV pass (`aov.wgsl`): albedo, normal and depth guides for the denoisers.
* À-trous fallback denoiser (5 edge-aware steps, after Dammertz 2010 / SVGF): the default.
* Neural denoiser v3 (dilated residual FCN, 40,771 parameters) in WebGPU compute, opt-in via
  `PathTracerOptions::denoise_neural`. It beats the fallback on PSNR and SSIM on almost every
  held-out scene, but not on FLIP on every clean scene, so it stays opt-in.
* Experiments v4–v8 (edge-aware loss, guides through glass, two guide sets, more scenes, longer
  schedule) measured and not adopted.
* Not yet: phone timing of the neural denoiser. See `docs/reports/M5.md`.

## M4 — Performance (partial, 2026-12-02)

* `glint render --json` benchmark output and a device throughput table (`docs/benchmarks.md`).
* GPU ray counter (`--count-rays`, exact counts): 100.5 M rays/s on an iPhone GPU (Sponza).
* 512 px tiles: 1.55× faster than the M2 configuration on the iPhone, image bit-exact.
* Wide BVH (two layouts) and 16-byte quantised nodes measured on the iPhone and reverted:
  traversal cost is node visits, not triangle tests.
* Not met: rays/sec on three GPU classes (one real GPU available). Material sorting and f16 /
  subgroup paths not done. See `docs/reports/M4.md`.

## M3 — Spectral (2026-12-01)

* Spectral CPU reference: CIE 1931 matching (Wyman 2013), hero-wavelength sampling (Wilkie 2014),
  sigmoid RGB uplift (Jakob & Hanika 2019), Cauchy dispersion, smooth dielectric transmission.
* GPU `--spectral` mode with 4 hero wavelengths, in the megakernel and the wavefront kernel,
  textured materials included.
* Validation: furnace 0.9995, uplift worst error 1e-5, spectral vs RGB within 0.1%, prism
  dispersion against Snell's law (Mitsuba 3.9.1 does not disperse its named `bk7` spectrum).
* Limits: grey emission, constant environment. See `docs/reports/M3.md`.

## M2 — Production foundation, first slice (partial, 2026-12-01)

* Next-event estimation to area emitters, MIS with the power heuristic against
  BSDF sampling (about 2.8× lower RMSE and 36× lower relMSE at equal spp).
* Principled BSDF: Lambert and GGX with visible-normal sampling, Schlick Fresnel,
  reciprocal diffuse coupling. CPU reference (`glint-core::bsdf`) and WGSL twin.
  Cross-checked against Mitsuba 3 `roughconductor`.
* ACES tone mapping (CLI `--tonemap aces`).
* glTF 2.0 import (triangles, node transforms, metallic-roughness and emissive
  factors); `glint render --gltf`; Damaged Helmet renders.
* Material layout extended (48-byte `GpuMaterial`, 80-byte `PathParams`, new
  `GpuEmitter`), all layout-tested.
* Fixed during M2: Fresnel leaking into Lambert at grazing angles; texture-masked
  emission lighting a whole surface.
* Per-vertex shading normals, base-colour / metallic-roughness / normal-map
  textures (1024² layers), tangent-space normal mapping; textured quad GPU test.
* Not yet: wavefront, TLAS/instancing, emissive textures, HDRI, Sobol, Sponza.
  See `docs/reports/M2.md`.

## M1 — Minimal path tracer (2026-12-01)

* Scene model (triangles, spheres, diffuse + emissive materials, pinhole
  camera, constant environment) with builders for the Cornell box, furnace
  scenes and a random triangle soup.
* Binned-SAH BVH (16 bins, ≤4 triangles per leaf, depth-first layout with
  adjacent siblings), CPU traversal oracle, invariant tests.
* `pathtrace.wgsl`: megakernel with cosine-weighted diffuse sampling, Russian
  roulette, brute-force and BVH traversal; tiled dispatch with one submission
  per tile; deterministic per-pixel RNG.
* Image metrics (RMSE, relMSE, PSNR, SSIM) in `glint-core`; PFM I/O.
* `glint render | compare | scene-dump`; Mitsuba 3 reference script and a
  32768 spp golden image.
* Validation gates: white furnace (convex and enclosed), BVH == brute force,
  tiling invariance, determinism, convergence slope -0.499, Mitsuba agreement
  (ratio 1.03). See `docs/validation.md`.
* Web demo now path-traces the Cornell box; new `readRegionMean` and
  `bruteForce` options in the TypeScript API.

## M0 — Foundation (2026-12-01)

* Cargo workspace with the eight crates from the brief (§5.1) under `glint/`.
* WGSL preprocessor: `#include` (once-only), `#define`, `#ifdef/#ifndef/#else/#endif`,
  plus a line map for errors in the original source. Shaders are embedded at build time.
* naga validation of every kernel in every define variant, and CPU/WGSL struct layout tests.
* `GpuContext`: capability detection, raised storage limits, device-lost and
  uncaptured-error tracking, error scopes, and async readback on both targets.
* Hash self-test kernel, bit-exact against the CPU on native (lavapipe/Vulkan)
  and in Chromium (SwiftShader WebGPU), using watchdog-safe chunked dispatch
  with dynamic uniform offsets.
* Hello renderer: compute-rasterised, jittered progressive accumulation into an
  f32 buffer, plus a resolve/present pass (sRGB OETF applied in-shader for UNORM canvases).
* `glint` CLI: `info`, `selftest`, `hello`.
* TypeScript API (`Glint.create`, `selfTest`, `start/stop/reset`, `readPixel`,
  `dispose`, automatic device-loss recovery) and demo page.
* CI: fmt, clippy (`-D warnings`, native and wasm32), tests with GPU required
  on lavapipe, license audit, CLI render artifact, WASM release build, and a
  headless Chromium WebGPU smoke test.

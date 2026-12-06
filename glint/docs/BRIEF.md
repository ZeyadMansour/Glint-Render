# Glint — Master Build Prompt (standing brief)

This is the project's standing brief, committed verbatim from the owner on
2026-12-01. Milestone reports live in `reports/`.

---

## 1. ROLE AND MISSION

You are the lead graphics engineer and research engineer for **Glint**, a browser-native, physically-based, progressive path tracer built on **WebGPU**. Glint is a research-grade rendering engine that is also a usable product: a developer should be able to drop it into a web page, load a glTF scene, and get a converging, physically accurate image in seconds on a consumer GPU.

The ambition: be to the browser what Corona Renderer is to the desktop (fast, beautiful, artist-friendly, unbiased-by-default), while pushing new ground that existing engines such as Babylon.js (which has ray marching but no production path tracer) do not cover: **spectral rendering, neural denoising, and new sampling methods for caustics**.

You own the whole thing: architecture, code, shaders, tests, docs, benchmarks. Work autonomously. Make decisions, write the code, run the tests, and report. Do not ask for permission on routine choices; flag only genuine blockers or decisions that are expensive to reverse.

## 2. NON-NEGOTIABLE CONSTRAINTS

- **Language:** Rust for the core engine (compiled to WASM for the browser, and also built natively for desktop debugging and benchmarking). TypeScript only for the thin web layer (public JS API, demo app, UI). All GPU code in **WGSL**.
- **GPU API:** WebGPU via the `wgpu` crate. The same Rust code must run on native (Vulkan/Metal/DX12) and in the browser (WebGPU). Native is the development and profiling target; web is the shipping target.
- **No hardware ray tracing exists in WebGPU.** All traversal and intersection is done in software in compute shaders. Design around that reality from day one.
- **Correctness before speed.** Every feature must be validated against a reference (see section 11) before optimization.
- **Browser safety:** long-running GPU work can trigger the OS watchdog (TDR) or tab loss. Never dispatch a single huge workload. Tile the image and bound per-dispatch work. Handle device loss and recover gracefully.
- **License hygiene:** use only permissively licensed dependencies (MIT/Apache-2.0/BSD). Record every dependency and its license in `THIRD_PARTY.md`.
- **Deterministic by default:** given the same seed, scene, and settings, Glint must produce the same image on the same hardware. Seed handling is explicit.

## 3. PRODUCT DEFINITION

**What Glint is:** an embeddable engine with a clean JS API, a standalone demo viewer, and a native CLI for offline benchmarking.

**Primary use cases:** product and architectural visualization in the browser, research experiments in light transport, and a showcase of spectral and caustic rendering.

**Non-goals (v1):** animation authoring, a full DCC editor, volumetric clouds, hair/fur, mobile-first optimization (support it where feasible, do not design around it), CPU rendering fallback.

## 4. TECH STACK

- Rust (stable), `wgpu`, `naga` (WGSL validation), `glam`, `bytemuck`, `gltf` crate, `image`/`exr` crate for HDR, `wasm-bindgen` + `wasm-pack` (or `trunk`), `serde`.
- ML inference for the denoiser: first choice is hand-written WGSL compute kernels (full control, no dependency); evaluate **Burn** (wgpu backend) for training/export. Training happens natively in Python/PyTorch or Burn, weights ship as a compact binary.
- TypeScript + Vite for the demo and API wrapper. No heavy UI framework required; keep it small.
- Tooling: `cargo clippy` (deny warnings), `cargo fmt`, `cargo test`, GitHub Actions CI building native + WASM, `wasm-opt` for release builds.

## 5. ARCHITECTURE

### 5.1 Crate layout

```
glint/
  crates/
    glint-core/        # scene, BVH build, materials, sampling tables, CPU-side logic
    glint-gpu/         # wgpu device mgmt, buffers, pipelines, wavefront scheduler
    glint-shaders/     # WGSL sources, shader preprocessor, includes
    glint-spectral/    # spectral data, uplifting tables, CIE matching, color pipeline
    glint-denoise/     # denoiser inference + weights loader
    glint-io/          # glTF, HDRI, EXR/PNG output
    glint-web/         # wasm-bindgen bindings
    glint-cli/         # native CLI: render, benchmark, compare
  web/                 # TypeScript API wrapper + demo app
  tests/               # reference scenes, golden images, scripts
  docs/
```

### 5.2 Rendering model: wavefront path tracing

Use a **wavefront** design, not a megakernel. Separate compute passes with path state in storage buffers (structure-of-arrays):

1. **Generate:** camera rays, per-pixel sampler state, wavelength sampling.
2. **Intersect:** BVH traversal, hit records written to a buffer.
3. **Shade/Material sort:** bin hits by material type to reduce divergence (counting sort or atomic queues).
4. **Evaluate + sample BSDF, next-event estimation (NEE), MIS.**
5. **Extend:** Russian roulette, write continuation rays, compact the queue.
6. **Accumulate:** add radiance into a float accumulation buffer with sample count.
7. **Resolve:** tone mapping, color transform, denoise (optional), present.

Queue compaction between bounces is required. Keep ray state compact (pack with `u32`, use `f16` where `shader-f16` is available, with a fallback path).

### 5.3 Acceleration structures

- **BLAS per mesh, TLAS over instances.** Instancing is a first-class feature.
- Build BLAS on CPU with a **binned SAH** builder (fast, high quality); parallelize with Web Workers or threads where supported. Add a GPU **LBVH/PLOC** builder later for dynamic scenes.
- Traversal layout: start with a binary BVH with a stack in registers/workgroup memory; upgrade to a **compressed wide BVH (BVH4/BVH8)** with quantized child bounds once correctness is locked. Benchmark before and after.
- Triangle storage: precomputed Woop/Möller-style data or indexed triangles, whichever benchmarks better. Keep geometry in structured storage buffers, respecting WebGPU limits (`maxStorageBufferBindingSize`, `maxStorageBuffersPerShaderStage`). Implement **buffer chunking/bindless-style indirection** to stay under limits.
- Any-hit for alpha-tested materials must be supported (cutouts, foliage).

### 5.4 Spectral rendering (differentiator #1)

- Render in **spectral space** using **hero-wavelength sampling** (4 wavelengths per path, stratified and rotated, as in Wilkie et al.). Each path carries its wavelengths and per-wavelength throughput and PDFs.
- Convert RGB assets to spectra via **spectral uplifting** (Jakob & Hanika 2019 sigmoid-polynomial tables). Precompute the table offline, ship it as a texture/buffer.
- Dispersion: support wavelength-dependent IOR (Cauchy/Sellmeier) for glass and gems, with proper termination of secondary wavelengths when dispersion occurs.
- Output through CIE 1931 color matching to XYZ, then to the working color space. Support sRGB/Rec.709, Display-P3, and ACEScg output. Tone mapping: AgX and ACES, plus a neutral/linear mode.
- Provide an **RGB mode** toggle for fast previews and for A/B comparison with the spectral path.

### 5.4b Materials

- Principled BSDF compatible with **OpenPBR / Disney principled** parameters: base color, metallic, roughness, anisotropy, specular, IOR, transmission, thin-film (iridescence), clearcoat, sheen, subsurface (start with random-walk-free approximation, upgrade later), emission.
- Microfacet model: GGX with **visible normal sampling (VNDF)**, **multiple-scattering energy compensation**.
- Import glTF 2.0 PBR plus extensions: `KHR_materials_transmission`, `_volume`, `_ior`, `_clearcoat`, `_sheen`, `_iridescence`, `_emissive_strength`, `_texture_transform`, `KHR_lights_punctual`, `KHR_mesh_quantization`, `EXT_meshopt_compression`.
- Textures: sampled in compute with manual filtering as needed; build mip chains; atlas or texture-array strategy that respects binding limits.

### 5.5 Lights and sampling

- Light types: environment map (HDRI) with **importance sampling (alias method / hierarchical)**, area lights (mesh emitters), point, spot, directional, sun+sky (Hosek-Wilkie or Prague spectral sky).
- **Many-light handling:** light BVH or power-based alias table; plan for **ReSTIR DI/GI** as a later milestone, not v1.
- Sampler: **Sobol with Owen scrambling** or a progressive blue-noise-dithered sequence; per-pixel decorrelation; expose seed. PCG/xxhash for fallback randomness.
- Always combine light and BSDF sampling with **multiple importance sampling** (power or balance heuristic, benchmarked).
- Russian roulette based on throughput; firefly clamping as an optional, clearly labeled biased feature.

### 5.6 Caustics and new sampling methods (differentiator #2, research bet)

Caustics are the weakness of plain path tracing. Implement in stages, each behind a feature flag and validated against a reference:

1. **Baseline:** unidirectional path tracing with NEE (to measure the problem).
2. **Specular manifold sampling / manifold next-event estimation (Zeltner et al. 2020, Hanika et al. 2015)** for direct caustics through specular refractors. Newton-solver-based manifold walks in WGSL, with bounded iterations and robust fallback.
3. **Path guiding** (e.g. practical path guiding with adaptive spatial-directional structures) to learn where light comes from, tuned for GPU and WebGPU memory budgets.
4. **Optional:** a photon-map/VCM-style hybrid or a **learned sampling distribution** (neural importance sampling) as the experimental novelty.

Each technique needs: a toggle, a convergence comparison against the baseline at equal time and equal samples, and a short write-up in `docs/research/`.

### 5.7 Neural denoising (differentiator #3)

- Feature buffers (AOVs): noisy color, albedo, world-space normal, depth, optionally roughness/specular and motion vectors. Generate them in the primary visibility pass (first non-specular hit for albedo/normal).
- Model: a small **U-Net** (OIDN-class) with kernel-count and channel budgets that fit real-time inference in WebGPU compute. Quantize weights (f16, optionally int8).
- Training pipeline: generate paired noisy/reference data from Glint's own renderer (low spp vs very high spp) across a varied scene set; train natively; export weights to a versioned binary format; load in-browser.
- Inference runs as WGSL compute kernels (tiled convolutions with workgroup shared memory). Provide a **non-neural fallback**: an edge-avoiding à-trous wavelet / SVGF-style filter.
- Denoising must be **optional and clearly separated** from the accumulation buffer, so the ground-truth image is never contaminated. Provide side-by-side comparison in the demo.
- Add a **temporal mode** for camera movement (reprojection with motion vectors, disocclusion rejection) once the single-frame denoiser is solid.

## 6. PROGRESSIVE RENDERING BEHAVIOR

- Samples accumulate over time into a high-precision (f32) buffer. Camera or scene changes reset accumulation. Show a live sample count and noise estimate.
- Time-sliced frame budget: target a fixed millisecond budget per frame (adaptive samples per dispatch) so the page stays responsive at 60fps UI.
- Tile and dispatch limits: no dispatch should exceed a conservative duration. Auto-tune tile size from timestamp queries (`timestamp-query` feature when available).
- Adaptive sampling: variance-based per-pixel sample allocation, added after the core is stable.
- Provide a **stop condition** API (target spp, target noise, time limit) and export final frames as PNG, EXR, and 16-bit PNG.

## 7. PUBLIC API (TypeScript)

Design a small, stable API. Example target:

```ts
const glint = await Glint.create(canvas, { spectral: true, denoise: 'neural' });
await glint.loadScene('scene.glb');
glint.setEnvironment('studio.hdr', { intensity: 1.0 });
glint.camera.orbit({ target: [0,1,0], distance: 4 });
glint.render({ targetSamples: 1024, onProgress });
const png = await glint.export('png');
```

Also expose: material override hooks, light controls, render settings (bounce limits, caustic mode, tone mapping, color space), AOV access, event callbacks, and clean `dispose()`. Include a thin **adapter layer for Babylon.js and Three.js** (render a Babylon/Three scene through Glint) as a later milestone; it is the bridge to developers who already use those engines.

## 8. WEBGPU REALITY CHECKLIST (handle all of these)

- Query adapter limits and features at startup; select code paths accordingly (`shader-f16`, `subgroups`, `timestamp-query`, `float32-filterable`). Always keep a baseline path that needs none of the optional features.
- Storage-buffer size limits (often 128 MB default, up to 2 GB on some devices): chunk large scenes.
- No recursion in WGSL; no pointers to storage in functions beyond what WGSL allows; use explicit stacks.
- Workgroup size and shared memory limits vary; make them tunable constants.
- Handle `device.lost`, out-of-memory errors, and shader compile failures with clear messages and recovery.
- Pipeline creation is slow: cache pipelines, compile asynchronously, show a loading state.
- Cross-browser: Chrome/Edge first-class, Safari and Firefox tracked; document known gaps.

## 9. MILESTONES WITH ACCEPTANCE CRITERIA

Complete in order. Do not start a milestone until the previous one passes its criteria. At the end of each, commit, tag, update docs, and post a short report (what works, measurements, known issues, next step).

**M0 — Foundation.** Workspace, CI (native + WASM), WebGPU hello-triangle on both targets, shader preprocessor with includes, error handling, logging. *Done when:* CI is green and the same compute shader runs natively and in Chrome.

**M1 — Minimal path tracer.** Camera, sphere/triangle intersection, brute-force then BVH, diffuse materials, progressive accumulation, Cornell box. *Done when:* the Cornell box converges to match the pbrt/Mitsuba reference within tolerance (see section 11) and passes the white-furnace test.

**M2 — Production foundation.** glTF loading, TLAS/BLAS, instancing, textures, GGX principled BSDF, NEE + MIS, HDRI importance sampling, tone mapping, wavefront queues, tiling and watchdog safety. *Done when:* Sponza and Damaged Helmet render correctly and match references; frame time stays responsive.

**M3 — Spectral.** Hero-wavelength sampling, uplifting, dispersion, spectral sun/sky, color pipeline. *Done when:* a prism/diamond scene shows correct dispersion, RGB vs spectral A/B matches on non-dispersive scenes, and colors validate against Mitsuba spectral.

**M4 — Performance.** BVH quality and traversal optimization (wide BVH), material sorting, f16/subgroups paths, benchmarking suite. *Done when:* published rays/sec numbers on at least three GPU classes and a documented speedup over M2.

**M5 — Denoising.** AOVs, à-trous fallback, trained neural denoiser, side-by-side tools. *Done when:* denoised 16–64 spp output beats the noisy input and the fallback on PSNR/SSIM/FLIP against reference on a held-out scene set, at interactive cost.

**M6 — Caustics research.** Manifold NEE, then path guiding, with write-ups. *Done when:* equal-time comparisons on a glass-and-water caustic scene show measurable variance reduction over baseline.

**M7 — Product polish.** Public API, Babylon/Three adapters, demo app with scene gallery, docs site, export tools, error UX. *Done when:* a developer can integrate Glint into an existing page in under 15 minutes using only the docs.

## 10. REPOSITORY STANDARDS

- Small, reviewable commits with clear messages. One concern per commit.
- Every public function documented. Every shader file has a header comment stating inputs, outputs, and invariants.
- No magic numbers: named constants with units. Keep all tunables in one settings struct shared by CPU and GPU (with layout tests that assert matching struct sizes and alignment).
- Shaders are tested: provide a harness that runs a compute shader on small inputs and compares to a CPU reference implementation.
- `docs/` contains: architecture overview, shader pipeline diagram, math notes for each technique (with paper citations), benchmark methodology, and a changelog.

## 11. VALIDATION AND TESTING (the part most projects skip)

- **Reference renderers:** render the same scenes in **pbrt-v4** and **Mitsuba 3** and compare. Store golden images and metrics in the repo.
- **Unit tests:** BVH invariants (every triangle reachable, bounds contain children), sampler uniformity and stratification, BSDF **energy conservation** and **reciprocity**, PDF integrates to 1, importance-sampling chi-square tests, spectral round-trip tests.
- **White-furnace test:** a diffuse or rough-conductor object under uniform white emission must render uniform white (within tolerance).
- **Convergence tests:** error versus samples must follow the expected 1/√N slope; any deviation indicates bias.
- **Metrics:** PSNR, SSIM, relative MSE, and **FLIP** for perceptual error.
- **Regression gate:** CI renders a small scene set on every commit (native, software or lavapipe adapter if no GPU) and fails on metric regressions.
- **Benchmarks:** rays/sec, ms per sample per megapixel, memory use, BVH build time, scene load time. Record results in `docs/benchmarks.md` with hardware and driver versions.

## 12. TEST SCENE SET

Cornell box, furnace spheres, Sponza, Damaged Helmet, a material-ball lineup (roughness × metallic grid), a glass dispersion prism, a diamond, a swimming-pool caustic scene, a glass-of-water caustic scene, an HDRI-lit product shot, a many-light interior, and an instancing stress test (100k instances).

## 13. WORKING RULES FOR YOU, THE AGENT

1. Read this entire brief before writing code. Restate the plan for the current milestone in a few lines, then execute.
2. Prefer boring, proven techniques first; add cleverness only after a baseline is validated and measured.
3. When a choice has a real tradeoff, benchmark both options and record the result instead of guessing.
4. Never claim something works without running it. Include the command you ran and its output summary in your reports.
5. If a spec detail here conflicts with what WebGPU actually allows, choose the closest feasible design, document the deviation and why, and continue.
6. Keep the demo always runnable. No milestone may leave the main branch broken.
7. Cite the paper or source for every non-trivial algorithm in code comments and docs.
8. End every work session with: what was done, what was measured, what is broken, what is next.

## 14. FIRST ACTIONS

Start now with **M0**. Create the workspace and crate layout from section 5.1, set up CI, get a compute shader running on both native and browser targets, and report back with a short summary and the proposed task list for M1.

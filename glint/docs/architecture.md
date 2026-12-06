# Glint architecture

## Principles

1. **Compute-only rendering.** WebGPU has no hardware ray tracing, so every
   traversal and intersection runs in WGSL compute. The only render pass is
   the final resolve/present blit.
2. **One codebase, two targets.** `wgpu` gives the same Rust on native
   (Vulkan/Metal/DX12, used for development, profiling and CI) and the browser
   (WebGPU, the shipping target).
3. **Ground truth is sacred.** The f32 accumulation buffer is only written by
   sampling kernels. Tone mapping, denoising and presentation read it and write
   elsewhere.
4. **Bounded work.** No dispatch may exceed a conservative size
   (`MAX_WORKGROUPS_PER_DISPATCH`), so we never trip the OS GPU watchdog (TDR)
   or lose the tab. Large work is split into chunks selected by dynamic uniform
   offsets (see `glint-gpu/src/selftest.rs`).
5. **Deterministic.** All randomness derives from an explicit seed, pixel
   index and frame index via integer hashes that are bit-identical on CPU and
   GPU.

## Frame data flow (M0, the skeleton the path tracer will fill in)

```
 CPU (Rust)                         GPU (WGSL)
 ──────────                         ──────────
 RenderSettings ──► FrameUniforms ─► [uniform]
                                       │
                         ┌─────────────▼─────────────┐
                         │ sample kernel (compute)   │  M0: hello.wgsl
                         │  accum[p] += L, a += 1    │  M1+: generate → intersect
                         └─────────────┬─────────────┘       → shade → extend
                                       │ accum: array<vec4<f32>>
                    ┌──────────────────┼───────────────────┐
                    ▼                                      ▼
        present.wgsl (render pass)             readback (tests, export)
        rgb/a → tone map → sRGB → canvas       glint-io → PNG
```

From M2 the sample kernel becomes a **wavefront** pipeline (generate,
intersect, material sort, shade + NEE/MIS, extend with queue compaction,
accumulate) with structure-of-arrays path state in storage buffers.

## M1 path tracer

`PathTracer` (glint-gpu) uploads `Scene::to_gpu()` (BVH nodes, reordered
triangles, spheres, materials) and runs `kernels/pathtrace.wgsl`, a megakernel
(one invocation = one pixel = one sample) until the M2 wavefront split.

* **Estimator:** unidirectional, cosine-weighted diffuse sampling so
  `f·cosθ/pdf = albedo`; Russian roulette from bounce 3 with
  `q = clamp(max throughput, 0.05, 1)`; emission counted on front sides only;
  constant environment on escape. No NEE yet.
* **Tiling:** the image is split into `tile_size²` tiles (default 128). Each tile
  is its own dispatch and queue submission; tile parameters occupy one
  dynamic-offset uniform slot each, written once per sample.
* **RNG:** PCG32 seeded from `(seed, frame_index, pixel)`; independent of tile
  size, so tiling never changes the image. Sobol/Owen is planned for M2.
* **BVH:** binned SAH, depth-first, siblings adjacent. Spheres stay outside
  the BVH (few, brute-forced). Traversal stack is 64 entries, near child first.
* **Ray epsilon:** origins move 1e-4 along the facing normal, `t_min` is 1e-5
  (scene units are metres-scale). Revisit when scenes span orders of magnitude.

## M2 light transport

* **NEE + MIS.** At each vertex one emitter triangle is chosen uniformly by area
  (binary search on the cumulative-area table), a point is sampled on it, and a
  shadow ray is traced `1 - 1e-3` of the way to it. Each BSDF-sampled ray that
  hits an emitter adds its emission with the power-heuristic weight of the
  opposite strategy. Camera-visible emitters and spheres get weight 1.
* **BSDF.** `Bsdf::sample` returns `f`, `pdf` and `wi` with `pdf` the exact density
  of the sample (lobe mixture, VNDF). Samples below the horizon are discarded.
* **Shading frame.** Duff et al. (JCGT 2017) tangent with `b = n × t`; the
  shading normal faces the incoming ray (two-sided surfaces).

## Crates

| Crate | Responsibility |
|---|---|
| `glint-core` | Tunables (`settings.rs`: the single home of every constant), `#[repr(C)]` GPU structs (`gpu_types.rs`), CPU twins of shader math (`hash.rs`). Scene, BVH and sampling tables from M1. |
| `glint-shaders` | WGSL under `wgsl/`, embedded at build time (`build.rs`) so the browser needs no file access. Preprocessor: `#include` (once-only), `#define` (flags and whole-word values), `#ifdef/#ifndef/#else/#endif`. Output carries a line map so naga errors point at the original file and line. |
| `glint-gpu` | `GpuContext` (adapter/device, optional features, raised storage limits, device-lost and uncaptured-error hooks, error scopes), shader compilation with scoped errors, async readback (native: poll; web: event loop), the self-test and hello renderer. |
| `glint-io` | Accumulation resolve and PNG. glTF 2.0, HDRI, EXR later. |
| `glint-web` | `GlintWeb` wasm-bindgen class: canvas surface, frame loop entry, self-test, pixel readback, device-loss simulation. |
| `glint-cli` | `glint info | selftest | hello`, later `render | bench | compare`. |
| `glint-spectral`, `glint-denoise` | Placeholders with constants for M3 and M5. |

## Capability-driven code paths

`Capabilities` (glint-gpu/src/caps.rs) requests only the optional features the
adapter offers (`shader-f16`, `subgroups`, `timestamp-query`,
`float32-filterable`) and exports them as shader defines (`GLINT_F16`,
`GLINT_SUBGROUPS`). Every `#ifdef` must have a baseline `#else` path that needs
no optional feature. Storage limits (`maxStorageBufferBindingSize`,
`maxBufferSize`, `maxStorageBuffersPerShaderStage`) are raised to the adapter
maximum; scene buffers will be chunked to stay under them.

## Shader contract and tests

* Every WGSL file starts with a header stating inputs, outputs and invariants.
* Every kernel is preprocessed and validated with naga in all define variants
  (`glint-shaders` unit tests), so a broken shader fails `cargo test` before
  any GPU is involved.
* Every CPU/GPU shared struct has a layout test (`glint-shaders/tests/layout.rs`)
  that compares Rust `size_of`/`offset_of!` with naga's computed WGSL layout.
* GPU kernels are tested against CPU reference implementations
  (`glint-gpu/tests/gpu.rs`): bit-exact for integer work, toleranced for
  floating point.

## Error handling

| Failure | Handling |
|---|---|
| No WebGPU / no adapter | `GpuError::NoAdapter`, TS `WebGpuUnavailableError` with guidance. |
| Shader compile/validation | naga pre-validation (native, line-mapped) plus a WebGPU error scope → `GpuError::Shader`. No panics. |
| OOM / validation at runtime | Error scopes around creation; uncaptured errors are collected and surfaced by `take_errors()`. |
| Device lost | Lost callback sets a flag. Native returns `GpuError::DeviceLost`. The web wrapper frees and recreates the engine on the same canvas and resumes. |

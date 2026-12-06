# Glint

A browser-native, physically based, progressive **path tracer** built on
**WebGPU**. Rust core (compiled natively and to WASM), WGSL shaders and a thin
TypeScript API.

> Status: **M7 — Product polish** in progress: public TypeScript API, Three.js and Babylon.js
> adapters, a gallery demo and a docs site are done; see [`docs/reports/M7.md`](docs/reports/M7.md).
> Milestone reports: [`docs/reports/`](docs/reports/); history: [`docs/CHANGELOG.md`](docs/CHANGELOG.md).

**Integrating Glint into a page:** start with the [quickstart](docs/guide/quickstart.md), then the
[API reference](docs/guide/api.md), [adapters](docs/guide/adapters.md) and
[errors](docs/guide/errors.md). `npm run build` in `web/` also renders these as a docs site
(`dist/docs/`) next to the gallery (`dist/gallery.html`).

## Layout

```
crates/
  glint-core      scene, BVH, CPU intersection, metrics, GPU-shared structs, hashing
  glint-gpu       wgpu device, capabilities, device-loss, kernels, readback
  glint-shaders   WGSL sources + #include/#define/#ifdef preprocessor + naga validation
  glint-spectral  spectral rendering (M3)
  glint-denoise   denoisers (M5)
  glint-io        PNG output (glTF/HDRI/EXR from M2)
  glint-web       wasm-bindgen bindings
  glint-cli       `glint` native CLI
web/              TypeScript API (src/glint.ts) + demo + browser smoke test
docs/             BRIEF.md (standing brief), architecture, web, benchmarks, reports, research
scripts/          build-web.sh, third_party.py
```

## Quick start

Native (needs a Vulkan/Metal/DX12 GPU, or Mesa lavapipe):

```sh
cargo run -p glint-cli -- info        # adapter, features, limits
cargo run -p glint-cli -- selftest    # GPU vs CPU hash kernel, bit-exact
cargo run -p glint-cli -- hello --out hello.png --samples 64
cargo run --release -p glint-cli -- render --scene cornell --spp 256 --out cornell.png
cargo run --release -p glint-cli -- compare a.pfm b.pfm   # RMSE, relMSE, PSNR, SSIM
tests/scripts/fetch_assets.sh && cargo run --release -p glint-cli -- render --gltf tests/assets/DamagedHelmet.glb --light 4 --tonemap aces --out helmet.png
GLINT_REQUIRE_GPU=1 cargo test --workspace
```

Browser (Chrome/Edge 113+):

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130   # must match Cargo.lock
cd web && npm install
npm run wasm          # or wasm:release
npm run dev           # http://localhost:5173
```

## Using the API

```ts
import { Glint } from '@glint/web';          // or '/vendor/glint/glint.js' (see the quickstart)
const glint = await Glint.create(canvas);
await glint.loadScene('model.glb', { environment: 0.8 });
glint.camera.orbit({ yaw: 30, pitch: 15, distance: 4 });
glint.camera.controls(canvas);
await glint.render({ targetSamples: 512 });
const png = await glint.export('png');       // or 'png16', 'exr'
glint.dispose();
```

Full reference: [`docs/guide/api.md`](docs/guide/api.md). Browser tests: `npm run test:api`,
`test:examples`, `test:gallery`, `test:adapters` (after `npm run build` and `build:lib`).

## Licence

MIT OR Apache-2.0. Dependencies: [`THIRD_PARTY.md`](THIRD_PARTY.md).

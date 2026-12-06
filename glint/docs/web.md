# Web target notes

## Browser support

| Browser | Status |
|---|---|
| Chrome / Edge 113+ (desktop) | First-class target. |
| Chrome Android 121+ | Expected to work; not a design target in v1. |
| Safari 26+ | WebGPU shipped; tracked, not yet tested. |
| Firefox 141+ (Windows), Nightly elsewhere | Tracked, not yet tested. |

## Build

`scripts/build-web.sh [--release]` builds `glint-web` for
`wasm32-unknown-unknown` and runs `wasm-bindgen --target web` into
`web/src/pkg` (git-ignored). The `wasm-bindgen-cli` version must equal the
`wasm-bindgen` crate version in `Cargo.lock`. Release builds use the
`release-wasm` profile (`opt-level = "s"`, fat LTO, `panic = "abort"`) and
`wasm-opt -Os` when it is installed.

M0 sizes: debug 2.2 MB, release 492 KB (120 KB gzip, without wasm-opt).

## Concurrency rule

wasm-bindgen `async` methods keep the Rust object borrowed across `await`.
Any engine call made while another holds the borrow throws "recursive use of an
object detected". `web/src/glint.ts` therefore runs every async engine call
through `exclusive()`, which pauses the render loop, awaits, then resumes.
Every new async API method must go through it.

## Headless testing

`web/smoke-test.mjs` serves `web/dist`, launches headless Chromium with
`--enable-unsafe-webgpu --enable-unsafe-swiftshader` (SwiftShader WebGPU
adapter), and checks: the bit-exact self-test, accumulated pixel values (read
back from the accumulation buffer through `Glint.readPixel`), and automatic
recovery after `simulateDeviceLoss()`.

Known limitation: headless Chromium with SwiftShader does not composite WebGPU
canvases. Screenshots show a blank canvas, and `drawImage`/`getImageData`
return zeros even for a minimal clear-to-red page (verified 2026-12-01 with
Playwright 1.63). The smoke test therefore checks the accumulation buffer, not
canvas pixels. Visual checks on real GPUs are manual until we have a GPU CI
runner.

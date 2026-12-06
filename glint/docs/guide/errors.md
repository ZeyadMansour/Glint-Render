# Errors and troubleshooting

Every error Glint throws is a `GlintError` with a `code` you can branch on and a `message`
written to be shown or logged as is.

```js
try { await glint.loadScene(url); }
catch (e) {
  if (e instanceof GlintError && e.code === 'scene-load') showToast(e.message);
  else throw e;
}
```

| `code` | When | What to do |
|---|---|---|
| `webgpu-unavailable` | The browser has no WebGPU | Show a fallback; the message names supported browsers. Check `Glint.checkSupport()` first |
| `adapter-unavailable` | WebGPU exists but no GPU was given (hardware acceleration off, blocklisted GPU) | Ask the user to enable hardware acceleration or try another browser |
| `scene-load` | A file could not be fetched or parsed: HTTP error, CORS, a `.gltf` whose `.bin` or texture was not among dropped files | The message names the file; fix the path or include the file |
| `scene-unsupported` | The scene parsed but exceeds GPU limits, or an engine exporter (Three/Babylon) failed | Use a smaller canvas or scene |
| `invalid-argument` | A call got a value it cannot use (unknown built-in, NaN camera, bounces out of range) | The message says what is accepted |
| `not-enabled` | `denoised: true` without `denoise` at creation | Create with `{ denoise: 'fast' }` or call `reconfigure` |
| `device-lost` | The GPU device was lost and could not be rebuilt | Recreate Glint; Glint already retries once automatically |
| `disposed` | The instance was disposed | Create a new one |
| `internal` | Anything else | Please report it with the message |

## Common problems

**Black canvas, no error.** The scene has no light: glTF punctual lights are ignored. Pass
`environment: 1` or `light: 5` to `loadScene`, or give a material an emissive colour.

**`scene-load` for a `.gltf` that opens elsewhere.** Its `.bin` or textures are fetched relative
to the `.gltf` URL; a server must allow them (CORS for other origins). When dropping files,
select the `.gltf` together with its `.bin` and textures, or use a `.glb`.

**The wasm fails to load.** Serve `pkg/glint_web_bg.wasm` as `application/wasm`, keep `pkg/`
next to `glint.js`, and serve the page over https or localhost.

**Very slow or noisy.** Path tracing converges over time: noise falls as 1/√samples. Use
`quality: 'preview'` while the camera moves, a smaller canvas on phones, and
`render({ targetSamples })` with `export(..., { denoised: true })` for finals.

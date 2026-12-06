# API reference

Everything is exported from `glint.js` (`@glint/web`). Types ship as `.d.ts` next to the code.

## Creating

### `Glint.create(canvas, options?) → Promise<Glint>`

Binds a renderer to an `HTMLCanvasElement`. The canvas's `width` × `height` is the image size.
Starts rendering at once unless `autoStart: false`.

| Option | Default | Meaning |
|---|---|---|
| `quality` | `'full'` | `'full'` global illumination; `'preview'` 2 bounces; `'fast'` 1 bounce (direct light, reflections, shadows) |
| `caustics` | `'off'` | `'mnee'` manifold next-event estimation (much less noise in caustics through glass spheres), `'guiding'`, `'both'` |
| `denoise` | `'off'` | Denoiser for `readImage`/`export` with `{ denoised: true }`: `'fast'` (edge-aware à-trous) or `'neural'` |
| `exposure` | `0` | Display exposure in stops |
| `toneMap` | `'aces'` | `'aces'` filmic or `'clamp'` |
| `maxBounces` | per quality | Bounce limit, 1–64 |
| `builtin` | `'cornell'` | Starting scene: `'cornell'`, `'glass-water-caustic'`, `'glass-prism'`, `'glass-edge'`, `'furnace'`, `'soup'` |
| `frameBudgetMs` | `8` | CPU time per animation frame for submitting samples |
| `autoStart` | `true` | Render continuously right away |
| `seed` | fixed | RNG seed: same seed, scene and settings give the same image |
| `onProgress`, `onError`, `onRecovered` | — | Shorthands for `on('progress' | 'error' | 'recovered')` |

### `Glint.checkSupport() → Promise<{ ok: true, adapter } | { ok: false, code, reason }>`

Checks WebGPU without creating a renderer. `reason` can be shown to users as is.

### `glint.reconfigure({ quality?, caustics?, denoise? }) → Promise<void>`

Changes options that select the GPU program. Rebuilds the renderer (about a second); keeps the
scene, camera and settings; accumulation restarts.

### `glint.resize(width, height) → Promise<void>`

Sets the canvas size and rebuilds; camera and settings are kept. Call it from a
`ResizeObserver` if your canvas follows its CSS size (multiply by `devicePixelRatio` as you see
fit; path tracing cost grows with pixels).

### `glint.dispose()`

Frees GPU memory and listeners. Every later call throws `GlintError('disposed')`.

## Scenes

### `glint.loadScene(source, options?) → Promise<void>`

Loads glTF 2.0 and frames the camera on it. `source` is one of:

- a URL string or `URL` of a `.glb` or `.gltf` (external `.bin` and textures are fetched relative to it),
- a `File` (`.glb`), or `File[]` / `FileList` holding a `.gltf` with its `.bin` and textures (from `<input type=file multiple>` or a drop),
- `ArrayBuffer` / `Uint8Array` of a `.glb`.

| Option | Default | Meaning |
|---|---|---|
| `environment` | `0.5` | Constant environment radiance |
| `light` | `0` | Radiance of a square area light placed above the scene (0 = none) |
| `material` | — | `(material, index) => material | void`: edit glTF materials before the scene is built |

Supported: triangle meshes, node transforms, metallic-roughness PBR (base colour,
metallic, roughness, normal, emissive, with textures), emissive strength. Not supported:
punctual lights, skins, morph targets, animation, transmission/volume extensions.

```js
await glint.loadScene(url, {
  material: (m) => (m.name === 'Paint' ? { ...m, pbrMetallicRoughness: { ...m.pbrMetallicRoughness, roughnessFactor: 0.1 } } : m),
});
```

### `glint.loadBuiltin(name) → Promise<void>`

Switches to a built-in scene (see `BUILTIN_SCENES`).

## Camera: `glint.camera`

| Method | Meaning |
|---|---|
| `get() → { eye, target, up, fov }` | Current view; `fov` is vertical, degrees |
| `set(partial)` | Change any of `eye`, `target`, `up`, `fov` |
| `orbit({ target?, distance?, yaw?, pitch?, fov? })` | Place the camera on a sphere around `target`, y up; angles in degrees, unspecified values kept |
| `orbitState() → { target, distance, yaw, pitch }` | Current view in orbit terms |
| `controls(element, { rotateSpeed?, zoomSpeed? }) → detach()` | Pointer controls: drag to orbit, wheel or pinch to zoom, shift-drag, right-drag or two fingers to pan |

Every camera change restarts accumulation.

## Light and settings

| Method | Restarts accumulation | Meaning |
|---|---|---|
| `setEnvironment(value \| [r, g, b], { intensity? })` | yes | Constant environment light, linear |
| `setRenderSettings({ maxBounces })` | yes | Bounce limit |
| `setDisplay({ exposure?, toneMap? })` | no | Display only; `displaySettings` reads it back |

## Rendering

| Member | Meaning |
|---|---|
| `render({ targetSamples?, timeLimitMs?, onProgress? }) → Promise<RenderResult>` | Render until a condition holds, then stop. `RenderResult` = `{ samples, elapsedMs, reason: 'samples' \| 'time' \| 'stopped' }` |
| `start()` / `stop()` | Continuous rendering on and off; accumulation is kept |
| `reset()` | Restart accumulation |
| `samples`, `size`, `running`, `capabilities` | Read-only state |

The loop submits samples within `frameBudgetMs` per frame and keeps at most two frames queued
on the GPU, so the page and camera stay responsive on slow GPUs.

## Output

| Method | Meaning |
|---|---|
| `readImage({ denoised? }) → { width, height, data: Float32Array }` | Linear RGB, 3 floats per pixel, top row first |
| `export(format, { denoised? }) → Blob` | `'png'` 8-bit, `'png16'` 16-bit (both display-referred: exposure, tone map, sRGB) or `'exr'` (linear float RGB, scene-referred) |
| `download(filename, { denoised? })` | Export and save; the format follows the name (`.exr`, `…16.png`, else PNG) |

`denoised: true` needs `denoise` set at creation, otherwise `GlintError('not-enabled')`.

## Events: `glint.on(type, fn) → unsubscribe()`

| Type | Payload |
|---|---|
| `progress` | `{ samples, elapsedMs, samplesPerSecond }`, after each frame |
| `complete` | `RenderResult`, when `render()` finishes |
| `error` | `GlintError`, for errors during rendering |
| `lost` / `recovered` | GPU device lost / renderer rebuilt (camera and settings restored) |
| `sceneloaded` | `{ source }` |

## Errors

All errors are `GlintError` with a stable `code`; see [errors.md](errors.md).

# Quickstart: Glint in an existing page

Goal: a path-traced view of your glTF model in an existing web page. About 10 minutes, most of
it the one-time build.

## 1. Get the library

Glint is not on npm yet. Build it once from this repository (needs Rust and Node 20+):

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130   # must match Cargo.lock
cd glint/web
npm install
npm run wasm:release      # Rust -> web/src/pkg (the engine)
npm run build:lib         # -> web/dist-lib/
```

Copy the whole `web/dist-lib/` folder into your site, for example as `/vendor/glint/`. It holds
`glint.js` (26 kB), `pkg/glint_web_bg.wasm` (the engine, about 2.3 MB, served as
`application/wasm`), the adapters and the TypeScript declarations. Keep the folder layout:
`glint.js` loads `pkg/` relative to itself.

## 2. Add a canvas and five lines of script

```html
<canvas id="view" width="800" height="600"></canvas>
<script type="module">
  import { Glint } from '/vendor/glint/glint.js';

  const canvas = document.getElementById('view');
  const glint = await Glint.create(canvas);            // starts rendering progressively
  await glint.loadScene('/models/your-model.glb');     // .glb, or .gltf next to its .bin/textures
  glint.camera.controls(canvas);                       // drag to orbit, wheel/pinch to zoom
</script>
```

That is a working integration. The canvas's `width` and `height` attributes are the render
resolution; style its CSS size as you like.

With a bundler (Vite, webpack, esbuild), install the folder as a local package instead and
import `@glint/web`:

```sh
npm install ../path/to/glint/web          # package.json "exports" points at dist-lib
```

```ts
import { Glint } from '@glint/web';
```

## 3. Make it look right

```js
await glint.loadScene('/models/your-model.glb', {
  environment: 1.0,   // constant sky/studio light (default 0.5)
  light: 8,           // optional square area light above the model (0 = none)
});
glint.camera.orbit({ yaw: 30, pitch: 15, distance: 3 });   // degrees; distance in scene units
glint.setDisplay({ exposure: 0.5 });                        // stops; applies instantly
```

Glint lights a scene with emissive materials, the optional area light and the environment.
glTF punctual lights (`KHR_lights_punctual`) are not used.

## 4. Show progress, stop, export

```js
const status = document.querySelector('#status');
glint.on('progress', ({ samples }) => (status.textContent = `${samples} spp`));

const result = await glint.render({ targetSamples: 512 });   // resolves when done
const png = await glint.export('png');                       // Blob
await glint.download('render.png');                          // or 'render.exr' for linear HDR
```

## 5. Handle unsupported browsers

```js
import { Glint, GlintError } from '/vendor/glint/glint.js';

const support = await Glint.checkSupport();
if (!support.ok) showFallbackImage(support.reason);   // e.g. a pre-rendered PNG
else {
  try {
    const glint = await Glint.create(canvas);
    await glint.loadScene(url);
  } catch (e) {
    if (e instanceof GlintError) console.warn(e.code, e.message);   // see errors.md
    else throw e;
  }
}
```

WebGPU is needed: Chrome and Edge 113+, Safari 26+, Firefox 141+ (Windows; other platforms
behind a flag). Pages must be served over https or from localhost.

## 6. Clean up

```js
glint.dispose();   // frees GPU memory and event listeners
```

## Next

- [API reference](api.md): every method and option.
- [Three.js and Babylon.js](adapters.md): render an existing engine scene through Glint.
- [Errors and troubleshooting](errors.md).
- A complete page: `web/examples/quickstart.html` (served by `npm run test:examples`).

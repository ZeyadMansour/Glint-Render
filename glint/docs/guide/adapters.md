# Three.js and Babylon.js adapters

Already have a scene in Three.js or Babylon.js? The adapters render it through Glint: they export
the scene with the engine's own glTF exporter, load it, and copy the camera. Your engine keeps
owning the scene; Glint gives you a path-traced view of it (a second canvas, or a "render"
button that swaps canvases).

## Three.js

```js
import * as THREE from 'three';
import { Glint } from '@glint/web';
import { attachThree } from '@glint/web/adapters/three';

const glint = await Glint.create(document.getElementById('glint-canvas'));
const binding = await attachThree(glint, scene, camera, { environment: 0.8 });

// Keep the views in step: after OrbitControls (or anything) moves the Three camera
controls.addEventListener('change', () => binding.syncCamera());

// After adding, removing or changing meshes or materials
await binding.update();
```

Needs `three` r150 or newer installed (the adapter imports
`three/examples/jsm/exporters/GLTFExporter.js`), and a bundler or an import map that resolves
`three`. `camera` must be a `PerspectiveCamera`.

## Babylon.js

```js
import { GLTF2Export } from '@babylonjs/serializers/glTF/2.0';
import { Glint } from '@glint/web';
import { attachBabylon } from '@glint/web/adapters/babylon';

const glint = await Glint.create(document.getElementById('glint-canvas'));
const binding = await attachBabylon(glint, scene, scene.activeCamera, GLTF2Export, { environment: 0.8 });

scene.activeCamera.onViewMatrixChangedObservable.add(() => binding.syncCamera());
await binding.update(); // after the scene changes
```

You pass `GLTF2Export` in, so the adapter does not import Babylon itself. Babylon is
left-handed; the exporter converts to glTF's right-handed space and the adapter converts the
camera the same way.

## What carries over

| | Three.js | Babylon.js |
|---|---|---|
| Meshes, transforms | yes | yes |
| PBR colour, metalness, roughness, emissive, textures | `MeshStandardMaterial`, `MeshPhysicalMaterial` | `PBRMaterial`, `StandardMaterial` (converted by the exporter) |
| Camera position, direction, up, vertical FOV | yes | yes |
| Engine lights, shadows, fog, post-processing | no | no |
| Skinned or morphed meshes | no | no |

Light the path-traced view with `environment`, `light`, or emissive materials (see
[quickstart](quickstart.md#3-make-it-look-right)). Both adapters accept the `material` hook of
`loadScene` to tune materials for path tracing.

Colours can differ between the engine's rasterised view and Glint: Glint computes global
illumination from the lights it has, and Babylon's exporter converts `StandardMaterial` to PBR.

Tested: `npm run test:adapters` renders a Three scene and a Babylon scene in headless Chromium,
checks the camera conversion and that `update()` picks up a changed material.

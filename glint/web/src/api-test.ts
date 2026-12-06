// Browser test of the public API (run by web/api-test.mjs in headless Chromium). Each check is
// recorded as { name, ok, detail }; the page exposes the list as window.glintApiTest.
import { Glint, GlintError } from './glint';

type Check = { name: string; ok: boolean; detail: string };
declare global {
  interface Window { glintApiTest?: Promise<Check[]> }
}

async function run(): Promise<Check[]> {
  const out: Check[] = [];
  const check = (name: string, ok: boolean, detail = '') => out.push({ name, ok, detail });
  const code = async (fn: () => unknown) => {
    try { await fn(); return 'no error'; } catch (e) { return e instanceof GlintError ? e.code : `not a GlintError: ${e}`; }
  };
  const mean = (d: Float32Array) => { let s = 0; for (const v of d) s += v; return s / d.length; };
  const canvas = document.getElementById('view') as HTMLCanvasElement;

  const support = await Glint.checkSupport();
  check('checkSupport reports ok', support.ok, JSON.stringify(support));

  const glint = await Glint.create(canvas, { autoStart: false });
  let progress = 0;
  glint.on('progress', () => progress++);

  await glint.loadScene('/models/blocks.gltf', { environment: 0.8 });
  const r1 = await glint.render({ targetSamples: 8 });
  check('render stops at targetSamples', r1.reason === 'samples' && r1.samples === 8 && glint.samples === 8, JSON.stringify(r1));
  check('progress events fire', progress > 0, `${progress}`);
  const a = await glint.readImage();
  check('readImage size', a.width === 160 && a.height === 120 && a.data.length === 160 * 120 * 3);
  check('image is lit', mean(a.data) > 0.2, `mean ${mean(a.data).toFixed(3)}`);

  // Same scene as GLB: identical image at the same sample count (deterministic).
  const bytes = new Uint8Array(await (await fetch('/models/blocks.glb')).arrayBuffer());
  await glint.loadScene(bytes, { environment: 0.8 });
  await glint.render({ targetSamples: 8 });
  const b = await glint.readImage();
  check('.glb bytes give the same image as .gltf + .bin', a.data.every((v, i) => v === b.data[i]));

  // Material hook: make every material emissive-free black except the floor -> darker image.
  await glint.loadScene('/models/blocks.gltf', {
    environment: 0.8,
    material: (m) => (m.name === 'red' ? { ...m, pbrMetallicRoughness: { ...m.pbrMetallicRoughness, baseColorFactor: [0.1, 0.8, 0.1, 1] } } : m),
  });
  await glint.render({ targetSamples: 8 });
  const g = await glint.readImage();
  let dg = 0;
  for (let i = 0; i < g.data.length; i += 3) dg += (g.data[i + 1] - g.data[i]) - (a.data[i + 1] - a.data[i]);
  check('material hook changes the material (red box turns green)', dg > 1, `sum Δ(g−r) ${dg.toFixed(2)}`);

  // Camera
  const c0 = glint.camera.get();
  glint.camera.orbit({ yaw: 40, pitch: 25, distance: 5 });
  const o = glint.camera.orbitState();
  check('orbit round-trips', Math.abs(o.yaw - 40) < 1e-3 && Math.abs(o.pitch - 25) < 1e-3 && Math.abs(o.distance - 5) < 1e-4, JSON.stringify(o));
  check('camera change restarts accumulation', glint.samples === 0);
  glint.camera.set(c0);
  const c1 = glint.camera.get();
  check('camera.set round-trips', c1.eye.every((v, i) => Math.abs(v - c0.eye[i]) < 1e-5) && Math.abs(c1.fov - c0.fov) < 1e-5);

  // Lights and settings
  glint.setEnvironment(0);
  await glint.render({ targetSamples: 4 });
  const dark = await glint.readImage();
  check('environment 0 with no light gives a black image', mean(dark.data) === 0, `mean ${mean(dark.data)}`);
  glint.setEnvironment([0.8, 0.8, 0.8]);
  glint.setRenderSettings({ maxBounces: 2 });
  check('settings restart accumulation', glint.samples === 0);
  const t = await glint.render({ timeLimitMs: 150 });
  check('timeLimitMs stops rendering', t.reason === 'time' && t.elapsedMs >= 150 && !glint.running, JSON.stringify(t));
  glint.setDisplay({ exposure: 1, toneMap: 'clamp' });
  check('display change keeps accumulation', glint.samples === t.samples);

  // Export
  const png = new Uint8Array(await (await glint.export('png')).arrayBuffer());
  check('png export has a PNG signature', png[0] === 137 && png[1] === 80 && png[2] === 78 && png[3] === 71);
  const bmp = await createImageBitmap(new Blob([png], { type: 'image/png' }));
  check('png decodes at the image size', bmp.width === 160 && bmp.height === 120, `${bmp.width}x${bmp.height}`);
  const png16 = new Uint8Array(await (await glint.export('png16')).arrayBuffer());
  check('png16 export is 16-bit', png16[24] === 16 && png16.length > png.length);
  const bmp16 = await createImageBitmap(new Blob([png16], { type: 'image/png' }));
  check('png16 decodes', bmp16.width === 160);
  const exr = new DataView(await (await glint.export('exr')).arrayBuffer());
  check('exr export has the OpenEXR magic', exr.getUint32(0, true) === 20000630);

  // Errors
  check('missing file -> scene-load', (await code(() => glint.loadScene('/models/missing.glb'))) === 'scene-load');
  check('unknown builtin -> invalid-argument', (await code(() => glint.loadBuiltin('nope'))) === 'invalid-argument');
  check('denoised without denoiser -> not-enabled', (await code(() => glint.readImage({ denoised: true }))) === 'not-enabled');
  check('bad bounces -> invalid-argument', (await code(() => glint.setRenderSettings({ maxBounces: 0 }))) === 'invalid-argument');
  check('bad camera -> invalid-argument', (await code(() => glint.camera.set({ eye: [0, 0, NaN] }))) === 'invalid-argument');

  // Resize keeps the camera
  const before = glint.camera.get();
  await glint.resize(96, 64);
  const after = glint.camera.get();
  check('resize changes the size', glint.size.width === 96 && glint.size.height === 64);
  check('resize keeps the camera', after.eye.every((v, i) => Math.abs(v - before.eye[i]) < 1e-5));

  // HDR environment maps
  await glint.render({ targetSamples: 4 });
  const flat = await glint.readImage();
  const camBefore = glint.camera.get();
  await glint.setEnvironmentMap('/env/studio.hdr');
  const em = glint.environmentMap;
  check('setEnvironmentMap loads the .hdr', em !== null && em.width === 512 && em.height === 256 && em.label.endsWith('studio.hdr'), JSON.stringify(em));
  check('environment map keeps the camera', glint.camera.get().eye.every((v, i) => Math.abs(v - camBefore.eye[i]) < 1e-5));
  await glint.render({ targetSamples: 4 });
  const lit = await glint.readImage();
  check('environment map lights the scene', mean(lit.data) > 0.02 && lit.data.some((v, i) => Math.abs(v - flat.data[i]) > 1e-3), `mean ${mean(lit.data).toFixed(3)}`);
  await glint.updateEnvironmentMap({ rotation: 120 });
  await glint.render({ targetSamples: 4 });
  const rot = await glint.readImage();
  check('rotation changes the lighting', rot.data.some((v, i) => Math.abs(v - lit.data[i]) > 1e-3) && glint.environmentMap?.rotation === 120);
  await glint.setSky({ elevation: 30 });
  await glint.render({ targetSamples: 4 });
  const sky = await glint.readImage();
  check('procedural sky lights the scene', glint.environmentMap?.label === 'sky' && mean(sky.data) > 0.02, `mean ${mean(sky.data).toFixed(3)}`);
  check('bad .hdr bytes -> scene-load', (await code(() => glint.setEnvironmentMap(new Uint8Array([1, 2, 3])))) === 'scene-load');
  check('environment intensity 0 -> invalid-argument', (await code(() => glint.updateEnvironmentMap({ intensity: 0 }))) === 'invalid-argument');
  check('failed environment change keeps the previous map', glint.environmentMap?.label === 'sky');
  await glint.clearEnvironmentMap();
  check('clearEnvironmentMap removes the map', glint.environmentMap === null);

  // Noise-target stop condition
  const loose = await glint.render({ targetNoise: 50, timeLimitMs: 120000 });
  check('targetNoise stops when the estimate is reached', loose.reason === 'noise' && loose.noise !== undefined && loose.noise <= 50, JSON.stringify(loose));
  glint.reset();
  const strict = await glint.render({ targetNoise: 0.0001, targetSamples: 64 });
  check('unreachable targetNoise falls back to the other stop', strict.reason === 'samples' && strict.noise !== undefined && strict.noise > 0, JSON.stringify(strict));
  check('noise estimate is exposed', glint.noiseEstimate === strict.noise);

  // Spectral transport
  const sp = await Glint.create(document.createElement('canvas'), { builtin: 'glass-prism', spectral: true, autoStart: false });
  await sp.render({ targetSamples: 2 });
  const spi = await sp.readImage();
  check('spectral mode renders', mean(spi.data) > 0, `mean ${mean(spi.data).toFixed(4)}`);
  check('spectral + environment map -> scene-unsupported', (await code(() => sp.setSky())) === 'scene-unsupported');
  sp.dispose();

  // Built-in with MNEE and the denoiser
  const g2 = await Glint.create(document.createElement('canvas'), { builtin: 'glass-water-caustic', caustics: 'mnee', denoise: 'fast', autoStart: false });
  await g2.render({ targetSamples: 2 });
  const dn = await g2.readImage({ denoised: true });
  check('denoised readback works when enabled', dn.data.length === g2.size.width * g2.size.height * 3 && mean(dn.data) > 0);
  g2.dispose();

  glint.dispose();
  check('dispose -> disposed', (await code(() => glint.setEnvironment(1))) === 'disposed');
  return out;
}

window.glintApiTest = run().catch((e) => [{ name: 'test threw', ok: false, detail: String(e?.stack ?? e) }]);

// Browser test of the Three.js and Babylon.js adapters (run: node api-test.mjs adapters-test).
import * as THREE from 'three';
import { NullEngine, Scene as BScene, FreeCamera, Vector3, MeshBuilder, StandardMaterial, Color3 } from '@babylonjs/core';
import { GLTF2Export } from '@babylonjs/serializers/glTF/2.0';
import { Glint } from './glint';
import { attachThree } from './adapters/three';
import { attachBabylon } from './adapters/babylon';

type Check = { name: string; ok: boolean; detail: string };
declare global { interface Window { glintApiTest?: Promise<Check[]> } }

const mean = (d: Float32Array, c: number) => { let s = 0, n = 0; for (let i = c; i < d.length; i += 3, n++) s += d[i]; return s / n; };

async function run(): Promise<Check[]> {
  const out: Check[] = [];
  const check = (name: string, ok: boolean, detail = '') => { out.push({ name, ok, detail }); console.log(`check: ${name}`); };

  // ---- Three.js: a red box on a grey floor, camera looking at it.
  const scene = new THREE.Scene();
  const floor = new THREE.Mesh(new THREE.BoxGeometry(6, 0.1, 6), new THREE.MeshStandardMaterial({ color: 0xcccccc, roughness: 0.9 }));
  floor.position.y = -0.05;
  const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0xcc1a14, roughness: 0.8 }));
  box.position.y = 0.5;
  scene.add(floor, box);
  const cam = new THREE.PerspectiveCamera(40, 128 / 96, 0.1, 100);
  cam.position.set(2.5, 1.8, 3.2);
  cam.lookAt(0, 0.5, 0);

  const g1 = await Glint.create(document.getElementById('a') as HTMLCanvasElement, { autoStart: false });
  const t = await attachThree(g1, scene, cam, { environment: 0.8 });
  const c = g1.camera.get();
  check('three: camera position synced', Math.abs(c.eye[0] - 2.5) < 1e-4 && Math.abs(c.eye[1] - 1.8) < 1e-4 && Math.abs(c.eye[2] - 3.2) < 1e-4, JSON.stringify(c.eye));
  check('three: fov synced', Math.abs(c.fov - 40) < 1e-4, `${c.fov}`);
  await g1.render({ targetSamples: 8 });
  const i1 = await g1.readImage();
  check('three: scene is lit', mean(i1.data, 0) > 0.2, `r ${mean(i1.data, 0).toFixed(3)}`);
  // The red box is at the image centre: red channel must dominate there.
  const mid = await g1.readRegionMean(52, 36, 24, 24);
  check('three: red box in the middle of the image', mid[0] > 2 * mid[1], `centre rgb ${mid.map((v) => v.toFixed(3))}`);
  cam.position.set(-2.5, 1.8, 3.2); cam.lookAt(0, 0.5, 0);
  t.syncCamera();
  check('three: syncCamera follows the camera', Math.abs(g1.camera.get().eye[0] + 2.5) < 1e-4);
  box.material = new THREE.MeshStandardMaterial({ color: 0x14cc1a, roughness: 0.8 });
  await t.update();
  await g1.render({ targetSamples: 8 });
  const mid2 = await g1.readRegionMean(52, 36, 24, 24);
  check('three: update() picks up a changed material', mid2[1] > 2 * mid2[0], `centre rgb ${mid2.map((v) => v.toFixed(3))}`);
  g1.dispose();

  // ---- Babylon.js (left-handed): same scene.
  const engine = new NullEngine();
  const bs = new BScene(engine);
  const bfloor = MeshBuilder.CreateBox('floor', { width: 6, height: 0.1, depth: 6 }, bs);
  bfloor.position.y = -0.05;
  const fm = new StandardMaterial('f', bs); fm.diffuseColor = new Color3(0.8, 0.8, 0.8); bfloor.material = fm;
  const bbox = MeshBuilder.CreateBox('box', { size: 1 }, bs);
  bbox.position.y = 0.5;
  const rm = new StandardMaterial('r', bs); rm.diffuseColor = new Color3(0.8, 0.1, 0.08); bbox.material = rm;
  const bcam = new FreeCamera('c', new Vector3(2.5, 1.8, -3.2), bs); // left-handed: z flipped
  bcam.setTarget(new Vector3(0, 0.5, 0));
  bcam.fov = (40 * Math.PI) / 180;

  const g2 = await Glint.create(document.getElementById('b') as HTMLCanvasElement, { autoStart: false });
  await attachBabylon(g2, bs, bcam as never, GLTF2Export as never, { environment: 0.8 });
  const b = g2.camera.get();
  check('babylon: camera converted to right-handed (z negated)', Math.abs(b.eye[2] - 3.2) < 1e-3 && Math.abs(b.eye[0] - 2.5) < 1e-3, JSON.stringify(b.eye));
  check('babylon: fov in degrees', Math.abs(b.fov - 40) < 1e-3, `${b.fov}`);
  await g2.render({ targetSamples: 8 });
  const m = await g2.readRegionMean(52, 36, 24, 24);
  check('babylon: red box in the middle of the image', m[0] > 2 * m[1], `centre rgb ${m.map((v) => v.toFixed(3))}`);
  g2.dispose();
  return out;
}

window.glintApiTest = run().catch((e) => [{ name: 'test threw', ok: false, detail: String(e?.stack ?? e) }]);

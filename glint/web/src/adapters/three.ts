/* eslint-disable @typescript-eslint/no-explicit-any */
/**
 * Three.js adapter: render a Three.js scene through Glint.
 *
 * ```ts
 * import { Glint } from '@glint/web';
 * import { attachThree } from '@glint/web/adapters/three';
 * const glint = await Glint.create(canvas);
 * const binding = await attachThree(glint, scene, camera, { environment: 0.8 });
 * // in your render loop, after moving the camera:
 * binding.syncCamera();
 * ```
 *
 * The scene is exported to glTF with Three's own GLTFExporter (so Three is a peer dependency,
 * and `three/examples/jsm/exporters/GLTFExporter.js` must be resolvable) and loaded into Glint.
 * What carries over: meshes, node transforms, MeshStandardMaterial / MeshPhysicalMaterial base
 * colour, metalness, roughness, emissive and textures. What does not: Three lights (Glint lights
 * the scene with emissive geometry, an optional area light and a constant environment; pass
 * `light` and `environment`), shadows, fog, post-processing, skinned or morphed meshes.
 */
import { GlintError } from '../errors';
import type { Glint, LoadOptions } from '../glint';

/** Structural types, so this file needs no import from Three. */
interface PerspectiveCameraLike {
  updateMatrixWorld(force?: boolean): void;
  /** Column-major world matrix (THREE.Matrix4.elements). */
  matrixWorld: { elements: ArrayLike<number> };
  fov: number;
  isPerspectiveCamera?: boolean;
}

export interface ThreeAdapterOptions extends Omit<LoadOptions, 'material'> {
  /** Override materials in the exported glTF (see {@link LoadOptions.material}). */
  material?: LoadOptions['material'];
}

export interface ThreeBinding {
  /** Copy the Three camera (position, direction, up, field of view) into Glint. Cheap; call it every frame or after the camera moves. */
  syncCamera(): void;
  /** Re-export the scene and reload it (after adding, removing or changing meshes or materials). The camera is re-synced. */
  update(): Promise<void>;
  /** Detach. The Glint instance stays usable. */
  dispose(): void;
}

async function exportGlb(scene: unknown): Promise<ArrayBuffer> {
  let mod: { GLTFExporter: new () => { parseAsync(i: any, o: unknown): Promise<unknown> } };
  try {
    mod = await import('three/examples/jsm/exporters/GLTFExporter.js');
  } catch (e) {
    throw new GlintError('internal', 'The Three adapter needs three/examples/jsm/exporters/GLTFExporter.js. Install the "three" package (r150 or newer).', e);
  }
  try {
    const out = await new mod.GLTFExporter().parseAsync(scene, { binary: true, onlyVisible: true });
    if (!(out instanceof ArrayBuffer)) throw new Error('GLTFExporter did not return a binary glTF');
    return out;
  } catch (e) {
    throw new GlintError('scene-unsupported', `Three's GLTFExporter could not export this scene: ${e instanceof Error ? e.message : e}`, e);
  }
}

/** Render `scene` through `glint`, viewed from `camera`. */
export async function attachThree(glint: Glint, scene: unknown, camera: PerspectiveCameraLike, opts: ThreeAdapterOptions = {}): Promise<ThreeBinding> {
  if (!camera.isPerspectiveCamera && typeof camera.fov !== 'number') {
    throw new GlintError('invalid-argument', 'attachThree needs a THREE.PerspectiveCamera.');
  }
  const syncCamera = () => {
    camera.updateMatrixWorld(true);
    // World matrix columns: x = right, y = up, z = backward, w = position (Three cameras look down -z).
    const e = camera.matrixWorld.elements;
    const eye: [number, number, number] = [e[12], e[13], e[14]];
    glint.camera.set({
      eye,
      target: [eye[0] - e[8], eye[1] - e[9], eye[2] - e[10]],
      up: [e[4], e[5], e[6]],
      fov: camera.fov,
    });
  };
  const load = async () => {
    (scene as { updateMatrixWorld?: (f: boolean) => void }).updateMatrixWorld?.(true);
    await glint.loadScene(new Uint8Array(await exportGlb(scene)), opts);
    syncCamera();
  };
  await load();
  return { syncCamera, update: load, dispose() {} };
}

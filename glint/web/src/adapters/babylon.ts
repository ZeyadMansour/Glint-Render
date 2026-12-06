/**
 * Babylon.js adapter: render a Babylon scene through Glint.
 *
 * ```ts
 * import { Glint } from '@glint/web';
 * import { attachBabylon } from '@glint/web/adapters/babylon';
 * import { GLTF2Export } from '@babylonjs/serializers/glTF/2.0';
 * const glint = await Glint.create(canvas);
 * const binding = await attachBabylon(glint, scene, scene.activeCamera, GLTF2Export, { environment: 0.8 });
 * binding.syncCamera(); // after the camera moves
 * ```
 *
 * The scene is exported to glTF with Babylon's serializer (pass `GLTF2Export` from
 * `@babylonjs/serializers`; the adapter does not import Babylon itself). Babylon is left-handed
 * and the exporter converts to glTF's right-handed space, so the camera is converted the same way
 * (z is negated). Carries over: meshes, transforms, PBR and standard material colours, textures.
 * Not carried over: Babylon lights, shadows, post-processing, skeletons. Pass `light` and
 * `environment` (see {@link LoadOptions}).
 */
import { GlintError } from '../errors';
import type { Glint, LoadOptions } from '../glint';

interface Vec3Like { x: number; y: number; z: number }
interface BabylonCameraLike {
  globalPosition?: Vec3Like;
  position: Vec3Like;
  upVector: Vec3Like;
  fov: number;
  getTarget(): Vec3Like;
  getScene(): { getEngine(): { getRenderWidth(): number; getRenderHeight(): number } };
}
interface GltfExporter {
  GLBAsync(scene: unknown, fileName: string, options?: unknown): Promise<{ glTFFiles: Record<string, string | Blob> }>;
}

export type BabylonAdapterOptions = Omit<LoadOptions, 'material'> & { material?: LoadOptions['material'] };

export interface BabylonBinding {
  /** Copy the Babylon camera into Glint (position, target, up, vertical field of view). */
  syncCamera(): void;
  /** Re-export the scene and reload it after the scene changed. */
  update(): Promise<void>;
  dispose(): void;
}

const flip = (v: Vec3Like): [number, number, number] => [v.x, v.y, -v.z];

export async function attachBabylon(glint: Glint, scene: unknown, camera: BabylonCameraLike, GLTF2Export: GltfExporter, opts: BabylonAdapterOptions = {}): Promise<BabylonBinding> {
  if (!GLTF2Export || typeof GLTF2Export.GLBAsync !== 'function') {
    throw new GlintError('invalid-argument', "attachBabylon needs Babylon's GLTF2Export (import { GLTF2Export } from '@babylonjs/serializers/glTF/2.0').");
  }
  const syncCamera = () => {
    glint.camera.set({
      eye: flip(camera.globalPosition ?? camera.position),
      target: flip(camera.getTarget()),
      up: flip(camera.upVector),
      fov: (camera.fov * 180) / Math.PI,
    });
  };
  const load = async () => {
    let data;
    try {
      data = await GLTF2Export.GLBAsync(scene, 'scene');
    } catch (e) {
      throw new GlintError('scene-unsupported', `Babylon's glTF exporter could not export this scene: ${e instanceof Error ? e.message : e}`, e);
    }
    const blob = Object.values(data.glTFFiles).find((f): f is Blob => typeof f !== 'string');
    if (!blob) throw new GlintError('scene-unsupported', 'Babylon exported no binary glTF.');
    await glint.loadScene(new Uint8Array(await blob.arrayBuffer()), opts);
    syncCamera();
  };
  await load();
  return { syncCamera, update: load, dispose() {} };
}

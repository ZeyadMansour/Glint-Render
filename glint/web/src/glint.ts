/**
 * Glint public TypeScript API.
 *
 * ```ts
 * const glint = await Glint.create(canvas, { denoise: 'fast' });
 * await glint.loadScene('model.glb');
 * glint.setEnvironment(0.8);
 * glint.camera.orbit({ distance: 4, yaw: 30, pitch: 15 });
 * glint.camera.controls(canvas);
 * await glint.render({ targetSamples: 256 });
 * const png = await glint.export('png');
 * glint.dispose();
 * ```
 *
 * One instance draws into one canvas. Rendering is progressive: samples accumulate until a stop
 * condition is met, and any change to the camera, scene or render settings restarts
 * accumulation. Display settings (exposure, tone map) apply immediately without restarting.
 * Errors are {@link GlintError}s with a stable `code`.
 */
import { estimateNoise, snapshot, type NoiseSnapshot } from './noise';
import init, { GlintWeb, GlintScene, GlintEnvImage, builtinScene, decodeHdr, loadGltfLit, skyImage } from './pkg/glint_web.js';
import { GlintCamera, type CameraState, type Vec3 } from './camera';
import { softboxArray, type DepthOfField, type Softbox } from './lights';
import { GlintError, WebGpuUnavailableError, checkSupport, toGlintError } from './errors';
import { encodeExr, encodePng, type LinearImage } from './export';
import { loadGltfSource, type MaterialHook, type SceneSource } from './loader';

export { GlintError, WebGpuUnavailableError, checkSupport } from './errors';
export type { GlintErrorCode } from './errors';
export type { CameraState, OrbitParams, Vec3 } from './camera';
export type { GltfMaterial, MaterialHook, SceneSource } from './loader';
export type { LinearImage } from './export';
export type { DepthOfField, Softbox } from './lights';
export { kelvinToRgb } from './lights';
export { GlintCamera } from './camera';

/** Built-in scenes, for demos and tests. */
export const BUILTIN_SCENES = ['cornell', 'glass-water-caustic', 'glass-prism', 'glass-edge', 'furnace', 'soup'] as const;
export type BuiltinScene = (typeof BUILTIN_SCENES)[number];

/** Options for {@link Glint.create}. Everything is optional. */
export interface GlintOptions {
  /**
   * `'full'` (default): full global illumination. `'preview'`: two bounces, faster, darker
   * interiors. `'fast'`: one bounce (direct light, reflections, shadows), fastest.
   */
  quality?: 'full' | 'preview' | 'fast';
  /**
   * Caustic sampling for scenes with glass spheres: `'mnee'` (manifold next-event estimation,
   * much less noise in caustics seen through glass), `'guiding'`, `'both'`, or `'off'`
   * (default). See docs/research/manifold-nee.md.
   */
  caustics?: 'off' | 'mnee' | 'guiding' | 'both';
  /**
   * Denoiser used by `export(..., { denoised: true })` and `readImage({ denoised: true })`:
   * `'fast'` (edge-aware à-trous), `'neural'` (small CNN; best on PSNR, slower), or `'off'`
   * (default). The live canvas always shows the raw accumulation.
   */
  denoise?: 'off' | 'fast' | 'neural';
  /** Display exposure in stops (0 = unchanged). Default 0. */
  exposure?: number;
  /** Display tone map. Default `'aces'`. */
  toneMap?: 'aces' | 'clamp';
  /** Maximum bounces per path (restarts accumulation when changed). Default: per quality. */
  maxBounces?: number;
  /** Built-in scene to start with; default `'cornell'`. Use {@link Glint.loadScene} for glTF. */
  builtin?: BuiltinScene | string;
  /** Per-frame GPU budget in milliseconds; the page stays responsive. Default 8. */
  frameBudgetMs?: number;
  /** Start rendering continuously right after creation. Default true. */
  autoStart?: boolean;
  /** RNG seed for the default scene; same seed + scene + settings gives the same image. */
  seed?: number;
  /** Called after each presented frame (same as `on('progress', ...)`). */
  onProgress?: (p: Progress) => void;
  /** Called on errors during rendering (same as `on('error', ...)`). */
  onError?: (e: GlintError) => void;
  /** Called after the GPU device was lost and the engine rebuilt itself. */
  onRecovered?: () => void;
  /** Debug: two-bounce preview (same as `quality: 'preview'`). */
  preview?: boolean;
  /** Debug: intersect every triangle instead of traversing the BVH (default scene only). */
  bruteForce?: boolean;
  /**
   * Spectral transport: light is traced per wavelength, so glass disperses white light into
   * rainbows (see the `glass-prism` built-in). Slower. Needs grey emission and metals, no emissive
   * or metallic-roughness textures, and no environment map. Default false.
   */
  spectral?: boolean;
  /** Advanced: raw engine mode bits (overrides quality, caustics, denoise and spectral). */
  mode?: number;
}

/** Where an environment map comes from: a URL, a picked file, or the bytes of a `.hdr` file. */
export type EnvironmentSource = string | URL | Blob | ArrayBuffer | Uint8Array;

/** Options for {@link Glint.setEnvironmentMap} and {@link Glint.updateEnvironmentMap}. */
export interface EnvironmentMapOptions {
  /** Radiance multiplier. Default 1. */
  intensity?: number;
  /** Turn the map around the vertical axis, in degrees. Default 0. */
  rotation?: number;
  /** Largest map width kept on the GPU, in texels; bigger files are filtered down. Default 2048. */
  maxWidth?: number;
}

/** Options for {@link Glint.setSky}. */
export interface SkyOptions {
  /** Sun height above the horizon, degrees. Default 35. */
  elevation?: number;
  /** Sun direction around the vertical axis, degrees. Default 40. */
  azimuth?: number;
  /** Radiance of the sun disc (the sky is about 0.3). Default 10000. */
  sun?: number;
  /** Radiance multiplier for sky and sun. Default 1. */
  intensity?: number;
}

/** The environment map in use. */
interface EnvState {
  image: GlintEnvImage;
  intensity: number;
  rotation: number;
  label: string;
}

/** Options for {@link Glint.loadScene}. */
export interface LoadOptions {
  /** Radiance of a square area light added above the scene; 0 (default) for none. */
  light?: number;
  /** Constant environment radiance (sky / studio fill). Default 0.5. */
  environment?: number;
  /** Override materials before the scene is built. */
  material?: MaterialHook;
}

/** Stop conditions for {@link Glint.render}. With none, renders until `stop()`. */
export interface RenderOptions {
  /** Stop after this many samples per pixel. */
  targetSamples?: number;
  /** Stop after this many milliseconds. */
  timeLimitMs?: number;
  /**
   * Stop once the picture looks this clean: the estimated RMS noise of the displayed image, in
   * percent of the display range (about 1 looks clean, 3–5 is visibly grainy). Checked each time
   * the sample count doubles, from 8 samples on. Combine with `timeLimitMs` as a safety net.
   */
  targetNoise?: number;
  /** Called after each frame. */
  onProgress?: (p: Progress) => void;
}

export interface Progress {
  /** Samples per pixel accumulated. */
  samples: number;
  /** Milliseconds since accumulation (re)started. */
  elapsedMs: number;
  /** Recent throughput, samples per pixel per second. */
  samplesPerSecond: number;
  /** Latest noise estimate in percent (see `RenderOptions.targetNoise`), once one exists. */
  noise?: number;
}

export interface RenderResult {
  samples: number;
  elapsedMs: number;
  /** Why rendering stopped. */
  reason: 'samples' | 'time' | 'noise' | 'stopped';
  /** Latest noise estimate in percent, when one was made. */
  noise?: number;
}

/** Render settings that restart accumulation. */
export interface RenderSettings {
  maxBounces?: number;
}

/** Display settings: applied at once, accumulation is kept. */
export interface DisplaySettings {
  exposure?: number;
  toneMap?: 'aces' | 'clamp';
}

export type ExportFormat = 'png' | 'png16' | 'exr';

type Events = {
  progress: Progress;
  complete: RenderResult;
  error: GlintError;
  lost: void;
  recovered: void;
  sceneloaded: { source: string };
};

/** Result of {@link Glint.selfTest}. */
export interface SelfTestResult {
  count: number;
  dispatches: number;
  mismatches: number;
  passed: boolean;
  ms: number;
}

const DEFAULT_SEED = 0x6c696e74;
const DEFAULT_FRAME_BUDGET_MS = 8;
const MAX_SAMPLES_PER_FRAME = 16;
/**
 * Frames the GPU may still be working on before the loop submits another. WebGPU submissions
 * return at once, so without this bound a slow GPU accumulates an unbounded backlog: readbacks
 * (export) and camera moves would then wait behind every queued sample.
 */
const MAX_FRAMES_IN_FLIGHT = 2;
/**
 * If the in-flight count has not moved for this long, submit anyway. Guards against a browser
 * whose onSubmittedWorkDone never resolves, which would otherwise stall rendering for good.
 */
const PACING_STALL_MS = 2000;

/** Samples per pixel before the first noise snapshot (fewer give unstable estimates). */
const NOISE_MIN_SAMPLES = 8;

/** How long device-loss recovery waits for a new GPU device before reporting an error. */
const RECOVER_TIMEOUT_MS = 300000; // generous: a software GPU can take minutes to build the pipelines
const MODE_BITS = { quality: { full: 0, preview: 1, fast: 2 }, caustics: { off: 0, mnee: 32, guiding: 64, both: 96 }, denoise: { off: 0, fast: 128, neural: 256 }, spectral: 512 };

let wasmReady: Promise<unknown> | null = null;

type Source = { kind: 'default' } | { kind: 'scene'; handle: GlintScene; label: string };

export class Glint {
  /** The camera: get/set the view, orbit, attach pointer controls. */
  readonly camera: GlintCamera;

  private engine: GlintWeb;
  private source: Source;
  private raf = 0;
  private samplesPerFrame = 1;
  private disposed = false;
  private busy = 0;
  private recovering = false;
  private display: Required<DisplaySettings>;
  private maxBounces?: number;
  private environment?: [number, number, number];
  private listeners: Partial<Record<keyof Events, Set<(e: never) => void>>> = {};
  private startedAt = performance.now();
  private rate = { t: performance.now(), n: 0, sps: 0 };
  private pacing = { inFlight: 0, since: performance.now() };
  private envMap: EnvState | null = null;
  /** Softboxes in the engine's flat layout (11 floats each), or null for none. */
  private softboxes: Float32Array | null = null;
  private lens: { radius: number; focus: number } = { radius: 0, focus: 0 };
  /** A cached handle to the scene for picking (see {@link raycast}). */
  private pick: GlintScene | null = null;
  private moveChain: Promise<void> = Promise.resolve();
  private job: { opts: RenderOptions; resolve: (r: RenderResult) => void; t0: number } | null = null;
  /** Noise tracking: last snapshot, latest estimate, and whether a check is running. */
  private noise: { snap: NoiseSnapshot | null; value: number | undefined; busy: boolean; gen: number } = { snap: null, value: undefined, busy: false, gen: 0 };

  private constructor(
    private readonly canvas: HTMLCanvasElement,
    engine: GlintWeb,
    source: Source,
    private opts: GlintOptions,
  ) {
    this.engine = engine;
    this.source = source;
    this.display = { exposure: opts.exposure ?? 0, toneMap: opts.toneMap ?? 'aces' };
    this.maxBounces = opts.maxBounces;
    this.camera = new GlintCamera({
      getCamera: () => this.getCamera(),
      setCamera: (c) => this.setCamera(c),
    });
    if (opts.onProgress) this.on('progress', opts.onProgress);
    if (opts.onError) this.on('error', opts.onError);
    if (opts.onRecovered) this.on('recovered', opts.onRecovered);
  }

  /** Whether this browser can run Glint (no engine is created). */
  static checkSupport = checkSupport;

  /** Create an engine bound to `canvas` (its current width × height is the image size). */
  static async create(canvas: HTMLCanvasElement, opts: GlintOptions = {}): Promise<Glint> {
    if (!(canvas instanceof HTMLCanvasElement)) {
      throw new GlintError('invalid-argument', 'Glint.create needs an HTMLCanvasElement as its first argument.');
    }
    if (typeof navigator === 'undefined' || !(navigator as Navigator & { gpu?: unknown }).gpu) throw new WebGpuUnavailableError();
    wasmReady ??= init();
    await wasmReady;
    let source: Source = { kind: 'default' };
    if (opts.builtin !== undefined && opts.builtin !== 'cornell') {
      source = { kind: 'scene', handle: Glint.builtinHandle(opts.builtin), label: opts.builtin };
    }
    const engine = await Glint.makeEngine(canvas, source, opts);
    const g = new Glint(canvas, engine, source, opts);
    g.applyState(false);
    if (opts.autoStart ?? true) g.start();
    return g;
  }

  private static builtinHandle(name: string): GlintScene {
    try {
      return builtinScene(name);
    } catch (e) {
      throw new GlintError('invalid-argument', `Unknown built-in scene "${name}". Available: ${BUILTIN_SCENES.join(', ')}.`, e);
    }
  }

  private static modeBits(opts: GlintOptions): number {
    if (opts.mode !== undefined) return opts.mode;
    const q = opts.preview ? 'preview' : opts.quality ?? 'full';
    return (
      MODE_BITS.quality[q] |
      MODE_BITS.caustics[opts.caustics ?? 'off'] |
      MODE_BITS.denoise[opts.denoise ?? 'off'] |
      (opts.spectral ? MODE_BITS.spectral : 0)
    );
  }

  private static async makeEngine(
    canvas: HTMLCanvasElement,
    source: Source,
    opts: GlintOptions,
    env: EnvState | null = null,
    softboxes: Float32Array | null = null,
  ): Promise<GlintWeb> {
    const mode = Glint.modeBits(opts);
    try {
      if (env || softboxes) {
        // Each step returns a new handle; the source's own handle is left alone.
        const owned = source.kind === 'scene' ? null : Glint.builtinHandle('cornell');
        let scene = (owned ?? (source as { handle: GlintScene }).handle).cloneHandle();
        owned?.free();
        try {
          if (env) {
            const next = scene.withEnvironmentMap(env.image, env.intensity, env.rotation);
            scene.free();
            scene = next;
          }
          if (softboxes) {
            const next = scene.withSoftboxes(softboxes);
            scene.free();
            scene = next;
          }
        } catch (e) {
          scene.free();
          throw e;
        }
        return await GlintWeb.createScene(canvas, mode, 0, scene);
      }
      if (source.kind === 'scene') return await GlintWeb.createScene(canvas, mode, 0, source.handle.cloneHandle());
      if (mode === 0 || mode === 1 || opts.bruteForce) {
        return await GlintWeb.create(canvas, opts.seed ?? DEFAULT_SEED, opts.bruteForce ?? false, mode === 1);
      }
      return await GlintWeb.createScene(canvas, mode, 0, Glint.builtinHandle('cornell'));
    } catch (e) {
      throw toGlintError(e, 'internal', 'Could not create the renderer');
    }
  }

  // ---- events ------------------------------------------------------------------------------

  /** Subscribe to an event; returns an unsubscribe function. */
  on<K extends keyof Events>(type: K, fn: (e: Events[K]) => void): () => void {
    const set = (this.listeners[type] ??= new Set()) as unknown as Set<(e: Events[K]) => void>;
    set.add(fn);
    return () => set.delete(fn);
  }

  private emit<K extends keyof Events>(type: K, e: Events[K]): void {
    for (const fn of (this.listeners[type] ?? []) as unknown as Set<(e: Events[K]) => void>) {
      try {
        fn(e);
      } catch (err) {
        console.error(`Glint: a "${type}" listener threw`, err);
      }
    }
  }

  // ---- scene -------------------------------------------------------------------------------

  /**
   * Load a glTF 2.0 scene (URL of a .gltf/.glb, a dropped File or files, or .glb bytes) and frame
   * the camera on it. Rendering continues on the new scene.
   */
  async loadScene(src: SceneSource, opts: LoadOptions = {}): Promise<void> {
    this.assertLive();
    const packed = await loadGltfSource(src, opts.material);
    let handle: GlintScene;
    try {
      handle = loadGltfLit(packed.json, packed.names, packed.lengths, packed.data, opts.light ?? 0, opts.environment ?? 0.5);
    } catch (e) {
      throw toGlintError(e, 'scene-unsupported', 'The scene could not be built');
    }
    const label = typeof src === 'string' ? src : src instanceof URL ? src.href : 'scene';
    await this.replaceSource({ kind: 'scene', handle, label }, false);
    this.environment = undefined;
    this.emit('sceneloaded', { source: label });
  }

  // ---- environment maps --------------------------------------------------------------------

  /**
   * Light the scene with an HDR environment map (an equirectangular Radiance `.hdr`: a URL, a
   * picked file, or its bytes). The map is importance sampled, so a small bright sun lights the
   * scene cleanly, and it replaces the constant environment until {@link clearEnvironmentMap}.
   * Rebuilds the renderer (camera and settings are kept); accumulation restarts.
   */
  async setEnvironmentMap(src: EnvironmentSource, opts: EnvironmentMapOptions = {}): Promise<void> {
    this.assertLive();
    const bytes = await readEnvironmentBytes(src);
    let image: GlintEnvImage;
    try {
      image = decodeHdr(bytes, opts.maxWidth ?? 0);
    } catch (e) {
      throw toGlintError(e, 'scene-load', 'The environment map could not be read (it must be a Radiance .hdr file)');
    }
    const label = typeof src === 'string' ? src : src instanceof URL ? src.href : src instanceof File ? src.name : 'environment.hdr';
    await this.applyEnvironment({ image, intensity: opts.intensity ?? 1, rotation: opts.rotation ?? 0, label });
  }

  /**
   * Light the scene with a procedural clear sky and sun (no file needed). Rebuilds the renderer;
   * accumulation restarts.
   */
  async setSky(opts: SkyOptions = {}): Promise<void> {
    this.assertLive();
    const image = skyImage(opts.elevation ?? 35, opts.azimuth ?? 40, opts.sun ?? 10000);
    await this.applyEnvironment({ image, intensity: opts.intensity ?? 1, rotation: 0, label: 'sky' });
  }

  /** Change the intensity or rotation of the environment map in use (no file is read again). */
  async updateEnvironmentMap(opts: Pick<EnvironmentMapOptions, 'intensity' | 'rotation'>): Promise<void> {
    this.assertLive();
    const cur = this.envMap;
    if (!cur) throw new GlintError('invalid-argument', 'No environment map is set; call setEnvironmentMap() or setSky() first.');
    const next = { ...cur, intensity: opts.intensity ?? cur.intensity, rotation: opts.rotation ?? cur.rotation };
    if (!(next.intensity > 0) || !Number.isFinite(next.rotation)) {
      throw new GlintError('invalid-argument', 'Environment intensity must be greater than 0 and rotation a finite number of degrees.');
    }
    this.envMap = next;
    try {
      await this.replaceSource(this.source, true);
    } catch (e) {
      this.envMap = cur;
      throw e;
    }
  }

  /** Remove the environment map; the constant environment lights the scene again. */
  async clearEnvironmentMap(): Promise<void> {
    this.assertLive();
    const cur = this.envMap;
    if (!cur) return;
    this.envMap = null;
    await this.replaceSource(this.source, true);
    cur.image.free();
  }

  /** The environment map in use, if any. */
  get environmentMap(): { label: string; intensity: number; rotation: number; width: number; height: number } | null {
    const e = this.envMap;
    return e ? { label: e.label, intensity: e.intensity, rotation: e.rotation, width: e.image.width, height: e.image.height } : null;
  }

  private async applyEnvironment(next: EnvState): Promise<void> {
    if (!(next.intensity > 0) || !Number.isFinite(next.rotation)) {
      next.image.free();
      throw new GlintError('invalid-argument', 'Environment intensity must be greater than 0 and rotation a finite number of degrees.');
    }
    const prev = this.envMap;
    this.envMap = next;
    try {
      await this.replaceSource(this.source, true);
    } catch (e) {
      this.envMap = prev;
      next.image.free();
      throw e;
    }
    prev?.image.free();
  }

  /** Switch to a built-in scene (see {@link BUILTIN_SCENES}). */
  async loadBuiltin(name: BuiltinScene | string): Promise<void> {
    this.assertLive();
    await this.replaceSource({ kind: 'scene', handle: Glint.builtinHandle(name), label: name }, false);
    this.environment = undefined;
    this.emit('sceneloaded', { source: name });
  }

  private async replaceSource(source: Source, keepCamera: boolean): Promise<void> {
    const cam = keepCamera ? this.getCamera() : null;
    const wasRunning = this.raf !== 0;
    this.stop();
    const engine = await Glint.makeEngine(this.canvas, source, this.opts, this.envMap, this.softboxes);
    this.pick?.free();
    this.pick = null;
    if (this.source.kind === 'scene' && this.source.handle !== (source as { handle?: GlintScene }).handle) this.source.handle.free();
    this.engine.free();
    this.engine = engine;
    this.source = source;
    this.applyState(keepCamera);
    if (cam) this.setCamera(cam);
    if (wasRunning) this.start();
  }

  /** Re-apply settings to a fresh engine. */
  private applyState(_keepCamera: boolean): void {
    this.engine.setDisplay(2 ** this.display.exposure, this.display.toneMap === 'aces');
    if (this.maxBounces !== undefined) this.engine.setMaxBounces(this.maxBounces);
    if (this.environment) this.engine.setEnvironment(...this.environment);
    this.engine.setLens(this.lens.radius, this.lens.focus);
    this.restarted();
  }

  /**
   * Change quality, caustics, denoise or spectral transport after creation. These choose which GPU program runs, so
   * the renderer is rebuilt (about a second); scene, camera and settings are kept and accumulation
   * restarts.
   */
  async reconfigure(patch: Pick<GlintOptions, 'quality' | 'caustics' | 'denoise' | 'spectral'>): Promise<void> {
    this.assertLive();
    this.opts = { ...this.opts, ...patch, mode: undefined, preview: undefined };
    await this.replaceSource(this.source, true);
  }

  /** Change the image size (e.g. after the canvas was resized by CSS). Keeps camera and settings. */
  async resize(width: number, height: number): Promise<void> {
    this.assertLive();
    if (!(width >= 1 && height >= 1)) throw new GlintError('invalid-argument', 'resize needs a width and height of at least 1 pixel.');
    this.canvas.width = Math.round(width);
    this.canvas.height = Math.round(height);
    await this.replaceSource(this.source, true);
  }

  // ---- lights and lens ---------------------------------------------------------------------

  /**
   * Replace the softboxes: one-sided rectangular lights added to the scene (an empty array removes
   * them). They are added on top of the scene's own lights and environment. Rebuilds the renderer
   * (about a second), keeping the camera; accumulation restarts. Call it on pointer-up when
   * dragging, not on every move.
   */
  async setSoftboxes(boxes: readonly Softbox[]): Promise<void> {
    this.assertLive();
    const flat = softboxArray(boxes);
    this.softboxes = flat.length ? flat : null;
    await this.replaceSource(this.source, true);
  }

  /**
   * Depth of field from a thin lens. `radius` is the aperture radius in scene units (0 is a pinhole
   * with everything in focus); `focus` is the focal distance from the eye (0 or omitted focuses on
   * the camera target). Restarts accumulation.
   */
  setDepthOfField(dof: DepthOfField): void {
    this.assertLive();
    const radius = dof.radius;
    const focus = dof.focus ?? 0;
    if (!(Number.isFinite(radius) && radius >= 0 && Number.isFinite(focus) && focus >= 0)) {
      throw new GlintError('invalid-argument', 'setDepthOfField needs a radius and focus that are finite and not negative.');
    }
    this.lens = { radius, focus };
    this.engine.setLens(radius, focus);
    this.restarted();
  }

  /**
   * The nearest surface along a ray from `origin` in direction `dir` (scene units), for picking:
   * tap-to-focus, or placing a light on a surface. Returns the hit distance `t`, the world point,
   * the unit normal (facing the ray) and the material index, or null on a miss. It tests the
   * scene's static geometry (not softboxes), brute force, so the cost grows with the triangle count.
   */
  raycast(origin: Vec3, dir: Vec3): { t: number; point: Vec3; normal: Vec3; material: number; object: number } | null {
    this.assertLive();
    this.pick ??= this.source.kind === 'scene' ? this.source.handle.cloneHandle() : Glint.builtinHandle('cornell');
    const h = this.pick.raycast(new Float32Array([...origin, ...dir]));
    if (h.length === 0) return null;
    // `object` is the index into objects(), or -1 when the hit is not an editable object.
    return { t: h[0], point: [h[1], h[2], h[3]], normal: [h[4], h[5], h[6]], material: h[7], object: h[8] };
  }

  /** The editable objects of a loaded scene (glTF mesh nodes), in index order. Empty for built-in scenes. */
  objects(): { name: string; index: number }[] {
    this.assertLive();
    if (this.source.kind !== 'scene') return [];
    return this.source.handle.objectNames().map((name, index) => ({ name, index }));
  }

  /** The transform of object `index`: 16 column-major numbers. */
  objectTransform(index: number): number[] {
    this.assertLive();
    if (this.source.kind !== 'scene') throw new GlintError('invalid-argument', 'Only objects in a loaded scene have transforms.');
    try {
      return Array.from(this.source.handle.objectTransform(index));
    } catch (e) {
      throw new GlintError('invalid-argument', `No object ${index} in this scene.`, e);
    }
  }

  /**
   * Moves object `index` to a transform of 16 column-major numbers. Moves run one at a time, in
   * order, and each restarts accumulation. Other objects and the lights are unchanged.
   */
  moveObject(index: number, transform: readonly number[]): Promise<void> {
    this.assertLive();
    if (transform.length !== 16 || transform.some((v) => !Number.isFinite(v))) {
      throw new GlintError('invalid-argument', 'moveObject needs 16 finite numbers.');
    }
    const next = this.moveChain.then(async () => {
      this.assertLive();
      if (this.source.kind !== 'scene') throw new GlintError('invalid-argument', 'Only objects in a loaded scene can move.');
      const current = this.source;
      let handle: GlintScene;
      try {
        handle = current.handle.withObjectTransform(index, new Float32Array(transform));
      } catch (e) {
        throw new GlintError('invalid-argument', `Could not move object ${index}.`, e);
      }
      await this.replaceSource({ kind: 'scene', handle, label: current.label }, true);
    });
    this.moveChain = next.catch(() => undefined);
    return next;
  }

  // ---- lights and settings -----------------------------------------------------------------

  /** Constant environment light: a grey intensity or a linear RGB colour. Restarts accumulation. */
  setEnvironment(rgb: number | [number, number, number], opts: { intensity?: number } = {}): void {
    this.assertLive();
    const c = typeof rgb === 'number' ? [rgb, rgb, rgb] : rgb;
    const k = opts.intensity ?? 1;
    if (c.length !== 3 || c.some((v) => !(v >= 0)) || !(k >= 0)) {
      throw new GlintError('invalid-argument', 'setEnvironment needs a non-negative number or [r, g, b].');
    }
    this.environment = [c[0] * k, c[1] * k, c[2] * k];
    this.engine.setEnvironment(...this.environment);
    this.restarted();
  }

  /** Change render settings (restarts accumulation). */
  setRenderSettings(s: RenderSettings): void {
    this.assertLive();
    if (s.maxBounces !== undefined) {
      if (!(Number.isInteger(s.maxBounces) && s.maxBounces >= 1 && s.maxBounces <= 64)) {
        throw new GlintError('invalid-argument', 'maxBounces must be an integer from 1 to 64.');
      }
      this.maxBounces = s.maxBounces;
      this.engine.setMaxBounces(s.maxBounces);
      this.restarted();
    }
  }

  /** Change display settings (immediate; accumulation is kept). */
  setDisplay(s: DisplaySettings): void {
    this.assertLive();
    if (s.exposure !== undefined && !Number.isFinite(s.exposure)) throw new GlintError('invalid-argument', 'exposure must be a finite number of stops.');
    this.display = { ...this.display, ...s };
    this.engine.setDisplay(2 ** this.display.exposure, this.display.toneMap === 'aces');
  }

  /** Current display settings. */
  get displaySettings(): Readonly<Required<DisplaySettings>> {
    return { ...this.display };
  }

  // ---- camera backend ----------------------------------------------------------------------

  private getCamera(): CameraState {
    const v = this.engine.camera();
    return { eye: [v[0], v[1], v[2]], target: [v[3], v[4], v[5]], up: [v[6], v[7], v[8]], fov: v[9] };
  }

  private setCamera(c: CameraState): void {
    this.assertLive();
    try {
      this.engine.setCamera(new Float32Array([...c.eye, ...c.target, ...c.up, c.fov]));
    } catch (e) {
      throw toGlintError(e, 'invalid-argument');
    }
    this.restarted();
  }

  // ---- rendering ---------------------------------------------------------------------------

  /** Samples accumulated so far. */
  get samples(): number {
    return this.engine.samples;
  }

  /** Image size in pixels. */
  get size(): { width: number; height: number } {
    return { width: this.engine.width, height: this.engine.height };
  }

  /** Adapter / feature / limit summary. */
  get capabilities(): string {
    return this.engine.capabilities();
  }

  /** Whether the render loop is running. */
  get running(): boolean {
    return this.raf !== 0;
  }

  /**
   * Render until a stop condition is met, then stop and resolve. With no condition, renders until
   * {@link stop}. `targetSamples` counts accumulated samples (a camera or settings change during
   * the render restarts the count); `timeLimitMs` counts from this call.
   */
  render(opts: RenderOptions = {}): Promise<RenderResult> {
    this.assertLive();
    this.finishJob('stopped');
    return new Promise((resolve) => {
      this.job = { opts, resolve, t0: performance.now() };
      this.start();
      this.checkStop();
    });
  }

  /** Start continuous progressive rendering. */
  start(): void {
    if (this.raf || this.disposed) return;
    const budget = this.opts.frameBudgetMs ?? DEFAULT_FRAME_BUDGET_MS;
    const tick = () => {
      this.raf = requestAnimationFrame(tick);
      if (this.engine.isLost()) return void this.recover();
      // Pace on GPU completion: skip this tick while the GPU is behind, and send less per frame.
      const inFlight = this.engine.framesInFlight;
      const nowTick = performance.now();
      if (inFlight !== this.pacing.inFlight) this.pacing = { inFlight, since: nowTick };
      if (inFlight >= MAX_FRAMES_IN_FLIGHT && nowTick - this.pacing.since < PACING_STALL_MS) {
        this.samplesPerFrame = Math.max(1, this.samplesPerFrame >> 1);
        return;
      }
      const t0 = performance.now();
      let samples: number;
      try {
        const target = this.job?.opts.targetSamples;
        const n = target !== undefined ? Math.max(1, Math.min(this.samplesPerFrame, target - this.engine.samples)) : this.samplesPerFrame;
        samples = this.engine.frame(n);
      } catch (e) {
        if (this.engine.isLost()) return void this.recover();
        this.stop();
        this.emit('error', toGlintError(e));
        return;
      }
      const now = performance.now();
      const dt = now - t0;
      // Grow only while the GPU was idle (it finished everything before this frame) and the CPU
      // side stays within budget; shrink when submission alone takes longer than the budget.
      if (inFlight === 0 && dt < budget * 0.5) this.samplesPerFrame = Math.min(this.samplesPerFrame * 2, MAX_SAMPLES_PER_FRAME);
      else if (dt > budget) this.samplesPerFrame = Math.max(1, this.samplesPerFrame >> 1);
      if (now - this.rate.t > 500) {
        this.rate.sps = ((samples - this.rate.n) * 1000) / (now - this.rate.t);
        this.rate = { t: now, n: samples, sps: Math.max(0, this.rate.sps) };
      }
      const p: Progress = { samples, elapsedMs: now - this.startedAt, samplesPerSecond: this.rate.sps, noise: this.noise.value };
      this.emit('progress', p);
      this.job?.opts.onProgress?.(p);
      this.checkStop();
    };
    this.raf = requestAnimationFrame(tick);
  }

  private checkStop(): void {
    const j = this.job;
    if (!j) return;
    if (j.opts.targetSamples !== undefined && this.engine.samples >= j.opts.targetSamples) this.finishJob('samples');
    else if (j.opts.timeLimitMs !== undefined && performance.now() - j.t0 >= j.opts.timeLimitMs) this.finishJob('time');
    else if (j.opts.targetNoise !== undefined) this.checkNoise(j.opts.targetNoise);
  }

  /**
   * Snapshot the image each time the sample count doubles (from {@link NOISE_MIN_SAMPLES}), compare
   * with the previous snapshot, and finish the job once the estimate reaches `target`.
   */
  private checkNoise(target: number): void {
    const n = this.engine.samples;
    const prev = this.noise.snap;
    if (this.noise.busy || n < NOISE_MIN_SAMPLES || (prev && n < prev.samples * 2)) return;
    this.noise.busy = true;
    const gen = this.noise.gen;
    const { width, height } = this.size;
    this.exclusive(async (e) => ({ data: await e.readImage(), samples: e.samples }))
      .then(({ data, samples }) => {
        if (gen !== this.noise.gen) return; // accumulation restarted during the readback
        const snap = snapshot({ width, height, data }, samples);
        const t = { exposure: 2 ** this.display.exposure, toneMap: this.display.toneMap };
        const v = prev ? estimateNoise(prev, snap, t) : null;
        this.noise.snap = snap;
        if (v !== null) {
          this.noise.value = v;
          // Report the new estimate now: the render may finish on this very tick, and no later
          // frame would otherwise carry it to listeners.
          const p: Progress = { samples, elapsedMs: performance.now() - this.startedAt, samplesPerSecond: this.rate.sps, noise: v };
          this.emit('progress', p);
          this.job?.opts.onProgress?.(p);
        }
        if (v !== null && v <= target && this.job?.opts.targetNoise === target) this.finishJob('noise');
      })
      .catch(() => {
        // A failed readback (e.g. device loss mid-check) only skips this check.
      })
      .finally(() => {
        this.noise.busy = false;
      });
  }

  /**
   * Latest noise estimate of the displayed image in percent (see `RenderOptions.targetNoise`), or
   * `undefined` until two snapshots exist. Updated while a `targetNoise` render runs.
   */
  get noiseEstimate(): number | undefined {
    return this.noise.value;
  }

  private finishJob(reason: RenderResult['reason']): void {
    const j = this.job;
    if (!j) return;
    this.job = null;
    this.stopLoop();
    const r: RenderResult = { samples: this.engine.samples, elapsedMs: performance.now() - this.startedAt, reason, noise: this.noise.value };
    j.resolve(r);
    this.emit('complete', r);
  }

  /** Stop rendering (accumulation is kept; `start()` or `render()` continues). */
  stop(): void {
    this.finishJob('stopped');
    this.stopLoop();
  }

  private stopLoop(): void {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  /** Restart accumulation from zero. */
  reset(): void {
    this.engine.reset();
    this.restarted();
  }

  private restarted(): void {
    this.noise = { snap: null, value: undefined, busy: this.noise.busy, gen: this.noise.gen + 1 };
    this.startedAt = performance.now();
    this.rate = { t: this.startedAt, n: 0, sps: this.rate.sps };
  }

  // ---- output ------------------------------------------------------------------------------

  /** The accumulated image as linear RGB floats (or denoised, if enabled at creation). */
  async readImage(opts: { denoised?: boolean } = {}): Promise<LinearImage> {
    this.assertLive();
    const { width, height } = this.size;
    if (opts.denoised && (this.opts.denoise ?? 'off') === 'off' && !((this.opts.mode ?? 0) & 384)) {
      throw new GlintError('not-enabled', "Denoised output needs the denoiser: create Glint with { denoise: 'fast' } or { denoise: 'neural' }.");
    }
    const data = await this.exclusive((e) => (opts.denoised ? e.readDenoised() : e.readImage()));
    return { width, height, data };
  }

  /**
   * Export the current image. `'png'` and `'png16'` are display images (exposure, tone map,
   * sRGB); `'exr'` is linear scene-referred float RGB for compositing and grading.
   */
  async export(format: ExportFormat = 'png', opts: { denoised?: boolean } = {}): Promise<Blob> {
    const img = await this.readImage(opts);
    const t = { exposure: 2 ** this.display.exposure, toneMap: this.display.toneMap };
    if (format === 'png') return encodePng(img, t, 8);
    if (format === 'png16') return encodePng(img, t, 16);
    if (format === 'exr') return encodeExr(img);
    throw new GlintError('invalid-argument', `Unknown export format "${format}". Use 'png', 'png16' or 'exr'.`);
  }

  /** Export and save the image as a file download. */
  async download(filename = 'glint.png', opts: { denoised?: boolean } = {}): Promise<void> {
    const format: ExportFormat = /\.exr$/i.test(filename) ? 'exr' : /16\.png$/i.test(filename) ? 'png16' : 'png';
    const blob = await this.export(format, opts);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  }

  // ---- diagnostics -------------------------------------------------------------------------

  /** Run the GPU hash kernel and compare bit-for-bit with the CPU. */
  async selfTest(count = 1 << 20, seed = 7): Promise<SelfTestResult> {
    const t0 = performance.now();
    const [n, dispatches, mismatches] = await this.exclusive((e) => e.selfTest(count, seed));
    return { count: n, dispatches, mismatches, passed: mismatches === 0, ms: performance.now() - t0 };
  }

  /** Mean linear RGB and sample count of pixel (x, y), from the accumulation buffer. */
  async readPixel(x: number, y: number): Promise<{ rgb: [number, number, number]; samples: number }> {
    const [r, g, b, n] = await this.exclusive((e) => e.readPixel(x, y));
    return { rgb: [r, g, b], samples: n };
  }

  /** Mean linear RGB over a pixel region (single readback). */
  async readRegionMean(x: number, y: number, w: number, h: number): Promise<[number, number, number]> {
    const [r, g, b] = await this.exclusive((e) => e.readRegionMean(x, y, w, h));
    return [r, g, b];
  }

  /** Destroy the GPU device to test recovery. */
  simulateDeviceLoss(): void {
    this.engine.simulateDeviceLoss();
  }

  /**
   * Run an async engine call with the render loop paused: wasm-bindgen async methods borrow the
   * engine across `await`, and a concurrent `frame()` would fail.
   */
  private async exclusive<T>(fn: (e: GlintWeb) => Promise<T>): Promise<T> {
    const wasRunning = this.raf !== 0;
    this.stopLoop();
    this.busy++;
    try {
      return await fn(this.engine);
    } catch (e) {
      throw toGlintError(e);
    } finally {
      this.busy--;
      if (wasRunning && this.busy === 0) this.start();
    }
  }

  private async recover(): Promise<void> {
    if (this.recovering || this.disposed) return;
    this.recovering = true;
    const cam = this.getCameraSafe();
    this.stopLoop();
    this.emit('lost', undefined);
    try {
      this.engine.free();
      // A browser that cannot hand out a new device can leave the request pending for good;
      // report that as an error instead of waiting silently.
      let timer = 0;
      const timeout = new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(`no new GPU device after ${RECOVER_TIMEOUT_MS / 1000} s`)), RECOVER_TIMEOUT_MS);
      });
      try {
        this.engine = await Promise.race([Glint.makeEngine(this.canvas, this.source, this.opts, this.envMap), timeout]);
      } finally {
        clearTimeout(timer);
      }
      this.applyState(true);
      if (cam) this.setCamera(cam);
      this.emit('recovered', undefined);
      this.start();
    } catch (e) {
      this.emit('error', new GlintError('device-lost', `The GPU device was lost and could not be recreated: ${String(e)}`, e));
    } finally {
      this.recovering = false;
    }
  }

  private getCameraSafe(): CameraState | null {
    try {
      return this.getCamera();
    } catch {
      return null;
    }
  }

  private assertLive(): void {
    if (this.disposed) throw new GlintError('disposed', 'This Glint instance was disposed; create a new one.');
  }

  /** Release all GPU resources and listeners. The instance is unusable afterwards. */
  dispose(): void {
    if (this.disposed) return;
    this.stop();
    this.disposed = true;
    this.envMap?.image.free();
    this.envMap = null;
    this.pick?.free();
    this.pick = null;
    this.camera.dispose();
    this.engine.free();
    if (this.source.kind === 'scene') this.source.handle.free();
    this.listeners = {};
  }
}

async function readEnvironmentBytes(src: EnvironmentSource): Promise<Uint8Array> {
  try {
    if (src instanceof Uint8Array) return src;
    if (src instanceof ArrayBuffer) return new Uint8Array(src);
    if (src instanceof Blob) return new Uint8Array(await src.arrayBuffer());
    const res = await fetch(src);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${String(src)}`);
    return new Uint8Array(await res.arrayBuffer());
  } catch (e) {
    throw toGlintError(e, 'scene-load', 'The environment map could not be fetched');
  }
}

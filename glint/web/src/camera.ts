/**
 * Camera handle of the public API: get and set the view, orbit around a target, and optional
 * pointer controls (drag to orbit, wheel or pinch to zoom, shift-drag or two fingers to pan).
 * Every change restarts accumulation.
 */
import { GlintError } from './errors';

export type Vec3 = [number, number, number];

export interface CameraState {
  eye: Vec3;
  target: Vec3;
  up: Vec3;
  /** Vertical field of view in degrees. */
  fov: number;
}

export interface OrbitParams {
  /** Point orbited around; default: the current target. */
  target?: Vec3;
  /** Distance from the target; default: the current distance. */
  distance?: number;
  /** Angle around the up axis, degrees; default: the current one. */
  yaw?: number;
  /** Elevation above the horizontal plane, degrees (clamped to ±89); default: the current one. */
  pitch?: number;
  /** Vertical field of view in degrees; default: unchanged. */
  fov?: number;
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const len = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: Vec3): Vec3 => scale(a, 1 / (len(a) || 1));
const DEG = Math.PI / 180;

/** Backend the camera writes to (the engine wrapper). */
export interface CameraBackend {
  getCamera(): CameraState;
  setCamera(c: CameraState): void;
}

export class GlintCamera {
  private detach: (() => void) | null = null;

  constructor(private readonly backend: CameraBackend) {}

  /** Current view. */
  get(): CameraState {
    return this.backend.getCamera();
  }

  /** Set some or all of the view; the rest is kept. */
  set(c: Partial<CameraState>): void {
    const cur = this.get();
    const next = { ...cur, ...c };
    for (const k of ['eye', 'target', 'up'] as const) {
      if (!Array.isArray(next[k]) || next[k].length !== 3 || next[k].some((v) => !Number.isFinite(v))) {
        throw new GlintError('invalid-argument', `camera.${k} must be three finite numbers, e.g. [0, 1, 4].`);
      }
    }
    this.backend.setCamera(next);
  }

  /** Spherical coordinates of the current view around its target (y up). */
  orbitState(): Required<Omit<OrbitParams, 'fov'>> {
    const c = this.get();
    const d = sub(c.eye, c.target);
    const distance = len(d);
    return {
      target: c.target,
      distance,
      yaw: Math.atan2(d[0], d[2]) / DEG,
      pitch: Math.asin(Math.max(-1, Math.min(1, d[1] / (distance || 1)))) / DEG,
    };
  }

  /** Place the camera on a sphere around a target, looking at it (y up). */
  orbit(p: OrbitParams = {}): void {
    const s = { ...this.orbitState(), ...p };
    if (!(s.distance > 0)) throw new GlintError('invalid-argument', 'orbit distance must be greater than 0.');
    const pitch = Math.max(-89, Math.min(89, s.pitch)) * DEG;
    const yaw = s.yaw * DEG;
    const eye = add(s.target, scale([Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)], s.distance));
    this.set({ eye, target: s.target, up: [0, 1, 0], ...(p.fov !== undefined ? { fov: p.fov } : {}) });
  }

  /**
   * Attach pointer controls to an element (usually the canvas). Returns a function that detaches
   * them; calling `controls()` again replaces the previous attachment.
   */
  controls(el: HTMLElement, opts: { rotateSpeed?: number; zoomSpeed?: number } = {}): () => void {
    this.detach?.();
    const rot = opts.rotateSpeed ?? 0.3;
    const zoom = opts.zoomSpeed ?? 0.0015;
    const pointers = new Map<number, { x: number; y: number }>();
    let pinch = 0;
    const pan = (dx: number, dy: number) => {
      const c = this.get();
      const f = norm(sub(c.target, c.eye));
      const r = norm(cross(f, c.up));
      const u = cross(r, f);
      const k = (len(sub(c.eye, c.target)) * Math.tan((c.fov * DEG) / 2) * 2) / (el.clientHeight || 1);
      const off = add(scale(r, -dx * k), scale(u, dy * k));
      this.set({ eye: add(c.eye, off), target: add(c.target, off) });
    };
    const down = (e: PointerEvent) => {
      el.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    };
    const move = (e: PointerEvent) => {
      const p = pointers.get(e.pointerId);
      if (!p) return;
      const dx = e.clientX - p.x;
      const dy = e.clientY - p.y;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        if (pinch) {
          const s = this.orbitState();
          this.orbit({ distance: s.distance * (pinch / d) });
        }
        pinch = d;
        pan(dx / 2, dy / 2);
        return;
      }
      if (e.shiftKey || e.buttons === 4 || e.buttons === 2) return pan(dx, dy);
      const s = this.orbitState();
      this.orbit({ yaw: s.yaw - dx * rot, pitch: s.pitch + dy * rot });
    };
    const up = (e: PointerEvent) => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinch = 0;
    };
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const s = this.orbitState();
      this.orbit({ distance: s.distance * Math.exp(e.deltaY * zoom) });
    };
    const menu = (e: Event) => e.preventDefault();
    const prevTouch = el.style.touchAction;
    el.style.touchAction = 'none';
    el.addEventListener('pointerdown', down);
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('wheel', wheel, { passive: false });
    el.addEventListener('contextmenu', menu);
    this.detach = () => {
      el.style.touchAction = prevTouch;
      el.removeEventListener('pointerdown', down);
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      el.removeEventListener('wheel', wheel);
      el.removeEventListener('contextmenu', menu);
      this.detach = null;
    };
    return this.detach;
  }

  /** Remove pointer controls, if attached. */
  dispose(): void {
    this.detach?.();
  }
}

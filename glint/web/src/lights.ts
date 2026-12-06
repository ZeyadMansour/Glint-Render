/**
 * Lights and lens for a Glint scene: softboxes (one-sided rectangular emitters), colour
 * temperature, and the depth-of-field options. Pure data and validation, no GPU.
 */
import { GlintError } from './errors';
import type { Vec3 } from './camera';

/**
 * A one-sided rectangular light. It emits from the side `facing` points to, so a softbox placed
 * above a subject should face down, towards it.
 */
export interface Softbox {
  /** Centre of the rectangle in scene units. */
  center: Vec3;
  /** Direction the light emits towards (need not be unit length). */
  facing: Vec3;
  /** Size of the rectangle in scene units, both positive. */
  width: number;
  height: number;
  /** Linear RGB colour, each channel from 0 up. Use {@link kelvinToRgb} for a colour temperature. */
  color: Vec3;
  /** Multiplier on `color` (radiance). Default 1. */
  intensity?: number;
}

/**
 * Thin-lens depth of field. `radius` is the aperture radius in scene units: 0 is a pinhole with
 * everything in focus, and a larger value blurs what is off the focal plane. `focus` is the
 * distance from the eye to the focal plane; 0 (or omitted) focuses on the camera target.
 */
export interface DepthOfField {
  radius: number;
  focus?: number;
}

/** Floats per softbox in the engine's layout: centre, facing, width, height, radiance. */
export const SOFTBOX_STRIDE = 11;

/** Validate softboxes and flatten them for the engine. Throws a `GlintError` (`invalid-argument`). */
export function softboxArray(boxes: readonly Softbox[]): Float32Array {
  const out = new Float32Array(boxes.length * SOFTBOX_STRIDE);
  boxes.forEach((b, i) => {
    const k = b.intensity ?? 1;
    const fin = (v: number[]) => v.every((x) => Number.isFinite(x));
    if (!fin([...b.center, ...b.facing, b.width, b.height, ...b.color, k])) {
      throw new GlintError('invalid-argument', `softbox ${i}: every value must be a finite number.`);
    }
    if (!(Math.hypot(...b.facing) > 1e-6)) throw new GlintError('invalid-argument', `softbox ${i}: facing must not be zero.`);
    if (!(b.width > 0 && b.height > 0)) throw new GlintError('invalid-argument', `softbox ${i}: width and height must be positive.`);
    if (b.color.some((c) => c < 0) || !(k >= 0)) throw new GlintError('invalid-argument', `softbox ${i}: colour and intensity must not be negative.`);
    out.set(
      [
        ...b.center,
        ...b.facing,
        b.width,
        b.height,
        b.color[0] * k,
        b.color[1] * k,
        b.color[2] * k,
      ],
      i * SOFTBOX_STRIDE,
    );
  });
  return out;
}

/**
 * Linear RGB for a colour temperature in kelvin (1000 to 40000), scaled so the brightest channel
 * is 1. Uses the Tanner Helland fit to the black-body locus, then sRGB to linear light.
 */
export function kelvinToRgb(kelvin: number): Vec3 {
  if (!Number.isFinite(kelvin)) throw new GlintError('invalid-argument', 'kelvin must be a number.');
  const t = Math.min(40000, Math.max(1000, kelvin)) / 100;
  const clamp = (v: number) => Math.min(255, Math.max(0, v));
  const r = t <= 66 ? 255 : clamp(329.698727446 * (t - 60) ** -0.1332047592);
  const g = t <= 66 ? clamp(99.4708025861 * Math.log(t) - 161.1195681661) : clamp(288.1221695283 * (t - 60) ** -0.0755148492);
  const b = t >= 66 ? 255 : t <= 19 ? 0 : clamp(138.5177312231 * Math.log(t - 10) - 305.0447927307);
  const lin = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  const rgb: Vec3 = [lin(r), lin(g), lin(b)];
  const max = Math.max(...rgb);
  return rgb.map((c) => c / max) as Vec3;
}

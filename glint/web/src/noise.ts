/**
 * Noise estimate for the noise-target stop condition.
 *
 * Two snapshots of the same accumulation, I1 after N1 samples and I2 after N2 > N1, hold two
 * independent estimates of each pixel: A = I1 (the first N1 samples) and
 * B = (N2·I2 − N1·I1) / (N2 − N1) (the samples added since). With per-sample variance σ²,
 * E[(A − B)²] = σ²·(1/N1 + 1/M) for M = N2 − N1, so the variance of I2 (σ²/N2) is estimated by
 * (A − B)²·N1·M / N2². The comparison is made on display values (exposure, tone map, sRGB), so
 * the number reads as "how grainy the picture looks": the RMS standard error of the displayed
 * image in percent of the display range. About 1% looks clean; 3–5% is visibly grainy.
 *
 * Pixels are subsampled on a regular grid (about {@link NOISE_SAMPLE_PIXELS} of them), which is
 * plenty for a mean over the frame and keeps the check cheap on large canvases.
 */
import { display, type DisplayTransform, type LinearImage } from './export';

/** Pixels compared per check. */
export const NOISE_SAMPLE_PIXELS = 65536;

/** Linear RGB of the subsampled pixels of one snapshot, with its sample count. */
export interface NoiseSnapshot {
  samples: number;
  width: number;
  height: number;
  stride: number;
  rgb: Float32Array;
}

/** Keep the subsampled pixels of an image for a later comparison. */
export function snapshot(img: LinearImage, samples: number): NoiseSnapshot {
  const stride = Math.max(1, Math.floor(Math.sqrt((img.width * img.height) / NOISE_SAMPLE_PIXELS)));
  const out: number[] = [];
  for (let y = Math.floor(stride / 2); y < img.height; y += stride) {
    for (let x = Math.floor(stride / 2); x < img.width; x += stride) {
      const i = (y * img.width + x) * 3;
      out.push(img.data[i], img.data[i + 1], img.data[i + 2]);
    }
  }
  return { samples, width: img.width, height: img.height, stride, rgb: new Float32Array(out) };
}

/**
 * Estimated display noise of `later`, in percent (see the module comment), or `null` when the
 * two snapshots cannot be compared (different sizes, or `later` does not have more samples).
 */
export function estimateNoise(earlier: NoiseSnapshot, later: NoiseSnapshot, t: DisplayTransform): number | null {
  const n1 = earlier.samples;
  const n2 = later.samples;
  const m = n2 - n1;
  if (n1 < 1 || m < 1 || earlier.rgb.length !== later.rgb.length || earlier.width !== later.width || earlier.height !== later.height) {
    return null;
  }
  const scale = (n1 * m) / (n2 * n2);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < later.rgb.length; i += 3) {
    let d2 = 0;
    for (let c = 0; c < 3; c++) {
      const a = earlier.rgb[i + c];
      const b = (n2 * later.rgb[i + c] - n1 * a) / m;
      const d = display(a, t) - display(b, t);
      d2 += d * d;
    }
    sum += (d2 / 3) * scale;
    count++;
  }
  return count ? Math.sqrt(sum / count) * 100 : null;
}

/**
 * Per-cell noise (percent, as in {@link estimateNoise}) on the subsampled grid of two snapshots,
 * for a heatmap. Cells follow the snapshot grid, so the map is `width` × `height` cells of the
 * subsampled image, not of every pixel. Returns null when the snapshots cannot be compared.
 */
export function noiseMap(earlier: NoiseSnapshot, later: NoiseSnapshot, t: DisplayTransform): { width: number; height: number; percent: Float32Array } | null {
  const n1 = earlier.samples;
  const n2 = later.samples;
  const m = n2 - n1;
  if (n1 < 1 || m < 1 || earlier.rgb.length !== later.rgb.length || earlier.width !== later.width || earlier.height !== later.height) {
    return null;
  }
  const stride = later.stride;
  const x0 = Math.floor(stride / 2);
  const gw = later.width > x0 ? Math.ceil((later.width - x0) / stride) : 0;
  const gh = later.height > x0 ? Math.ceil((later.height - x0) / stride) : 0;
  const cells = gw * gh;
  if (cells === 0 || cells * 3 !== later.rgb.length) return null;
  const scale = (n1 * m) / (n2 * n2);
  const percent = new Float32Array(cells);
  for (let c = 0; c < cells; c++) {
    const i = c * 3;
    let d2 = 0;
    for (let k = 0; k < 3; k++) {
      const a = earlier.rgb[i + k];
      const b = (n2 * later.rgb[i + k] - n1 * a) / m;
      const d = display(a, t) - display(b, t);
      d2 += d * d;
    }
    percent[c] = Math.sqrt((d2 / 3) * scale) * 100;
  }
  return { width: gw, height: gh, percent };
}

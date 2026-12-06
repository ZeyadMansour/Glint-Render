/**
 * Errors thrown by the Glint API. Every error is a {@link GlintError} with a stable `code`, so
 * pages can branch on the cause and show their own message; `message` is written for people
 * and says what to do next.
 */

/** Stable error codes. */
export type GlintErrorCode =
  | 'webgpu-unavailable' // the browser has no WebGPU
  | 'adapter-unavailable' // WebGPU exists but no GPU adapter or device could be created
  | 'scene-load' // a scene file could not be fetched or parsed
  | 'scene-unsupported' // the scene parsed but uses something Glint cannot render
  | 'invalid-argument' // a call got a value it cannot use
  | 'not-enabled' // the feature was not enabled when the engine was created
  | 'device-lost' // the GPU device was lost and could not be recovered
  | 'disposed' // the instance was disposed
  | 'internal'; // anything else (a bug: please report it with the message)

export class GlintError extends Error {
  readonly code: GlintErrorCode;
  /** The underlying error, when there is one. */
  readonly cause?: unknown;

  constructor(code: GlintErrorCode, message: string, cause?: unknown) {
    super(message);
    this.name = 'GlintError';
    this.code = code;
    this.cause = cause;
  }
}

/** Thrown when the browser has no WebGPU support (kept for compatibility; code `webgpu-unavailable`). */
export class WebGpuUnavailableError extends GlintError {
  constructor() {
    super(
      'webgpu-unavailable',
      'WebGPU is not available in this browser. Use Chrome or Edge 113+, Safari 26+, or Firefox 141+ ' +
        '(on Linux, enable WebGPU in the browser flags). Pages served over plain http (not localhost) ' +
        'also hide WebGPU: serve over https.',
    );
    this.name = 'WebGpuUnavailableError';
  }
}

/** Wrap an engine error (a wasm `JsError` or anything thrown) into a GlintError. */
export function toGlintError(e: unknown, fallback: GlintErrorCode = 'internal', context = ''): GlintError {
  if (e instanceof GlintError) return e;
  const raw = e instanceof Error ? e.message : String(e);
  const msg = context ? `${context}: ${raw}` : raw;
  if (/adapter|requestDevice|no suitable|device creation/i.test(raw)) {
    return new GlintError(
      'adapter-unavailable',
      `${msg}. The browser exposes WebGPU but did not give Glint a GPU; check that hardware ` +
        'acceleration is on, and try another browser.',
      e,
    );
  }
  if (/lost|destroyed/i.test(raw)) return new GlintError('device-lost', msg, e);
  if (/spectral mode/i.test(raw)) return new GlintError('scene-unsupported', msg, e);
  if (/storage buffer|maxStorage|exceeds|out of memory/i.test(raw)) {
    return new GlintError(
      'scene-unsupported',
      `${msg}. The scene or canvas is too large for this GPU's limits; try a smaller canvas or scene.`,
      e,
    );
  }
  return new GlintError(fallback, msg, e);
}

/**
 * Report whether this browser can run Glint, without creating an engine. `ok: false` comes with
 * a reason a page can show as is.
 */
export async function checkSupport(): Promise<{ ok: true; adapter: string } | { ok: false; code: GlintErrorCode; reason: string }> {
  if (typeof navigator === 'undefined' || !(navigator as Navigator & { gpu?: unknown }).gpu) {
    const e = new WebGpuUnavailableError();
    return { ok: false, code: e.code, reason: e.message };
  }
  try {
    const adapter = await (navigator as Navigator & { gpu: GPU }).gpu.requestAdapter();
    if (!adapter) {
      return {
        ok: false,
        code: 'adapter-unavailable',
        reason: 'WebGPU is present but no GPU adapter is available (hardware acceleration off, or the GPU is blocklisted).',
      };
    }
    const info = (adapter as unknown as { info?: { vendor: string; architecture: string } }).info;
    return { ok: true, adapter: info ? `${info.vendor} ${info.architecture}`.trim() || 'unknown' : 'unknown' };
  } catch (e) {
    return { ok: false, code: 'adapter-unavailable', reason: String(e) };
  }
}

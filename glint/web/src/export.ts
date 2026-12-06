/**
 * Image export for the public API: 8-bit PNG (display-referred: exposure, tone map, sRGB),
 * 16-bit PNG (same transform, 16 bits per channel) and OpenEXR (scene-referred linear float, no
 * tone map). The encoders are self-contained; deflate comes from the browser's
 * CompressionStream.
 */

/** Linear RGB image, row-major from the top-left, 3 floats per pixel. */
export interface LinearImage {
  width: number;
  height: number;
  data: Float32Array;
}

export interface DisplayTransform {
  exposure: number;
  toneMap: 'aces' | 'clamp';
}

/** ACES filmic fit (Narkowicz 2015); the present shader uses the same curve. */
function aces(x: number): number {
  const v = Math.max(x, 0);
  return (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
}

function srgb(x: number): number {
  const c = Math.min(Math.max(x, 0), 1);
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/** Display value in [0, 1] for one linear channel value. */
export function display(x: number, t: DisplayTransform): number {
  const v = Math.max(x, 0) * t.exposure;
  return srgb(t.toneMap === 'aces' ? aces(v) : v);
}

let crcTable: Uint32Array | null = null;
function crc32(bytes: Uint8Array, crc = 0xffffffff): number {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c >>> 0;
    }
  }
  for (let i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  return crc;
}

async function zlib(raw: Uint8Array<ArrayBuffer>): Promise<Uint8Array> {
  const stream = new Blob([raw]).stream().pipeThrough(new CompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function chunk(type: string, body: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + body.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, body.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(body, 8);
  dv.setUint32(8 + body.length, (crc32(out.subarray(4, 8 + body.length)) ^ 0xffffffff) >>> 0);
  return out;
}

/** PNG (RGB, 8 or 16 bits per channel) of the display-transformed image. */
export async function encodePng(img: LinearImage, t: DisplayTransform, bits: 8 | 16): Promise<Blob> {
  const { width: w, height: h, data } = img;
  const bpp = bits === 16 ? 6 : 3;
  const raw = new Uint8Array(h * (1 + w * bpp));
  const max = bits === 16 ? 65535 : 255;
  for (let y = 0; y < h; y++) {
    const row = y * (1 + w * bpp);
    raw[row] = 0; // filter: none
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 3; c++) {
        const v = Math.round(display(data[(y * w + x) * 3 + c], t) * max);
        const at = row + 1 + x * bpp + c * (bpp / 3);
        if (bits === 16) {
          raw[at] = v >> 8;
          raw[at + 1] = v & 0xff;
        } else raw[at] = v;
      }
    }
  }
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w);
  dv.setUint32(4, h);
  ihdr[8] = bits;
  ihdr[9] = 2; // truecolour
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  // sRGB chunk (rendering intent: perceptual) so viewers do not re-interpret the values.
  const parts = [sig, chunk('IHDR', ihdr), chunk('sRGB', new Uint8Array([0])), chunk('IDAT', await zlib(raw)), chunk('IEND', new Uint8Array())];
  return new Blob(parts as BlobPart[], { type: 'image/png' });
}

/**
 * OpenEXR, scanline, uncompressed, 32-bit float R, G, B (linear, scene-referred, no tone map
 * or exposure), so the full dynamic range is kept for grading.
 */
export function encodeExr(img: LinearImage): Blob {
  const { width: w, height: h, data } = img;
  const enc = new TextEncoder();
  const header: number[] = [];
  const push = (b: ArrayLike<number>) => { for (let i = 0; i < b.length; i++) header.push(b[i]); };
  const u32 = (v: number) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); return b; };
  const i32 = (v: number) => { const b = new Uint8Array(4); new DataView(b.buffer).setInt32(0, v, true); return b; };
  const f32 = (v: number) => { const b = new Uint8Array(4); new DataView(b.buffer).setFloat32(0, v, true); return b; };
  const attr = (name: string, type: string, value: ArrayLike<number>) => {
    push(enc.encode(name)); push([0]); push(enc.encode(type)); push([0]);
    push(u32(value.length)); push(value);
  };
  push(u32(20000630)); // magic
  push(u32(2)); // version 2, scanline
  // Channels in alphabetical order: B, G, R; pixel type 2 = FLOAT.
  const ch: number[] = [];
  for (const c of ['B', 'G', 'R']) {
    ch.push(...enc.encode(c), 0, ...u32(2), 0, 0, 0, 0, ...i32(1), ...i32(1));
  }
  ch.push(0);
  attr('channels', 'chlist', ch);
  attr('compression', 'compression', [0]);
  const box = [...i32(0), ...i32(0), ...i32(w - 1), ...i32(h - 1)];
  attr('dataWindow', 'box2i', box);
  attr('displayWindow', 'box2i', box);
  attr('lineOrder', 'lineOrder', [0]);
  attr('pixelAspectRatio', 'float', f32(1));
  attr('screenWindowCenter', 'v2f', [...f32(0), ...f32(0)]);
  attr('screenWindowWidth', 'float', f32(1));
  push([0]); // end of header
  const lineBytes = w * 3 * 4;
  const tableAt = header.length;
  const firstLine = tableAt + h * 8;
  const out = new Uint8Array(firstLine + h * (8 + lineBytes));
  out.set(header);
  const dv = new DataView(out.buffer);
  for (let y = 0; y < h; y++) {
    const at = firstLine + y * (8 + lineBytes);
    dv.setBigUint64(tableAt + y * 8, BigInt(at), true);
    dv.setInt32(at, y, true);
    dv.setUint32(at + 4, lineBytes, true);
    let p = at + 8;
    for (const c of [2, 1, 0]) {
      for (let x = 0; x < w; x++, p += 4) dv.setFloat32(p, data[(y * w + x) * 3 + c], true);
    }
  }
  return new Blob([out], { type: 'image/x-exr' });
}

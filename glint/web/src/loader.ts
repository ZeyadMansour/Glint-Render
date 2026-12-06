/**
 * Scene loading for the public API: fetches a glTF (.gltf with its external buffers and images,
 * or a self-contained .glb) from a URL, from dropped files, or from bytes, and packs it in the
 * layout the engine expects (JSON or GLB bytes, plus named resources concatenated).
 */
import { GlintError } from './errors';

/** A glTF material as found in the file (the JSON object; see the glTF 2.0 spec). */
export type GltfMaterial = Record<string, unknown> & {
  name?: string;
  pbrMetallicRoughness?: {
    baseColorFactor?: [number, number, number, number];
    metallicFactor?: number;
    roughnessFactor?: number;
  };
  emissiveFactor?: [number, number, number];
};

/**
 * Called once per material before the scene is built. Return a changed material (or mutate and
 * return the argument) to override it; return nothing to keep it.
 */
export type MaterialHook = (material: GltfMaterial, index: number) => GltfMaterial | void;

/** What {@link Glint.loadScene} accepts. */
export type SceneSource =
  | string // URL of a .gltf or .glb
  | URL
  | File // a .glb
  | File[] // a .gltf with its .bin and textures (e.g. from a file input or a drop)
  | FileList
  | ArrayBuffer // .glb bytes
  | Uint8Array;

export interface PackedGltf {
  json: Uint8Array;
  names: string[];
  lengths: Uint32Array;
  data: Uint8Array;
}

const GLB_MAGIC = 0x46546c67; // "glTF"

function isGlb(bytes: Uint8Array): boolean {
  return bytes.byteLength >= 12 && new DataView(bytes.buffer, bytes.byteOffset, 12).getUint32(0, true) === GLB_MAGIC;
}

/** Resource URIs (buffers and images) a .gltf refers to, excluding embedded data: URIs. */
function externalUris(doc: { buffers?: { uri?: string }[]; images?: { uri?: string }[] }): string[] {
  const uris = [...(doc.buffers ?? []), ...(doc.images ?? [])]
    .map((x) => x.uri)
    .filter((u): u is string => typeof u === 'string' && !u.startsWith('data:'));
  return [...new Set(uris)];
}

function pack(json: Uint8Array, resources: Map<string, Uint8Array>): PackedGltf {
  const names = [...resources.keys()];
  const lengths = new Uint32Array(names.map((n) => resources.get(n)!.byteLength));
  const data = new Uint8Array(lengths.reduce((a, b) => a + b, 0));
  let at = 0;
  for (const n of names) {
    data.set(resources.get(n)!, at);
    at += resources.get(n)!.byteLength;
  }
  return { json, names, lengths, data };
}

/** Apply the material hook to glTF JSON; GLB files get their JSON chunk rewritten. */
function applyHook(bytes: Uint8Array, hook?: MaterialHook): Uint8Array {
  if (!hook) return bytes;
  if (!isGlb(bytes)) {
    const doc = JSON.parse(new TextDecoder().decode(bytes));
    hookMaterials(doc, hook);
    return new TextEncoder().encode(JSON.stringify(doc));
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLen = dv.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen)));
  hookMaterials(doc, hook);
  let json = new TextEncoder().encode(JSON.stringify(doc));
  const pad = (4 - (json.byteLength % 4)) % 4;
  if (pad) {
    const p = new Uint8Array(json.byteLength + pad).fill(0x20);
    p.set(json);
    json = p;
  }
  const rest = bytes.subarray(20 + jsonLen);
  const out = new Uint8Array(20 + json.byteLength + rest.byteLength);
  const o = new DataView(out.buffer);
  o.setUint32(0, GLB_MAGIC, true);
  o.setUint32(4, 2, true);
  o.setUint32(8, out.byteLength, true);
  o.setUint32(12, json.byteLength, true);
  o.setUint32(16, 0x4e4f534a, true); // "JSON"
  out.set(json, 20);
  out.set(rest, 20 + json.byteLength);
  return out;
}

function hookMaterials(doc: { materials?: GltfMaterial[] }, hook: MaterialHook): void {
  (doc.materials ?? []).forEach((m, i) => {
    const r = hook(m, i);
    if (r) doc.materials![i] = r;
  });
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  let res: Response;
  try {
    res = await fetch(url);
  } catch (e) {
    throw new GlintError('scene-load', `Could not fetch ${url} (network error or blocked by CORS).`, e);
  }
  if (!res.ok) throw new GlintError('scene-load', `Could not fetch ${url}: HTTP ${res.status}.`);
  return new Uint8Array(await res.arrayBuffer());
}

/** Load and pack a scene from any {@link SceneSource}. */
export async function loadGltfSource(src: SceneSource, hook?: MaterialHook): Promise<PackedGltf> {
  if (src instanceof ArrayBuffer || src instanceof Uint8Array) {
    const bytes = src instanceof Uint8Array ? src : new Uint8Array(src);
    if (!isGlb(bytes)) {
      throw new GlintError('scene-load', 'Bytes passed to loadScene must be a .glb (binary glTF). For a .gltf, pass its URL or its files.');
    }
    return pack(applyHook(bytes, hook), new Map());
  }
  if (typeof File !== 'undefined' && (src instanceof File || Array.isArray(src) || (typeof FileList !== 'undefined' && src instanceof FileList))) {
    const files = src instanceof File ? [src] : Array.from(src as ArrayLike<File>);
    const main = files.find((f) => /\.glb$/i.test(f.name)) ?? files.find((f) => /\.gltf$/i.test(f.name));
    if (!main) throw new GlintError('scene-load', 'No .glb or .gltf file among the files given.');
    const bytes = new Uint8Array(await main.arrayBuffer());
    if (isGlb(bytes)) return pack(applyHook(bytes, hook), new Map());
    const doc = JSON.parse(new TextDecoder().decode(bytes));
    const byName = new Map(files.map((f) => [f.name, f]));
    const resources = new Map<string, Uint8Array>();
    for (const uri of externalUris(doc)) {
      const f = byName.get(decodeURIComponent(uri).split('/').pop()!);
      if (!f) throw new GlintError('scene-load', `The .gltf needs "${uri}", which was not among the files given. Select or drop it together with the .gltf.`);
      resources.set(uri, new Uint8Array(await f.arrayBuffer()));
    }
    return pack(applyHook(bytes, hook), resources);
  }
  const url = new URL(String(src), typeof location !== 'undefined' ? location.href : undefined).href;
  const bytes = await fetchBytes(url);
  if (isGlb(bytes)) return pack(applyHook(bytes, hook), new Map());
  let doc: { buffers?: { uri?: string }[]; images?: { uri?: string }[] };
  try {
    doc = JSON.parse(new TextDecoder().decode(bytes));
  } catch (e) {
    throw new GlintError('scene-load', `${url} is neither a .glb nor valid glTF JSON.`, e);
  }
  const resources = new Map<string, Uint8Array>();
  await Promise.all(
    externalUris(doc).map(async (uri) => resources.set(uri, await fetchBytes(new URL(uri, url).href))),
  );
  return pack(applyHook(bytes, hook), resources);
}

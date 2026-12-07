/**
 * Model library backed by Poly Haven: free CC0 models, HDRIs and PBR textures, with a keyless
 * public API (https://api.polyhaven.com). Assets are CC0; the API terms ask that an app show a
 * visible "Powered by Poly Haven" credit, which the library UI renders with every asset.
 */

export const POLY_HAVEN_API = 'https://api.polyhaven.com';
export const POLY_HAVEN_CREDIT = 'Powered by Poly Haven';

/** One asset from /assets?type=models, trimmed to what the library shows. */
export interface LibraryModel {
  slug: string;
  name: string;
  categories: string[];
  authors: string[];
  polycount: number;
  thumbnail: string;
}

/** The glTF entries for one resolution: the .gltf URL and its external resources by uri. */
export interface GltfChoice {
  resolution: string;
  url: string;
  include: Record<string, { url: string; size: number }>;
}

interface RawAsset {
  name?: string;
  categories?: string[];
  authors?: Record<string, string>;
  polycount?: number;
  thumbnail_url?: string;
}

/** Rewrites each external buffer and image uri of a glTF document to its absolute download URL. */
export function rewriteExternalUris(
  doc: { buffers?: { uri?: string }[]; images?: { uri?: string }[] },
  include: Record<string, { url: string }>,
): void {
  for (const item of [...(doc.buffers ?? []), ...(doc.images ?? [])]) {
    const uri = item.uri;
    if (typeof uri !== 'string' || uri.startsWith('data:')) continue;
    const entry = include[uri];
    if (!entry) throw new Error(`The model needs "${uri}", which the Poly Haven file list does not give.`);
    item.uri = entry.url;
  }
}

/** The one-line licence and credit shown with an asset. */
export function licenseLine(model: Pick<LibraryModel, 'name' | 'authors'>): string {
  const by = model.authors.length ? ` by ${model.authors.join(', ')}` : '';
  return `${model.name}${by} · CC0 (free to use, no attribution required) · ${POLY_HAVEN_CREDIT}`;
}

/** Lists the models, sorted by name. Throws on network or HTTP failure. */
export async function listModels(signal?: AbortSignal): Promise<LibraryModel[]> {
  const res = await fetch(`${POLY_HAVEN_API}/assets?type=models`, { signal });
  if (!res.ok) throw new Error(`Poly Haven returned HTTP ${res.status} for the model list.`);
  const raw = (await res.json()) as Record<string, RawAsset>;
  return Object.entries(raw)
    .map(([slug, a]) => ({
      slug,
      name: a.name ?? slug,
      categories: a.categories ?? [],
      authors: Object.keys(a.authors ?? {}),
      polycount: a.polycount ?? 0,
      thumbnail: a.thumbnail_url ?? '',
    }))
    .sort((x, y) => x.name.localeCompare(y.name));
}

/** Finds the glTF resolutions for one model, largest first. */
export async function gltfChoices(slug: string, signal?: AbortSignal): Promise<GltfChoice[]> {
  const res = await fetch(`${POLY_HAVEN_API}/files/${encodeURIComponent(slug)}`, { signal });
  if (!res.ok) throw new Error(`Poly Haven has no file list for ${slug} (HTTP ${res.status}).`);
  const files = (await res.json()) as { gltf?: Record<string, { gltf?: { url: string; include?: GltfChoice['include'] } }> };
  const byRes = files.gltf ?? {};
  return Object.entries(byRes)
    .filter(([, v]) => v.gltf?.url)
    .map(([resolution, v]) => ({ resolution, url: v.gltf!.url, include: v.gltf!.include ?? {} }))
    .sort((a, b) => parseInt(b.resolution, 10) - parseInt(a.resolution, 10));
}

/**
 * Downloads one resolution's .gltf, points its external resources at Poly Haven's download URLs,
 * and returns a blob URL that `Glint.loadScene` can read like any local .gltf.
 */
export async function gltfBlobUrl(choice: GltfChoice, signal?: AbortSignal): Promise<string> {
  const res = await fetch(choice.url, { signal });
  if (!res.ok) throw new Error(`Could not download the model (HTTP ${res.status}).`);
  const doc = (await res.json()) as { buffers?: { uri?: string }[]; images?: { uri?: string }[] };
  rewriteExternalUris(doc, choice.include);
  const blob = new Blob([JSON.stringify(doc)], { type: 'model/gltf+json' });
  return URL.createObjectURL(blob);
}

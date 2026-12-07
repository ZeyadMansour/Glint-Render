// Browser test of the model library (run by web/api-test.mjs library-test in headless Chromium).
// Loads a Poly Haven model through the library client into the engine and renders it. Each check
// is recorded as { name, ok, detail }; the page exposes the list as window.glintApiTest.
import { Glint } from './glint';
import * as library from './library';

type Check = { name: string; ok: boolean; detail: string };
declare global {
  interface Window { glintApiTest?: Promise<Check[]> }
}

async function run(): Promise<Check[]> {
  const out: Check[] = [];
  const check = (name: string, ok: boolean, detail = '') => out.push({ name, ok, detail });
  const canvas = document.getElementById('view') as HTMLCanvasElement;

  const models = await library.listModels();
  check('model list loads from Poly Haven', models.length > 100, `${models.length} models`);

  const choices = await library.gltfChoices('ArmChair_01');
  const oneK = choices.find((c) => c.resolution === '1k');
  check('a 1k glTF choice exists', !!oneK, choices.map((c) => c.resolution).join(','));
  if (!oneK) return out;

  const url = await library.gltfBlobUrl(oneK);
  const glint = await Glint.create(canvas, { autoStart: false });
  try {
    await glint.loadScene(url, { environment: 0.8 });
    check('library model loads into the scene', true, 'ArmChair_01 1k');
    const r = await glint.render({ targetSamples: 8 });
    check('library model renders', r.reason === 'samples' && r.samples === 8, JSON.stringify(r));
    const img = await glint.readImage();
    let sum = 0;
    for (const v of img.data) sum += v;
    check('rendered image is not black', sum / img.data.length > 0.01, `mean ${(sum / img.data.length).toFixed(3)}`);
  } catch (e) {
    check('library model loads into the scene', false, String(e));
  } finally {
    glint.dispose();
    URL.revokeObjectURL(url);
  }
  check('credit line names Poly Haven', library.licenseLine({ name: 'Arm Chair 01', authors: [] }).includes(library.POLY_HAVEN_CREDIT));
  return out;
}

window.glintApiTest = run();

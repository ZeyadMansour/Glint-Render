// Glint gallery: the demo app. Scene picker, live quality/caustics/denoise/exposure/bounce
// controls, drop-your-own-glTF, export, and visible error handling (code + message).
import { Glint, GlintError, checkSupport } from './glint';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('view');
const statusEl = $('status');
declare global { interface Window { gallery?: Glint } }

const SCENES: { id: string; label: string; builtin?: string; url?: string; light?: number; env?: number; caustics?: 'mnee'; orbit?: { yaw: number; pitch: number; distance: number } }[] = [
  { id: 'blocks', label: 'Blocks', url: `${import.meta.env.BASE_URL}models/blocks.glb`, env: 0.8, orbit: { yaw: 35, pitch: 22, distance: 4.5 } },
  { id: 'cornell', label: 'Cornell box', builtin: 'cornell' },
  { id: 'caustic', label: 'Glass + water caustic', builtin: 'glass-water-caustic', caustics: 'mnee' },
  { id: 'prism', label: 'Glass prism', builtin: 'glass-prism' },
];

let glint: Glint | null = null;

function say(text: string, err = false) {
  statusEl.textContent = text;
  statusEl.className = err ? 'err' : '';
}
function fail(e: unknown) {
  const g = e instanceof GlintError ? e : null;
  say(g ? `${g.code}: ${g.message}` : String(e), true);
}

async function main() {
  const support = await checkSupport();
  if (!support.ok) {
    const b = $('banner');
    b.hidden = false;
    b.textContent = support.reason;
    say('WebGPU is not available here.', true);
    return;
  }
  glint = await Glint.create(canvas, {
    autoStart: false,
    onProgress: (p) => say(`${p.samples} samples per pixel · ${p.samplesPerSecond.toFixed(1)} spp/s`),
    onError: fail,
    onRecovered: () => say('GPU device lost and recovered'),
  });
  window.gallery = glint;
  $('caps').textContent = glint.capabilities.split('\n').slice(0, 3).join(' · ');
  glint.camera.controls(canvas);

  const row = $('scenes');
  const buttons = new Map<string, HTMLButtonElement>();
  const select = async (id: string) => {
    const s = SCENES.find((x) => x.id === id)!;
    buttons.forEach((b, k) => b.setAttribute('aria-pressed', String(k === id)));
    say(`Loading ${s.label}…`);
    try {
      if (s.caustics) { ($('caustics') as HTMLSelectElement).value = 'mnee'; await glint!.reconfigure({ caustics: 'mnee' }); }
      if (s.url) await glint!.loadScene(s.url, { environment: s.env });
      else await glint!.loadBuiltin(s.builtin!);
      if (s.orbit) glint!.camera.orbit(s.orbit);
      glint!.start();
    } catch (e) { fail(e); }
  };
  for (const s of SCENES) {
    const b = document.createElement('button');
    b.textContent = s.label;
    b.onclick = () => void select(s.id);
    buttons.set(s.id, b);
    row.append(b);
  }

  const opt = (id: string, key: 'quality' | 'caustics' | 'denoise') => {
    ($(id) as HTMLSelectElement).onchange = async (e) => {
      try { await glint!.reconfigure({ [key]: (e.target as HTMLSelectElement).value } as never); glint!.start(); } catch (err) { fail(err); }
    };
  };
  opt('quality', 'quality'); opt('caustics', 'caustics'); opt('denoise', 'denoise');
  $<HTMLInputElement>('exposure').oninput = (e) => {
    const v = Number((e.target as HTMLInputElement).value);
    $('expOut').textContent = v.toFixed(1);
    glint!.setDisplay({ exposure: v });
  };
  $<HTMLInputElement>('bounces').oninput = (e) => {
    const v = Number((e.target as HTMLInputElement).value);
    $('bounceOut').textContent = String(v);
    try { glint!.setRenderSettings({ maxBounces: v }); } catch (err) { fail(err); }
  };
  const save = (id: string, name: string) => ($(id).onclick = async () => {
    try { await glint!.download(name, { denoised: ($('denoise') as HTMLSelectElement).value !== 'off' }); } catch (e) { fail(e); }
  });
  save('png', 'glint.png'); save('png16', 'glint16.png'); save('exr', 'glint.exr');

  const drop = $('drop');
  const load = async (files: File[]) => {
    say('Loading your model…');
    try { await glint!.loadScene(files, { environment: 0.8 }); glint!.start(); buttons.forEach((b) => b.setAttribute('aria-pressed', 'false')); }
    catch (e) { fail(e); }
  };
  for (const t of ['dragenter', 'dragover']) drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); });
  for (const t of ['dragleave', 'drop']) drop.addEventListener(t, () => drop.classList.remove('over'));
  document.body.addEventListener('dragover', (e) => e.preventDefault());
  document.body.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer?.files.length) void load(Array.from(e.dataTransfer.files)); });

  await select('blocks');
}

main().catch(fail);

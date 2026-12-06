// Glint Render: the installable app (PWA). Scene and light choice, render until clean, export.
// Uses only the public Glint API; everything runs on the device.
import '@fontsource/space-grotesk/400.css';
import '@fontsource/space-grotesk/500.css';
import '@fontsource/space-grotesk/600.css';
import { Glint, GlintError, checkSupport } from './glint';

const BASE = import.meta.env.BASE_URL;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('view');
const statusEl = $('status');

type Env = 'studio' | 'sunset' | 'overcast' | 'sky' | 'none';
interface Settings {
  env: Env;
  intensity: number;
  rotation: number;
  elevation: number;
  azimuth: number;
  focal: number;
  stop: 'noise' | 'samples';
  noise: number;
  samples: number;
  timeLimit: number;
  quality: 'full' | 'preview';
  caustics: boolean;
  spectral: boolean;
  denoise: 'off' | 'fast' | 'neural';
  exposure: number;
}

const DEFAULTS: Settings = {
  env: 'studio', intensity: 1, rotation: 0, elevation: 35, azimuth: 40, focal: 35, stop: 'noise', noise: 2, samples: 256,
  timeLimit: 300000, quality: 'full', caustics: false, spectral: false, denoise: 'off', exposure: 0,
};

const SCENES = [
  { id: 'blocks', label: 'Blocks', url: `${BASE}models/blocks.glb` },
  { id: 'cornell', label: 'Cornell box', builtin: 'cornell' },
  { id: 'prism', label: 'Glass prism', builtin: 'glass-prism' },
  { id: 'caustic', label: 'Glass + water', builtin: 'glass-water-caustic', caustics: true },
] as const;

const ENVS: { id: Env; label: string }[] = [
  { id: 'studio', label: 'Studio' },
  { id: 'sunset', label: 'Sunset' },
  { id: 'overcast', label: 'Overcast' },
  { id: 'sky', label: 'Sky + sun' },
  { id: 'none', label: 'Plain grey' },
];

// Saved per device (not essential: wrapped so private windows still work).
function loadSettings(): Settings {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem('glint-render') ?? '{}') };
  } catch {
    return { ...DEFAULTS };
  }
}
function saveSettings(s: Settings) {
  try {
    localStorage.setItem('glint-render', JSON.stringify(s));
  } catch {
    /* storage unavailable: settings last for this visit only */
  }
}

const s = loadSettings();
let glint: Glint | null = null;
// What the renderer already has. Each change that needs a rebuild is skipped when nothing changed.
let appliedTransport = '';
let appliedEnv = '';
let rendering = false;
let sceneId = 'blocks';

function say(text: string, err = false) {
  statusEl.textContent = text;
  statusEl.className = err ? 'err' : '';
}
function fail(e: unknown) {
  const g = e instanceof GlintError ? e : null;
  say(g ? g.message : String(e), true);
  rendering = false;
  setFringe(FRINGE.idle);
  syncButtons();
}
function pill(id: string, text: string, cls = '') {
  const el = $(id);
  el.textContent = text;
  el.className = `pill ${cls}`;
}
// The g's fringe is the progress signal: wide while the frame is noisy, closed when it is clean.
const FRINGE = { idle: 2, working: 5, clean: 0.4 };
function setFringe(px: number) {
  document.documentElement.style.setProperty('--fringe', `${Math.max(0.4, Math.min(6, px)).toFixed(2)}px`);
}
function syncButtons() {
  $<HTMLButtonElement>('start').disabled = rendering;
  $<HTMLButtonElement>('stop').disabled = !rendering;
  document.querySelectorAll<HTMLElement>('[data-scene]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.scene === sceneId)));
  document.querySelectorAll<HTMLElement>('[data-env]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.env === s.env)));
  $('skyRow').hidden = s.env !== 'sky';
}

// ---- lighting ------------------------------------------------------------------------------

function envKey(): string {
  return s.env === 'sky' ? `sky|${s.elevation}|${s.azimuth}|${s.intensity}` : s.env;
}

async function applyEnv(force = false) {
  if (!glint) return;
  if (!force && appliedEnv === envKey()) return;
  appliedEnv = envKey();
  if (s.env === 'none') {
    await glint.clearEnvironmentMap();
  } else if (s.env === 'sky') {
    await glint.setSky({ elevation: s.elevation, azimuth: s.azimuth, intensity: s.intensity });
  } else {
    await glint.setEnvironmentMap(`${BASE}env/${s.env}.hdr`, { intensity: s.intensity, rotation: s.rotation });
  }
}

// ---- scenes --------------------------------------------------------------------------------

async function pickScene(id: string) {
  const sc = SCENES.find((x) => x.id === id);
  if (!glint || !sc) return;
  sceneId = id;
  syncButtons();
  say(`Loading ${sc.label}…`);
  try {
    if ('caustics' in sc && sc.caustics && !s.caustics) {
      s.caustics = true;
      $<HTMLInputElement>('caustics').checked = true;
      saveSettings(s);
    }
    if ('url' in sc) await glint.loadScene(sc.url, { environment: 0.8 });
    else await glint.loadBuiltin(sc.builtin);
    await reapplyTransport();
    setFringe(FRINGE.idle);
    glint.camera.orbit(id === 'blocks' ? { yaw: 35, pitch: 22, distance: 4.5 } : {});
    say('Ready. Press Render.');
  } catch (e) {
    fail(e);
  }
}

async function loadFiles(files: File[]) {
  if (!glint || !files.length) return;
  say('Loading your model…');
  try {
    await glint.loadScene(files, { environment: 0.8 });
    sceneId = '';
    syncButtons();
    await reapplyTransport();
    say(`Loaded ${files[0].name}. Press Render.`);
  } catch (e) {
    fail(e);
  }
}

// ---- lens and takes -------------------------------------------------------------------------

const LENSES = [24, 35, 50, 85, 100];
/** Field of view (degrees, full height) of a lens on a 36 mm wide full-frame sensor. */
function fovFor(mm: number): number {
  return (2 * Math.atan(18 / mm) * 180) / Math.PI;
}
function setLens(mm: number) {
  s.focal = mm;
  saveSettings(s);
  glint?.camera.set({ fov: fovFor(mm) });
  document.querySelectorAll<HTMLElement>('[data-lens]').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.lens) === mm)));
  $('fovOut').textContent = `${mm} mm full-frame, ${fovFor(mm).toFixed(0)}° field of view`;
}

interface Take {
  id: number;
  url: string;
  sceneId: string;
  env: Settings['env'];
  intensity: number;
  rotation: number;
  elevation: number;
  azimuth: number;
  focal: number;
  camera: { eye: number[]; target: number[]; up: number[]; fov: number };
}
const takes: Take[] = [];
let takeCount = 0;
let activeTake: Take | null = null;

async function addTake() {
  if (!glint) return;
  if (rendering) return say('Wait for the render to finish, then take the frame.', true);
  if (!glint.samples) return say('Render the frame first, then take it.', true);
  try {
    say('Saving take…');
    const blob = await glint.export('png');
    takeCount += 1;
    const take: Take = {
      id: takeCount, url: URL.createObjectURL(blob), sceneId: sceneId,
      env: s.env, intensity: s.intensity, rotation: s.rotation, elevation: s.elevation, azimuth: s.azimuth, focal: s.focal,
      camera: glint.camera.get(),
    };
    takes.push(take);
    renderTakes();
    say(`Take ${take.id} saved. Click it to come back to this framing.`);
  } catch (e) {
    fail(e);
  }
}

function renderTakes() {
  const strip = $('takes');
  strip.replaceChildren();
  for (const t of takes) {
    const b = document.createElement('button');
    b.className = 'take';
    b.type = 'button';
    b.setAttribute('role', 'listitem');
    b.setAttribute('aria-label', `Take ${t.id}`);
    b.setAttribute('aria-pressed', String(activeTake === t));
    const img = document.createElement('img');
    img.src = t.url;
    img.alt = '';
    const n = document.createElement('span');
    n.textContent = String(t.id);
    b.append(img, n);
    b.onclick = () => void (activeTake === t ? clearWipe() : restoreTake(t));
    strip.append(b);
  }
}

async function restoreTake(t: Take) {
  if (!glint) return;
  if (rendering) stopRender();
  Object.assign(s, { env: t.env, intensity: t.intensity, rotation: t.rotation, elevation: t.elevation, azimuth: t.azimuth, focal: t.focal });
  saveSettings(s);
  syncLightControls();
  try {
    if (t.sceneId && t.sceneId !== sceneId) await pickScene(t.sceneId);
    await applyEnv();
    glint.camera.set(t.camera as Parameters<typeof glint.camera.set>[0]);
    setLens(t.focal);
    activeTake = t;
    renderTakes();
    showWipe(t);
    say(`Back at take ${t.id}. Press Render to refine it.`);
  } catch (e) {
    fail(e);
  }
}

function clearWipe() {
  activeTake = null;
  $('wipe').hidden = true;
  $('wipeRow').hidden = true;
  renderTakes();
}

function showWipe(t: Take) {
  const img = $<HTMLImageElement>('wipe');
  img.src = t.url;
  img.hidden = false;
  $('wipeRow').hidden = false;
  placeWipe();
}

// The take covers the live frame exactly; the slider reveals how much of it is shown.
function placeWipe() {
  const img = $<HTMLImageElement>('wipe');
  if (img.hidden) return;
  const r = canvas.getBoundingClientRect();
  Object.assign(img.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
  updateWipe();
}
function updateWipe() {
  const amt = Number($<HTMLInputElement>('wipeAmt').value);
  $('wipe').style.clipPath = `inset(0 ${100 - amt}% 0 0)`;
}

// ---- render --------------------------------------------------------------------------------

async function startRender() {
  if (!glint || rendering) return;
  rendering = true;
  syncButtons();
  const stopMode = s.stop === 'noise' ? { targetNoise: s.noise } : { targetSamples: s.samples };
  setFringe(FRINGE.working);
  say(s.stop === 'noise' ? `Rendering until noise is below ${s.noise}%…` : `Rendering ${s.samples} samples…`);
  try {
    const r = await glint.render({ ...stopMode, timeLimitMs: s.timeLimit });
    rendering = false;
    syncButtons();
    // Clean frame: the fringe closes. Otherwise it rests at the last noise it saw.
    setFringe(r.reason === 'noise' ? FRINGE.clean : r.noise !== undefined ? r.noise * 0.9 : FRINGE.idle);
    const secs = (r.elapsedMs / 1000).toFixed(1);
    if (r.reason === 'noise') say(`Clean: ${r.samples} samples, noise ${r.noise?.toFixed(1)}%, ${secs} s.`);
    else if (r.reason === 'samples') say(`Done: ${r.samples} samples in ${secs} s${r.noise !== undefined ? `, noise ${r.noise.toFixed(1)}%` : ''}.`);
    else if (r.reason === 'time') say(`Time limit reached at ${r.samples} samples${r.noise !== undefined ? `, noise ${r.noise.toFixed(1)}%` : ''}. Render again to keep going.`);
    else say(`Stopped at ${r.samples} samples.`);
  } catch (e) {
    fail(e);
  }
}

function stopRender() {
  glint?.stop();
  rendering = false;
  setFringe(FRINGE.idle);
  syncButtons();
}

// Spectral and caustics change which GPU program runs; rebuild only when a switch changes.
function transportOptions() {
  return {
    quality: s.quality,
    caustics: s.caustics ? ('mnee' as const) : ('off' as const),
    denoise: s.denoise,
    // Spectral transport needs grey light: only request it when there is no environment map.
    spectral: s.spectral && s.env === 'none',
  };
}

async function reapplyTransport() {
  if (!glint) return;
  const opts = transportOptions();
  const key = JSON.stringify(opts);
  if (key === appliedTransport) return;
  await glint.reconfigure(opts);
  appliedTransport = key;
}

// The sun dome: centre is overhead, the rim is the horizon. Drag the sun to set its height and direction.
function drawDome() {
  const c = $<HTMLCanvasElement>('dome');
  const g = c.getContext('2d');
  if (!g) return;
  const R = c.width / 2 - 6, cx = c.width / 2, cy = c.height / 2;
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = '#0E0F13';
  g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.fill();
  g.strokeStyle = '#343b4a'; g.lineWidth = 1;
  g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.stroke();
  g.beginPath(); g.arc(cx, cy, R / 2, 0, Math.PI * 2); g.stroke();
  g.beginPath(); g.moveTo(cx - R, cy); g.lineTo(cx + R, cy); g.moveTo(cx, cy - R); g.lineTo(cx, cy + R); g.stroke();
  const r = (R * (90 - s.elevation)) / 85;
  const az = (s.azimuth * Math.PI) / 180;
  const x = cx + r * Math.sin(az), y = cy - r * Math.cos(az);
  g.fillStyle = 'rgba(220, 132, 60, .28)';
  g.beginPath(); g.arc(x, y, 14, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#DC843C';
  g.beginPath(); g.arc(x, y, 6, 0, Math.PI * 2); g.fill();
  $('elevOut').textContent = `${s.elevation}°`;
  $('azOut').textContent = `${s.azimuth}°`;
}

function bindDome() {
  const c = $<HTMLCanvasElement>('dome');
  let last = 0;
  const moveSun = (e: PointerEvent, commit: boolean) => {
    const rect = c.getBoundingClientRect();
    const R = rect.width / 2 - 6 * (rect.width / c.width);
    const dx = e.clientX - (rect.left + rect.width / 2);
    const dy = e.clientY - (rect.top + rect.height / 2);
    const dist = Math.min(R, Math.hypot(dx, dy));
    // Edge of the dome is the horizon (5°), centre is overhead (80°).
    s.elevation = Math.round(Math.max(5, Math.min(80, 90 - (dist / R) * 85)));
    s.azimuth = Math.round(((Math.atan2(dx, -dy) * 180) / Math.PI + 360) % 360);
    saveSettings(s);
    drawDome();
    const now = performance.now();
    if (commit || now - last > 150) {
      last = now;
      if (s.env === 'sky') void applyEnv().catch(fail);
    }
  };
  c.onpointerdown = (e) => { c.setPointerCapture(e.pointerId); moveSun(e, false); };
  c.onpointermove = (e) => { if (c.hasPointerCapture(e.pointerId)) moveSun(e, false); };
  c.onpointerup = (e) => { moveSun(e, true); };
  drawDome();
}

function syncLightControls() {
  $<HTMLInputElement>('intensity').value = String(s.intensity);
  $('intensityOut').textContent = s.intensity.toFixed(2);
  $<HTMLInputElement>('rotation').value = String(s.rotation);
  $('rotationOut').textContent = `${s.rotation}°`;
  drawDome();
  document.querySelectorAll<HTMLElement>('[data-env]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.env === s.env)));
  $('skyRow').hidden = s.env !== 'sky';
}

// ---- wiring --------------------------------------------------------------------------------

function bindControls() {
  // Scenes
  const scenes = $('scenes');
  for (const sc of SCENES) {
    const b = document.createElement('button');
    b.textContent = sc.label;
    b.dataset.scene = sc.id;
    b.onclick = () => void pickScene(sc.id);
    scenes.append(b);
  }
  $('pickModel').onclick = () => $('modelFile').click();
  $<HTMLInputElement>('modelFile').onchange = (e) => void loadFiles(Array.from((e.target as HTMLInputElement).files ?? []));

  // Lights
  const envs = $('envs');
  for (const en of ENVS) {
    const b = document.createElement('button');
    b.textContent = en.label;
    b.dataset.env = en.id;
    b.onclick = async () => {
      s.env = en.id;
      saveSettings(s);
      syncButtons();
      if (!glint) return;
      if (en.id !== 'none' && s.spectral) {
        s.spectral = false;
        $<HTMLInputElement>('spectral').checked = false;
        saveSettings(s);
        await reapplyTransport();
      }
      try {
        await applyEnv();
        say(`Light: ${en.label.toLowerCase()}.`);
      } catch (e) {
        fail(e);
      }
    };
    envs.append(b);
  }
  const bindRange = (id: string, out: string, fmt: (v: number) => string, key: keyof Settings, live: boolean, apply: () => void) => {
    const el = $<HTMLInputElement>(id);
    el.value = String(s[key]);
    $(out).textContent = fmt(Number(el.value));
    el.oninput = () => {
      $(out).textContent = fmt(Number(el.value));
      (s as unknown as Record<string, number>)[key] = Number(el.value);
      saveSettings(s);
      if (live) apply();
    };
    el.onchange = () => apply();
  };
  // Intensity and rotation of a .hdr map update without re-reading the file; the sky rebuilds.
  const updateLight = (patch: { intensity?: number; rotation?: number }) => {
    if (!glint || s.env === 'none') return;
    const job = s.env === 'sky' ? applyEnv() : glint.updateEnvironmentMap(patch);
    job.catch(fail);
  };
  bindRange('intensity', 'intensityOut', (v) => v.toFixed(2), 'intensity', false, () => updateLight({ intensity: s.intensity }));
  bindRange('rotation', 'rotationOut', (v) => `${v}°`, 'rotation', false, () => updateLight({ rotation: s.rotation }));
  bindDome();
  const lenses = $('lenses');
  for (const mm of LENSES) {
    const b = document.createElement('button');
    b.textContent = `${mm} mm`;
    b.dataset.lens = String(mm);
    b.onclick = () => setLens(mm);
    lenses.append(b);
  }
  $('addTake').onclick = () => void addTake();
  $<HTMLInputElement>('wipeAmt').oninput = updateWipe;
  window.addEventListener('resize', placeWipe);
  bindRange('noise', 'noiseOut', (v) => `${v}%`, 'noise', false, () => undefined);
  bindRange('samples', 'samplesOut', (v) => String(v), 'samples', false, () => undefined);
  bindRange('exposure', 'expOut', (v) => v.toFixed(1), 'exposure', true, () => glint?.setDisplay({ exposure: s.exposure }));

  // Render
  const stopMode = $<HTMLSelectElement>('stopMode');
  stopMode.value = s.stop;
  const showStop = () => {
    s.stop = stopMode.value as Settings['stop'];
    $('noiseRow').hidden = s.stop !== 'noise';
    $('samplesRow').hidden = s.stop !== 'samples';
    saveSettings(s);
  };
  stopMode.onchange = showStop;
  showStop();
  const timeLimit = $<HTMLSelectElement>('timeLimit');
  timeLimit.value = String(s.timeLimit);
  timeLimit.onchange = () => { s.timeLimit = Number(timeLimit.value); saveSettings(s); };
  $('start').onclick = () => void startRender();
  $('stop').onclick = stopRender;

  // Quality, caustics, spectral, denoise
  const quality = $<HTMLSelectElement>('quality');
  quality.value = s.quality;
  quality.onchange = async () => {
    s.quality = quality.value as Settings['quality'];
    saveSettings(s);
    try { await reapplyTransport(); say('Quality changed. Press Render.'); } catch (e) { fail(e); }
  };
  const caustics = $<HTMLInputElement>('caustics');
  caustics.checked = s.caustics;
  caustics.onchange = async () => {
    s.caustics = caustics.checked;
    saveSettings(s);
    try { await reapplyTransport(); } catch (e) { fail(e); }
  };
  const spectral = $<HTMLInputElement>('spectral');
  spectral.checked = s.spectral;
  spectral.onchange = async () => {
    if (spectral.checked && s.env !== 'none') {
      spectral.checked = false;
      say('Spectral needs grey light: choose Plain grey first.', true);
      return;
    }
    s.spectral = spectral.checked;
    saveSettings(s);
    try { await reapplyTransport(); } catch (e) { spectral.checked = false; s.spectral = false; saveSettings(s); fail(e); }
  };
  const denoise = $<HTMLSelectElement>('denoise');
  denoise.value = s.denoise;
  denoise.onchange = async () => {
    s.denoise = denoise.value as Settings['denoise'];
    saveSettings(s);
    try { await reapplyTransport(); } catch (e) { fail(e); }
  };

  // Export
  const exportAs = (name: string, id: string) => ($(id).onclick = async () => {
    if (!glint) return;
    try {
      say('Preparing download…');
      await glint.download(name, { denoised: s.denoise !== 'off' });
      say(`Saved ${name}.`);
    } catch (e) {
      fail(e);
    }
  });
  exportAs('glint-render.png', 'png');
  exportAs('glint-render16.png', 'png16');
  exportAs('glint-render.exr', 'exr');

  // Drag and drop a model
  const drop = $('drop');
  for (const t of ['dragenter', 'dragover']) drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); });
  for (const t of ['dragleave', 'drop']) drop.addEventListener(t, () => drop.classList.remove('over'));
  document.body.addEventListener('dragover', (e) => e.preventDefault());
  document.body.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer?.files.length) void loadFiles(Array.from(e.dataTransfer.files));
  });
}

// ---- command palette and sheets -------------------------------------------------------------

interface Command { label: string; group: string; keys: string; run: () => void }

const click = (selector: string) => () => document.querySelector<HTMLElement>(selector)?.click();
function setSelect(id: string, value: string) {
  return () => {
    const el = $<HTMLSelectElement>(id);
    el.value = value;
    el.dispatchEvent(new Event('change'));
  };
}
function toggleCheck(id: string) {
  return () => {
    const el = $<HTMLInputElement>(id);
    el.checked = !el.checked;
    el.dispatchEvent(new Event('change'));
  };
}
function setNoise(v: number) {
  return () => {
    const el = $<HTMLInputElement>('noise');
    el.value = String(v);
    el.dispatchEvent(new Event('input'));
    setSelect('stopMode', 'noise')();
  };
}

function commands(): Command[] {
  const list: Command[] = [
    { group: 'Render', label: 'Render', keys: 'start go begin', run: () => void startRender() },
    { group: 'Render', label: 'Stop rendering', keys: 'stop cancel halt', run: stopRender },
    { group: 'Render', label: 'Render until very clean (1% noise)', keys: 'noise target clean fine', run: setNoise(1) },
    { group: 'Render', label: 'Render until clean (2% noise)', keys: 'noise target clean', run: setNoise(2) },
    { group: 'Render', label: 'Quick render (4% noise)', keys: 'noise target draft fast', run: setNoise(4) },
    { group: 'Render', label: 'Stop at a fixed number of samples', keys: 'samples stop mode', run: setSelect('stopMode', 'samples') },
    { group: 'Quality', label: 'Quality: full light transport', keys: 'quality full', run: setSelect('quality', 'full') },
    { group: 'Quality', label: 'Quality: preview (2 bounces)', keys: 'quality preview fast', run: setSelect('quality', 'preview') },
    { group: 'Quality', label: 'Toggle glass caustics', keys: 'caustics mnee glass', run: toggleCheck('caustics') },
    { group: 'Quality', label: 'Toggle spectral dispersion', keys: 'spectral dispersion rainbow prism', run: toggleCheck('spectral') },
    { group: 'Quality', label: 'Denoise: off', keys: 'denoise off none', run: setSelect('denoise', 'off') },
    { group: 'Quality', label: 'Denoise: fast', keys: 'denoise fast', run: setSelect('denoise', 'fast') },
    { group: 'Quality', label: 'Denoise: neural (best)', keys: 'denoise neural best ai', run: setSelect('denoise', 'neural') },
    { group: 'Export', label: 'Export PNG', keys: 'export download save png image', run: click('#png') },
    { group: 'Export', label: 'Export 16-bit PNG', keys: 'export download save png 16 bit', run: click('#png16') },
    { group: 'Export', label: 'Export EXR (full light)', keys: 'export download save exr hdr', run: click('#exr') },
    { group: 'Camera', label: 'Take this framing', keys: 'take save snapshot keep frame', run: () => void addTake() },
    { group: 'Camera', label: 'Lens: 24 mm wide', keys: 'lens focal 24 wide', run: () => setLens(24) },
    { group: 'Camera', label: 'Lens: 35 mm', keys: 'lens focal 35', run: () => setLens(35) },
    { group: 'Camera', label: 'Lens: 50 mm', keys: 'lens focal 50 normal', run: () => setLens(50) },
    { group: 'Camera', label: 'Lens: 85 mm portrait', keys: 'lens focal 85 portrait', run: () => setLens(85) },
    { group: 'Camera', label: 'Lens: 100 mm macro', keys: 'lens focal 100 macro', run: () => setLens(100) },
    { group: 'App', label: 'Load your own model…', keys: 'model glb gltf open file upload', run: click('#pickModel') },
    { group: 'App', label: 'Install the app', keys: 'install home screen pwa', run: () => { if (!$('install').hidden) $('install').click(); else say('Install: use your browser menu (iPhone: Share, then Add to Home Screen).'); } },
  ];
  for (const sc of SCENES) list.push({ group: 'Scene', label: `Scene: ${sc.label}`, keys: `scene ${sc.id} load`, run: click(`[data-scene="${sc.id}"]`) });
  for (const en of ENVS) list.push({ group: 'Light', label: `Light: ${en.label}`, keys: `light lighting environment hdr ${en.id}`, run: click(`[data-env="${en.id}"]`) });
  return list;
}

function setupPalette() {
  const root = $('cmdk');
  const input = $<HTMLInputElement>('cmdq');
  const ul = $('cmdlist');
  const all = commands();
  let shown: Command[] = [];
  let sel = 0;
  let opener: HTMLElement | null = null;

  const match = (c: Command, q: string) => {
    const hay = `${c.label} ${c.group} ${c.keys}`.toLowerCase();
    return q.split(/\s+/).filter(Boolean).every((t) => hay.includes(t));
  };
  const draw = () => {
    ul.replaceChildren();
    if (!shown.length) {
      const li = document.createElement('li');
      li.className = 'none';
      li.textContent = 'No command found';
      ul.append(li);
      return;
    }
    shown.forEach((c, i) => {
      const li = document.createElement('li');
      li.setAttribute('role', 'option');
      li.setAttribute('aria-selected', String(i === sel));
      const name = document.createElement('span');
      name.textContent = c.label;
      const group = document.createElement('small');
      group.textContent = c.group;
      li.append(name, group);
      li.onmousemove = () => { if (sel !== i) { sel = i; draw(); } };
      li.onclick = () => run(i);
      ul.append(li);
    });
    ul.children[sel]?.scrollIntoView({ block: 'nearest' });
  };
  const filter = () => {
    const q = input.value.trim().toLowerCase();
    shown = q ? all.filter((c) => match(c, q)) : all;
    sel = 0;
    draw();
  };
  const open = () => {
    opener = document.activeElement as HTMLElement | null;
    root.hidden = false;
    input.value = '';
    filter();
    input.focus();
  };
  const close = () => {
    root.hidden = true;
    opener?.focus?.();
  };
  const run = (i: number) => {
    const c = shown[i];
    if (!c) return;
    close();
    c.run();
  };

  input.oninput = filter;
  input.onkeydown = (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); sel = Math.min(sel + 1, shown.length - 1); draw(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(sel - 1, 0); draw(); }
    else if (e.key === 'Enter') { e.preventDefault(); run(sel); }
    else if (e.key === 'Tab') { e.preventDefault(); }
  };
  root.onclick = (e) => { if (e.target === root) close(); };
  $('palette').onclick = open;
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (root.hidden) open(); else close();
    } else if (e.key === 'Escape' && !root.hidden) {
      close();
    }
  });
  const kbd = document.querySelector('#palette kbd');
  if (kbd && !/mac|iphone|ipad/i.test(navigator.platform || navigator.userAgent)) kbd.textContent = 'Ctrl K';
}

// On narrow screens the two panels are bottom sheets, one open at a time.
function setupSheets() {
  const pairs: [string, string][] = [['toggleA', 'panelA'], ['toggleB', 'panelB']];
  for (const [btn, panel] of pairs) {
    $(btn).onclick = () => {
      const willOpen = !$(panel).classList.contains('open');
      for (const [b, p] of pairs) {
        $(p).classList.toggle('open', p === panel && willOpen);
        $(b).setAttribute('aria-expanded', String(p === panel && willOpen));
      }
    };
  }
}

// ---- install and offline --------------------------------------------------------------------

function setupInstall() {
  const standalone = matchMedia('(display-mode: standalone)').matches || (navigator as Navigator & { standalone?: boolean }).standalone === true;
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent) && !(navigator as Navigator & { MSStream?: unknown }).MSStream;
  if (ios && !standalone) $('ios').hidden = false;
  let deferred: (Event & { prompt: () => Promise<unknown> }) | null = null;
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferred = e as Event & { prompt: () => Promise<unknown> };
    $('install').hidden = false;
  });
  $('install').onclick = async () => {
    if (!deferred) return;
    await deferred.prompt();
    deferred = null;
    $('install').hidden = true;
  };
  window.addEventListener('appinstalled', () => { $('install').hidden = true; $('ios').hidden = true; });
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register(`${BASE}sw.js`).catch(() => {
      /* offline support is optional: the app still works online */
    });
  }
}

// ---- start ---------------------------------------------------------------------------------

async function main() {
  setupInstall();
  setupSheets();
  const support = await checkSupport();
  if (!support.ok) {
    const b = $('banner');
    b.hidden = false;
    b.textContent = support.reason;
    say('This browser cannot run Glint Render (no WebGPU).', true);
    return;
  }
  glint = await Glint.create(canvas, {
    autoStart: false,
    exposure: s.exposure,
    ...transportOptions(),
    onProgress: (p) => {
      pill('pillSamples', `${p.samples} spp`);
      if (p.noise !== undefined) {
        pill('pillNoise', `noise ${p.noise.toFixed(1)}%`, p.noise <= s.noise ? 'ok' : '');
        setFringe(p.noise * 0.9);
      }
    },
    onError: fail,
    onRecovered: () => say('The GPU reset and the render was restored.'),
  });
  window.glint = glint;
  glint.camera.controls(canvas);
  $('caps').textContent = glint.capabilities.split('\n').slice(0, 1).join(' ');
  appliedTransport = JSON.stringify(transportOptions());
  bindControls();
  setupPalette();
  setLens(s.focal);
  await applyEnv();
  await pickScene('blocks');
  setLens(s.focal);
}

main().catch(fail);

declare global {
  interface Window { glint?: Glint }
}

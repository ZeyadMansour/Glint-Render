// Glint Render: the installable app (PWA). Scene and light choice, render until clean, export.
// Uses only the public Glint API; everything runs on the device.
import '@fontsource/space-grotesk/400.css';
import '@fontsource/space-grotesk/500.css';
import '@fontsource/space-grotesk/600.css';
import { Glint, GlintError, checkSupport, kelvinToRgb, type Softbox } from './glint';
import { noiseMap, snapshot, type NoiseSnapshot } from './noise';
import * as library from './library';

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
  /** f-number of the thin lens (0 is a pinhole) and the focal distance in scene units (0 is auto). */
  fstop: number;
  focus: number;
  boxes: BoxSetting[];
  overlay: 'off' | 'noise' | 'exposure';
}

type V3 = [number, number, number];
/** A softbox as the app keeps it: the engine takes the colour as linear RGB, the app as kelvin. */
interface BoxSetting { center: V3; facing: V3; size: number; power: number; kelvin: number }

const DEFAULTS: Settings = {
  env: 'studio', intensity: 1, rotation: 0, elevation: 35, azimuth: 40, focal: 35, stop: 'noise', noise: 2, samples: 256,
  timeLimit: 300000, quality: 'full', caustics: false, spectral: false, denoise: 'off', exposure: 0,
  fstop: 0, focus: 0, boxes: [], overlay: 'off',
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

/**
 * Scene loads run one after another, in the order they were asked for, so the last one asked for
 * is the one that stays (the default scene at startup can no longer finish after a library model).
 */
let sceneTail: Promise<void> = Promise.resolve();
function inOrder(task: () => Promise<void>): Promise<void> {
  const next = sceneTail.then(task);
  sceneTail = next.catch(() => undefined);
  return next;
}
function pickScene(id: string): Promise<void> {
  return inOrder(() => pickSceneNow(id));
}
function loadFiles(files: File[]): Promise<void> {
  return inOrder(() => loadFilesNow(files));
}
function loadLibraryModel(m: library.LibraryModel): Promise<void> {
  return inOrder(() => loadLibraryModelNow(m));
}

async function pickSceneNow(id: string) {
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
    resetObjects();
    await reapplyTransport();
    setFringe(FRINGE.idle);
    glint.camera.orbit(id === 'blocks' ? { yaw: 35, pitch: 22, distance: 4.5 } : {});
    say('Ready. Press Render.');
  } catch (e) {
    fail(e);
  }
}

async function loadFilesNow(files: File[]) {
  if (!glint || !files.length) return;
  say('Loading your model…');
  try {
    await glint.loadScene(files, { environment: 0.8 });
    resetObjects();
    sceneId = '';
    syncButtons();
    await reapplyTransport();
    say(`Loaded ${files[0].name}. Press Render.`);
  } catch (e) {
    fail(e);
  }
}

/** Loads one library model (Poly Haven, CC0) at the largest resolution up to 2k. */
async function loadLibraryModelNow(m: library.LibraryModel) {
  if (!glint) return;
  say(`Loading ${m.name}…`);
  try {
    const choices = await library.gltfChoices(m.slug);
    const pick = choices.find((c) => parseInt(c.resolution, 10) <= 2) ?? choices[choices.length - 1];
    if (!pick) throw new Error(`${m.name} has no glTF download.`);
    const url = await library.gltfBlobUrl(pick);
    try {
      await glint.loadScene(url, { environment: 0.8 });
      resetObjects();
    } finally {
      URL.revokeObjectURL(url);
    }
    sceneId = '';
    syncButtons();
    await reapplyTransport();
    $('libStatus').textContent = library.licenseLine(m);
    say(`Loaded ${m.name}. Press Render.`);
  } catch (e) {
    fail(e);
  }
}

/** Shows the library models that match the search, with their thumbnails. */
function renderLibrary() {
  const list = $('libList');
  const q = $<HTMLInputElement>('libQuery').value.trim().toLowerCase();
  const hits = libraryModels.filter((m) => !q || m.name.toLowerCase().includes(q) || m.categories.some((c) => c.toLowerCase().includes(q))).slice(0, 40);
  list.replaceChildren(
    ...hits.map((m) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'libItem';
      b.setAttribute('role', 'listitem');
      const img = document.createElement('img');
      img.alt = '';
      img.loading = 'lazy';
      img.src = m.thumbnail;
      const name = document.createElement('span');
      name.textContent = m.name;
      b.append(img, name);
      b.onclick = () => void loadLibraryModel(m);
      return b;
    }),
  );
  if (!hits.length) list.textContent = '';
}

let libraryModels: library.LibraryModel[] = [];

async function setupLibrary() {
  $<HTMLInputElement>('libQuery').oninput = () => renderLibrary();
  try {
    libraryModels = await library.listModels();
    $('libStatus').textContent = `${libraryModels.length} free models, CC0. ${library.POLY_HAVEN_CREDIT}.`;
    renderLibrary();
  } catch (e) {
    $('libStatus').textContent = `The library is unavailable offline or blocked (${e instanceof Error ? e.message : e}).`;
  }
}

// ---- scene objects --------------------------------------------------------------------------

/** The object being moved, or -1. Offsets are relative to where the file placed each object. */
let selectedObject = -1;
const objectBase = new Map<number, number[]>();
const objectOffset = new Map<number, [number, number, number]>();

/** Forgets the objects of the previous scene; call after every scene change. */
function resetObjects() {
  objectBase.clear();
  objectOffset.clear();
  objectCurrent.clear();
  undoMoves.length = 0;
  redoMoves.length = 0;
  selectedObject = -1;
  renderObjects();
  updateHistory();
}

function renderObjects() {
  const list = glint ? glint.objects() : [];
  $('objectsBox').hidden = list.length === 0;
  $('objectList').replaceChildren(
    ...list.map((o) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `libItem${o.index === selectedObject ? ' sel' : ''}`;
      b.setAttribute('role', 'option');
      b.setAttribute('aria-selected', String(o.index === selectedObject));
      const name = document.createElement('span');
      name.textContent = o.name;
      b.append(name);
      b.onclick = () => selectObject(o.index);
      return b;
    }),
  );
  const edit = selectedObject >= 0;
  $('objectEdit').hidden = !edit;
  if (!edit) return;
  $('objName').textContent = list[selectedObject]?.name ?? '';
  const off = objectOffset.get(selectedObject) ?? [0, 0, 0];
  (['X', 'Y', 'Z'] as const).forEach((axis, i) => {
    $<HTMLInputElement>(`obj${axis}`).value = String(off[i]);
    $(`obj${axis}Out`).textContent = off[i].toFixed(2);
  });
}

function selectObject(index: number) {
  if (!glint) return;
  try {
    if (!objectBase.has(index)) objectBase.set(index, glint.objectTransform(index));
  } catch (e) {
    fail(e);
    return;
  }
  selectedObject = index;
  renderObjects();
  say('Move it with the sliders, or reset its position.');
}

/** Each object's transform as last applied, so undo knows where a move started. */
const objectCurrent = new Map<number, number[]>();
type MoveEntry = { object: number; before: number[]; after: number[] };
const undoMoves: MoveEntry[] = [];
const redoMoves: MoveEntry[] = [];

/** Puts object `index` at transform `t` and keeps its sliders in step. */
function applyObjectMove(index: number, t: number[]): Promise<void> {
  const base = objectBase.get(index);
  if (!glint || !base) return Promise.resolve();
  objectCurrent.set(index, t);
  objectOffset.set(index, [t[12] - base[12], t[13] - base[13], t[14] - base[14]]);
  if (selectedObject === index) renderObjects();
  updateHistory();
  return glint.moveObject(index, t).catch(fail);
}

/** Keeps the floating Undo and Redo buttons in step with the move history. */
function updateHistory() {
  $<HTMLButtonElement>('undoBtn').disabled = undoMoves.length === 0;
  $<HTMLButtonElement>('redoBtn').disabled = redoMoves.length === 0;
}

/** Moves the selected object to its loaded place plus the slider offsets; other objects stay put. */
function moveSelected() {
  if (!glint || selectedObject < 0) return;
  const base = objectBase.get(selectedObject);
  if (!base) return;
  const [x, y, z] = objectOffset.get(selectedObject) ?? [0, 0, 0];
  const t = [...base];
  t[12] += x;
  t[13] += y;
  t[14] += z;
  const before = objectCurrent.get(selectedObject) ?? base;
  if (before.every((v, i) => v === t[i])) return;
  undoMoves.push({ object: selectedObject, before: [...before], after: t });
  redoMoves.length = 0;
  void applyObjectMove(selectedObject, t);
}

function undoMove() {
  const e = undoMoves.pop();
  if (!e) return say('Nothing to undo.');
  redoMoves.push(e);
  void applyObjectMove(e.object, e.before);
  say('Undid the last move.');
}

function redoMove() {
  const e = redoMoves.pop();
  if (!e) return say('Nothing to redo.');
  undoMoves.push(e);
  void applyObjectMove(e.object, e.after);
  say('Redid the move.');
}

/** An object being dragged: it moves in the plane through the grab point, facing the camera. */
type ObjectDrag = { index: number; pointer: number; eye: V3; normal: V3; grab: V3; base: number[]; frame: number; current?: number[] };
let objectDrag: ObjectDrag | null = null;

/**
 * In select mode, dragging an object moves it (and leaves the camera alone); the move is one
 * undo step, recorded when the drag ends. Capture-phase listeners run before the camera's own,
 * so a grab on an object stops the orbit.
 */
function setupObjectDrag(canvas: HTMLCanvasElement) {
  const dragTo = (e: PointerEvent) => {
    const d = objectDrag;
    if (!d || e.pointerId !== d.pointer) return;
    const b = basis();
    if (!b) return;
    const p = imagePoint(e.clientX, e.clientY);
    const dir = rayThroughImage(p.x, p.y, b);
    const denom = dot3(dir, d.normal);
    if (Math.abs(denom) < 1e-6) return;
    const t = dot3(sub3(d.grab, d.eye), d.normal) / denom;
    if (!(t > 0)) return;
    const hitAt = add3(d.eye, mul3(dir, t));
    const delta = sub3(hitAt, d.grab);
    const next = [...d.base];
    next[12] += delta[0];
    next[13] += delta[1];
    next[14] += delta[2];
    d.current = next;
    if (d.frame) return;
    d.frame = requestAnimationFrame(() => {
      d.frame = 0;
      if (objectDrag === d && d.current) void applyObjectMove(d.index, d.current);
    });
  };
  const endDrag = (e: PointerEvent) => {
    const d = objectDrag;
    if (!d || e.pointerId !== d.pointer) return;
    objectDrag = null;
    if (d.frame) cancelAnimationFrame(d.frame);
    const after = d.current;
    if (after && after.some((v, i) => v !== d.base[i])) {
      applyObjectMove(d.index, after);
      undoMoves.push({ object: d.index, before: [...d.base], after });
      redoMoves.length = 0;
      updateHistory();
      say('Moved the object. Ctrl+Z undoes it.');
    }
    canvas.releasePointerCapture?.(e.pointerId);
  };
  canvas.addEventListener('pointerdown', (e) => {
    if (tapMode !== 'select' || !glint || !e.isPrimary || e.button !== 0) return;
    const b = basis();
    if (!b) return;
    const p = imagePoint(e.clientX, e.clientY);
    if (p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1) return;
    const hit = glint.raycast(b.eye, rayThroughImage(p.x, p.y, b));
    if (!hit || hit.object < 0) return;
    e.stopImmediatePropagation();
    selectObject(hit.object);
    const base = objectCurrent.get(hit.object) ?? objectBase.get(hit.object);
    if (!base) return;
    canvas.setPointerCapture(e.pointerId);
    objectDrag = { index: hit.object, pointer: e.pointerId, eye: b.eye, normal: b.f, grab: hit.point, base: [...base], frame: 0 };
  }, { capture: true });
  canvas.addEventListener('pointermove', (e) => {
    if (!objectDrag) return;
    e.stopImmediatePropagation();
    dragTo(e);
  }, { capture: true });
  canvas.addEventListener('pointerup', (e) => {
    if (!objectDrag) return;
    e.stopImmediatePropagation();
    endDrag(e);
  }, { capture: true });
  canvas.addEventListener('pointercancel', (e) => {
    if (!objectDrag) return;
    e.stopImmediatePropagation();
    endDrag(e);
  }, { capture: true });
}

/** Typing fields keep their own undo; sliders and the page itself use the move history. */
function isTextField(t: EventTarget | null): boolean {
  return t instanceof HTMLTextAreaElement || (t instanceof HTMLInputElement && t.type !== 'range' && t.type !== 'checkbox' && t.type !== 'button');
}

function setupObjects() {
  (['X', 'Y', 'Z'] as const).forEach((axis, i) => {
    const input = $<HTMLInputElement>(`obj${axis}`);
    // Readouts follow the slider while dragging; the move runs when it is released.
    input.oninput = () => {
      $(`obj${axis}Out`).textContent = Number(input.value).toFixed(2);
    };
    input.onchange = () => {
      if (selectedObject < 0) return;
      const off = objectOffset.get(selectedObject) ?? [0, 0, 0];
      off[i] = Number(input.value);
      objectOffset.set(selectedObject, off as [number, number, number]);
      moveSelected();
    };
  });
  $<HTMLButtonElement>('undoBtn').onclick = () => undoMove();
  $<HTMLButtonElement>('redoBtn').onclick = () => redoMove();
  $('objReset').onclick = () => {
    if (selectedObject < 0) return;
    objectOffset.delete(selectedObject);
    renderObjects();
    moveSelected();
  };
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

// ---- depth of field, softboxes, taps and overlays --------------------------------------------

const add3 = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul3 = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: V3): V3 => mul3(a, 1 / Math.hypot(a[0], a[1], a[2]));
const clampRange = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
/** Softbox size from its distance to the subject: a third of the distance, within sensible limits. */
const boxSize = (dist: number) => clampRange(dist * 0.3, 0.2, 4);

type TapMode = 'orbit' | 'focus' | 'paint' | 'place' | 'select';
const TAP_MODES: { id: TapMode; label: string; hint: string }[] = [
  { id: 'orbit', label: 'Orbit', hint: 'Drag to orbit, scroll to zoom.' },
  { id: 'focus', label: 'Tap to focus', hint: 'Tap a surface to focus on it.' },
  { id: 'paint', label: 'Paint highlight', hint: 'Tap a glossy surface: a softbox is placed so its highlight lands there.' },
  { id: 'place', label: 'Place light', hint: 'Tap a surface to put a softbox just in front of it.' },
  { id: 'select', label: 'Select object', hint: 'Tap an object to select it. Drag it to move it, or use the sliders.' },
];
let tapMode: TapMode = 'orbit';
let selectedBox = -1;
let lightsQueue: Promise<void> = Promise.resolve();
let lastSamples = 0;
let heatTimer = 0;
let heatBusy = false;
let heatSnap: NoiseSnapshot | null = null;
let markKey = '';
/** The softbox being dragged, or -1. Marker buttons are not rebuilt during a drag (the release needs its button). */
let dragIndex = -1;

/** The camera as a basis: eye, forward, right and up, and tan(half the vertical field of view). */
interface Basis { eye: V3; target: V3; f: V3; r: V3; u: V3; tanH: number }
function basis(): Basis | null {
  if (!glint) return null;
  const c = glint.camera.get();
  const f = unit(sub3(c.target, c.eye));
  const r = unit(cross3(f, c.up));
  return { eye: c.eye, target: c.target, f, r, u: cross3(r, f), tanH: Math.tan((c.fov * Math.PI) / 360) };
}
const aspect = () => canvas.width / canvas.height;
/** Image coordinates in [0, 1] (top left origin) of a world point, or null behind the eye. */
function projectToImage(p: V3, b: Basis): { x: number; y: number } | null {
  const d = sub3(p, b.eye);
  const z = dot3(d, b.f);
  if (z <= 0) return null;
  const x = dot3(d, b.r) / (z * b.tanH * aspect());
  const y = dot3(d, b.u) / (z * b.tanH);
  return { x: (x + 1) / 2, y: (1 - y) / 2 };
}
/** Unit direction of the camera ray through an image point (same convention as the renderer). */
function rayThroughImage(x: number, y: number, b: Basis): V3 {
  return unit(add3(b.f, add3(mul3(b.r, (2 * x - 1) * aspect() * b.tanH), mul3(b.u, (1 - 2 * y) * b.tanH))));
}
/** The image's drawn box on the page: the canvas letterboxes it (object-fit: contain). */
function drawnRect() {
  const r = canvas.getBoundingClientRect();
  const ia = aspect();
  let w = r.width;
  let h = r.height;
  if (r.width / r.height > ia) w = h * ia;
  else h = w / ia;
  return { left: r.left + (r.width - w) / 2, top: r.top + (r.height - h) / 2, w, h };
}
function imagePoint(clientX: number, clientY: number) {
  const d = drawnRect();
  return { x: (clientX - d.left) / d.w, y: (clientY - d.top) / d.h };
}

// Depth of field: the lens radius is focal length over f-number (the aperture diameter), in scene units.
function applyDof() {
  if (!glint) return;
  const radius = s.fstop > 0 ? s.focal / s.fstop / 2000 : 0;
  glint.setDepthOfField({ radius, focus: s.focus });
  $('focusOut').textContent = s.focus > 0 ? `${s.focus.toFixed(2)} units` : 'auto (the camera target)';
  $<HTMLSelectElement>('fstop').value = String(s.fstop);
}

// Softboxes: the engine is rebuilt with them on each commit, so changes are queued and run in order.
function toSoftbox(b: BoxSetting): Softbox {
  return { center: b.center, facing: b.facing, width: b.size, height: b.size, color: kelvinToRgb(b.kelvin), intensity: b.power };
}
function queueLights() {
  // Save now, so a reload or a test sees the change; the rebuild itself waits its turn.
  saveSettings(s);
  lightsQueue = lightsQueue.then(async () => {
    if (!glint) return;
    await glint.setSoftboxes(s.boxes.map(toSoftbox));
  }).catch(fail);
}
function addBox(b: BoxSetting) {
  s.boxes.push(b);
  selectedBox = s.boxes.length - 1;
  saveSettings(s);
  renderBoxes();
  syncMarks(true);
  queueLights();
}
function removeBox(i: number) {
  s.boxes.splice(i, 1);
  selectedBox = -1;
  saveSettings(s);
  renderBoxes();
  syncMarks(true);
  queueLights();
}
/** A softbox up and to the side of the subject, on the camera's side, aimed at the target. */
function addBoxAtCamera() {
  const b = basis();
  if (!b) return;
  const k = Math.max(0.5, Math.hypot(...sub3(b.target, b.eye)) * 0.5);
  const center = add3(b.target, add3(add3(mul3(b.r, -0.6 * k), mul3(b.u, 0.6 * k)), mul3(b.f, -0.4 * k)));
  addBox({ center, facing: sub3(b.target, center), size: boxSize(k), power: 2, kelvin: 5600 });
  say('Softbox added. Drag its marker on the image to move it.');
}
/** Paint the highlight: put the light where its mirror reflection off this point reaches the eye. */
function paintHighlight(eye: V3, p: V3, normal: V3) {
  const n = unit(normal);
  const v = unit(sub3(eye, p));
  const l = sub3(mul3(n, 2 * dot3(n, v)), v); // L = 2(N·V)N − V
  const d = Math.max(0.5, Math.hypot(...sub3(eye, p)) * 0.6);
  const center = add3(p, mul3(l, d));
  addBox({ center, facing: mul3(l, -1), size: boxSize(d), power: 2.5, kelvin: 5600 });
  say('Highlight painted: the key softbox now reflects this point into the camera.');
}

function renderBoxes() {
  const list = $('boxes');
  list.replaceChildren();
  $('boxHint').hidden = s.boxes.length > 0;
  s.boxes.forEach((box, i) => {
    const row = document.createElement('div');
    row.className = `box-row${i === selectedBox ? ' sel' : ''}`;
    row.onclick = (e) => {
      if ((e.target as HTMLElement).closest('input,button')) return;
      selectedBox = i;
      renderBoxes();
      syncMarks(true);
    };
    const head = document.createElement('div');
    head.className = 'row-head';
    const name = document.createElement('span');
    name.textContent = `Softbox ${i + 1}`;
    const del = document.createElement('button');
    del.type = 'button';
    del.textContent = 'Remove';
    del.onclick = () => removeBox(i);
    head.append(name, del);
    row.append(
      head,
      sliderRow('Size', 0.2, 4, 0.05, box.size, (v) => v.toFixed(2), (v) => (box.size = v)),
      sliderRow('Power', 0, 10, 0.1, box.power, (v) => v.toFixed(1), (v) => (box.power = v)),
      sliderRow('Colour', 2700, 6500, 50, box.kelvin, (v) => `${v} K`, (v) => (box.kelvin = v)),
    );
    list.append(row);
  });
}
function sliderRow(label: string, min: number, max: number, step: number, value: number, fmt: (v: number) => string, set: (v: number) => void): HTMLElement {
  const wrap = document.createElement('label');
  const out = document.createElement('output');
  out.textContent = fmt(value);
  const name = document.createElement('span');
  name.textContent = `${label} `;
  name.append(out);
  const input = document.createElement('input');
  input.type = 'range';
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(value);
  input.oninput = () => {
    const v = Number(input.value);
    set(v);
    out.textContent = fmt(v);
    saveSettings(s);
  };
  input.onchange = () => queueLights();
  wrap.append(name, input);
  return wrap;
}

// Marker overlay: one button per softbox, placed where the light sits in the picture.
function syncMarks(force = false) {
  if (dragIndex >= 0 && !force) return;
  const b = basis();
  const d = drawnRect();
  const key = JSON.stringify([b?.eye, b?.f, b?.tanH, d, canvas.width, canvas.height, s.boxes, selectedBox]);
  if (!force && key === markKey) return;
  markKey = key;
  const layer = $('marks');
  Object.assign(layer.style, { left: `${d.left}px`, top: `${d.top}px`, width: `${d.w}px`, height: `${d.h}px` });
  layer.querySelectorAll('.mark-box').forEach((el) => el.remove());
  if (!b) return;
  s.boxes.forEach((box, i) => {
    const p = projectToImage(box.center, b);
    if (!p) return;
    const m = document.createElement('button');
    m.type = 'button';
    m.className = `mark-box${i === selectedBox ? ' sel' : ''}`;
    m.style.left = `${p.x * 100}%`;
    m.style.top = `${p.y * 100}%`;
    m.dataset.index = String(i);
    m.setAttribute('aria-label', `Softbox ${i + 1}. Drag to move.`);
    m.onpointerdown = (e) => startBoxDrag(i, e);
    layer.append(m);
  });
}
function markLoop() {
  syncMarks();
  requestAnimationFrame(markLoop);
}
// Drag on the plane through the softbox, facing the camera. The light commits on release.
function startBoxDrag(i: number, e: PointerEvent) {
  e.preventDefault();
  e.stopPropagation();
  selectedBox = i;
  dragIndex = i;
  renderBoxes();
  const move = (ev: PointerEvent) => {
    const b = basis();
    if (!b) return;
    const p = imagePoint(ev.clientX, ev.clientY);
    const dir = rayThroughImage(p.x, p.y, b);
    const facing = dot3(dir, b.f);
    if (Math.abs(facing) < 1e-6) return;
    const t = dot3(sub3(s.boxes[i].center, b.eye), b.f) / facing;
    if (t <= 0) return;
    s.boxes[i].center = add3(b.eye, mul3(dir, t));
    // Move the dragged marker in place; the rest of the layer is rebuilt on release.
    const el = document.querySelector<HTMLElement>(`#marks .mark-box[data-index="${i}"]`);
    const q = projectToImage(s.boxes[i].center, b);
    if (el && q) {
      el.style.left = `${q.x * 100}%`;
      el.style.top = `${q.y * 100}%`;
    }
  };
  const up = () => {
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
    window.removeEventListener('pointercancel', up);
    dragIndex = -1;
    renderBoxes();
    syncMarks(true);
    queueLights();
  };
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up);
  window.addEventListener('pointercancel', up);
}

// Taps on the image: what a tap does depends on the tap mode.
function setTapMode(mode: TapMode) {
  tapMode = mode;
  document.querySelectorAll<HTMLElement>('[data-tap]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tap === mode)));
  say(TAP_MODES.find((m) => m.id === mode)?.hint ?? '');
}
function tap(e: PointerEvent) {
  const b = basis();
  if (!b || !glint) return;
  const p = imagePoint(e.clientX, e.clientY);
  if (p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1) return;
  const dir = rayThroughImage(p.x, p.y, b);
  const hit = glint.raycast(b.eye, dir);
  if (!hit) {
    say('Nothing there: tap a surface.', true);
    return;
  }
  if (tapMode === 'focus') {
    // Focus is the depth along the view axis, not the distance along the ray.
    s.focus = Math.round(hit.t * dot3(dir, b.f) * 100) / 100;
    saveSettings(s);
    applyDof();
    say(`Focus set to ${s.focus.toFixed(2)} units.`);
  } else if (tapMode === 'paint') {
    paintHighlight(b.eye, hit.point, hit.normal);
  } else if (tapMode === 'select') {
    if (hit.object < 0) say('That surface is not an editable object.', true);
    else selectObject(hit.object);
  } else if (tapMode === 'place') {
    const n = unit(hit.normal);
    const d = Math.max(0.3, hit.t * 0.5);
    addBox({ center: add3(hit.point, mul3(n, d)), facing: mul3(n, -1), size: boxSize(d), power: 2, kelvin: 5600 });
    say('Light placed in front of the surface.');
  }
}

// Overlays: a noise heatmap from two snapshots of the accumulation, or an exposure check on linear light.
function clearHeat() {
  const c = $<HTMLCanvasElement>('heat');
  c.getContext('2d')?.clearRect(0, 0, c.width, c.height);
  heatSnap = null;
}
function scheduleOverlay(soon = false) {
  if (s.overlay === 'off' || heatTimer) return;
  heatTimer = window.setTimeout(() => {
    heatTimer = 0;
    void updateOverlay().catch(() => undefined);
  }, soon ? 0 : 1200);
}
async function updateOverlay() {
  if (!glint || s.overlay === 'off' || heatBusy) return;
  heatBusy = true;
  try {
    const img = await glint.readImage();
    const heat = $<HTMLCanvasElement>('heat');
    const g = heat.getContext('2d');
    if (!g) return;
    if (s.overlay === 'exposure') {
      heat.width = img.width;
      heat.height = img.height;
      const out = g.createImageData(img.width, img.height);
      const gain = 2 ** s.exposure;
      for (let i = 0, p = 0; i < img.data.length; i += 3, p += 4) {
        const l = gain * (0.2126 * img.data[i] + 0.7152 * img.data[i + 1] + 0.0722 * img.data[i + 2]);
        const c = l >= 4 ? [255, 60, 60] : l >= 1.5 ? [255, 214, 60] : l < 0.01 ? [70, 150, 255] : null;
        if (!c) continue;
        out.data.set([c[0], c[1], c[2], 190], p);
      }
      g.putImageData(out, 0, 0);
      return;
    }
    if (lastSamples < 1) return;
    const cur = snapshot(img, lastSamples);
    if (!heatSnap || cur.samples < heatSnap.samples) {
      heatSnap = cur; // first look, or the accumulation restarted
      return;
    }
    if (cur.samples < heatSnap.samples * 2) return; // compare once the sample count has doubled
    const map = noiseMap(heatSnap, cur, { exposure: 2 ** s.exposure, toneMap: 'aces' });
    heatSnap = cur;
    if (!map) return;
    heat.width = map.width;
    heat.height = map.height;
    const out = g.createImageData(map.width, map.height);
    for (let c = 0; c < map.percent.length; c++) {
      const v = map.percent[c];
      const col = v >= 6 ? [255, 60, 60] : v >= 3 ? [255, 150, 50] : v >= 1 ? [255, 214, 60] : null;
      if (col) out.data.set([col[0], col[1], col[2], 170], c * 4);
    }
    g.putImageData(out, 0, 0);
  } finally {
    heatBusy = false;
  }
}
function setOverlay(mode: Settings['overlay']) {
  s.overlay = mode;
  saveSettings(s);
  $<HTMLSelectElement>('overlay').value = mode;
  if (mode === 'off') clearHeat();
  else scheduleOverlay(true);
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
  void setupLibrary();
  setupObjects();
  // Test hook: the engine, so the browser test can read an object's transform.
  (window as unknown as { glintApp: unknown }).glintApp = {
    get engine() { return glint; },
    /** The object under a client point, or -1: lets the browser test aim a drag. */
    pick(clientX: number, clientY: number): number {
      const b = basis();
      if (!b || !glint) return -1;
      const p = imagePoint(clientX, clientY);
      if (p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1) return -1;
      return glint.raycast(b.eye, rayThroughImage(p.x, p.y, b))?.object ?? -1;
    },
  };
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

  // Lens: depth of field, focus and what a tap does
  const fstop = $<HTMLSelectElement>('fstop');
  fstop.value = String(s.fstop);
  fstop.onchange = () => {
    s.fstop = Number(fstop.value);
    saveSettings(s);
    applyDof();
  };
  const tapModes = $('tapModes');
  for (const m of TAP_MODES) {
    const b = document.createElement('button');
    b.textContent = m.label;
    b.dataset.tap = m.id;
    b.onclick = () => setTapMode(m.id);
    tapModes.append(b);
  }
  setTapMode('orbit');
  const canvasTap = { x: 0, y: 0, on: false };
  canvas.addEventListener('pointerdown', (e) => {
    canvasTap.x = e.clientX;
    canvasTap.y = e.clientY;
    canvasTap.on = true;
  });
  canvas.addEventListener('pointerup', (e) => {
    if (!canvasTap.on || tapMode === 'orbit' || Math.hypot(e.clientX - canvasTap.x, e.clientY - canvasTap.y) > 6) return;
    canvasTap.on = false;
    try {
      tap(e);
    } catch (err) {
      fail(err);
    }
  });
  setupObjectDrag(canvas);
  $('addBox').onclick = addBoxAtCamera;

  // Overlay
  const overlay = $<HTMLSelectElement>('overlay');
  overlay.value = s.overlay;
  overlay.onchange = () => setOverlay(overlay.value as Settings['overlay']);
  window.addEventListener('resize', () => syncMarks(true));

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
    { group: 'Lens', label: 'Depth of field: off (everything sharp)', keys: 'depth field dof off pinhole sharp', run: () => { s.fstop = 0; saveSettings(s); applyDof(); } },
    { group: 'Lens', label: 'Depth of field: f/2.8', keys: 'depth field dof blur bokeh f2.8', run: () => { s.fstop = 2.8; saveSettings(s); applyDof(); } },
    { group: 'Lens', label: 'Depth of field: f/1.4 (shallow)', keys: 'depth field dof blur bokeh shallow f1.4', run: () => { s.fstop = 1.4; saveSettings(s); applyDof(); } },
    { group: 'Lens', label: 'Focus: auto (camera target)', keys: 'focus auto target reset', run: () => { s.focus = 0; saveSettings(s); applyDof(); } },
    { group: 'Lens', label: 'Tap to focus', keys: 'tap focus pick autofocus', run: () => setTapMode('focus') },
    { group: 'Lens', label: 'Tap to paint a highlight', keys: 'tap paint highlight specular reflection', run: () => setTapMode('paint') },
    { group: 'Lens', label: 'Tap to place a light', keys: 'tap place light softbox', run: () => setTapMode('place') },
    { group: 'Lens', label: 'Tap to orbit (default)', keys: 'tap orbit drag camera', run: () => setTapMode('orbit') },
    { group: 'Scene', label: 'Tap to select an object', keys: 'select object move pick model', run: () => setTapMode('select') },
    { group: 'Scene', label: 'Undo last object move', keys: 'undo move object revert ctrl z', run: undoMove },
    { group: 'Scene', label: 'Redo object move', keys: 'redo move object ctrl y', run: redoMove },
    { group: 'Light', label: 'Add a softbox', keys: 'softbox light add key fill area', run: addBoxAtCamera },
    { group: 'Light', label: 'Remove all softboxes', keys: 'softbox light remove clear', run: () => { s.boxes = []; selectedBox = -1; saveSettings(s); renderBoxes(); syncMarks(true); queueLights(); } },
    { group: 'Render', label: 'Overlay: noise heatmap', keys: 'overlay noise heatmap grain', run: () => setOverlay('noise') },
    { group: 'Render', label: 'Overlay: exposure check', keys: 'overlay exposure clipping crushed zebra', run: () => setOverlay('exposure') },
    { group: 'Render', label: 'Overlay: off', keys: 'overlay off hide', run: () => setOverlay('off') },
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
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z' && !isTextField(e.target)) {
      e.preventDefault();
      if (e.shiftKey) redoMove(); else undoMove();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y' && !isTextField(e.target)) {
      e.preventDefault();
      redoMove();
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
      lastSamples = p.samples;
      if (p.noise !== undefined) {
        pill('pillNoise', `noise ${p.noise.toFixed(1)}%`, p.noise <= s.noise ? 'ok' : '');
        setFringe(p.noise * 0.9);
      }
      scheduleOverlay();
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
  applyDof();
  renderBoxes();
  if (s.boxes.length) queueLights();
  await applyEnv();
  await pickScene('blocks');
  setLens(s.focal);
  markLoop();
}

main().catch(fail);

declare global {
  interface Window { glint?: Glint }
}

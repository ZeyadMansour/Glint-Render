// Browser test of the object move controls in the app: loads a Poly Haven model, selects its
// first object, moves it with the X slider, and resets it. Run after `npm run build`:
//   node app-objects-test.mjs
// It serves web/dist and drives app.html in headless Chromium with WebGPU (software on CI).
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { createRequire } from 'node:module';

const { chromium } = await import('playwright').catch(() => createRequire(import.meta.url)('playwright'));

const DIST = new URL('./dist/', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.css': 'text/css', '.gltf': 'model/gltf+json', '.glb': 'model/gltf-binary', '.bin': 'application/octet-stream' };

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
  try {
    const file = join(DIST, path === '/' ? 'index.html' : path);
    res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' });
    res.end(await readFile(file));
  } catch {
    res.writeHead(404).end();
  }
}).listen(0);
const url = `http://127.0.0.1:${server.address().port}/`;

const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUService', '--use-angle=vulkan', '--enable-unsafe-swiftshader', '--disable-gpu-watchdog', '--ignore-gpu-blocklist'],
});
const results = [];
const check = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`);
};
let failed = false;
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`  [pageerror] ${e.message}`));
  await page.goto(url + 'app.html', { waitUntil: 'domcontentloaded', timeout: 120000 });
  await page.waitForFunction(() => document.querySelectorAll('#libList .libItem').length > 0, null, { timeout: 120000 });
  // The default scene loads first; wait until it is ready so the library load is not queued behind it.
  await page.waitForFunction(() => document.getElementById('status')?.textContent?.startsWith('Ready'), null, { timeout: 1200000 });
  // Load a model from the library so it has editable objects.
  await page.fill('#libQuery', 'arm chair');
  await page.locator('#libList .libItem').first().click({ force: true });
  await page.waitForFunction(() => document.getElementById('status')?.textContent?.startsWith('Loaded'), null, { timeout: 1200000 });
  check('a library model loads', true);

  const shown = await page.isVisible('#objectsBox');
  check('the object list appears', shown);
  const names = await page.locator('#objectList .libItem').allTextContents();
  check('the model has objects', names.length > 0, names.slice(0, 3).join(', '));

  await page.locator('#objectList .libItem').first().click({ force: true });
  check('selecting an object shows its sliders', await page.isVisible('#objectEdit'));

  const base = await page.evaluate(() => window.glintApp.engine.objectTransform(0)[12]);
  await page.evaluate(() => {
    const x = document.getElementById('objX');
    x.value = '0.5';
    x.dispatchEvent(new Event('input'));
    x.dispatchEvent(new Event('change'));
  });
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - (b + 0.5)) < 1e-3, base, { timeout: 1200000 });
  check('moving the X slider moves the object', true, `x ${base.toFixed(3)} to ${(base + 0.5).toFixed(3)}`);

  // Ctrl+Z puts the move back; Ctrl+Shift+Z brings it again.
  await page.locator('body').click({ position: { x: 5, y: 5 }, force: true });
  await page.keyboard.press('Control+z');
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - b) < 1e-3, base, { timeout: 1200000 });
  check('undo puts the move back', true);
  await page.keyboard.press('Control+Shift+z');
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - (b + 0.5)) < 1e-3, base, { timeout: 1200000 });
  check('redo brings the move back', true);
  // The floating buttons under the header do the same, and disable when there is no history.
  check('the floating undo and redo buttons show', (await page.isVisible('#undoBtn')) && (await page.isVisible('#redoBtn')));
  check('undo is enabled after a move', await page.isEnabled('#undoBtn'));
  await page.click('#undoBtn');
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - b) < 1e-3, base, { timeout: 1200000 });
  check('the undo button puts the move back', await page.isDisabled('#undoBtn'));
  await page.click('#redoBtn');
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - (b + 0.5)) < 1e-3, base, { timeout: 1200000 });
  check('the redo button brings the move back', await page.isDisabled('#redoBtn'));
  // Dragging the object on the canvas moves it in the screen plane and leaves the camera alone.
  await page.click('[data-tap="select"]');
  const aim = await page.evaluate(() => {
    const r = document.getElementById('view').getBoundingClientRect();
    for (let j = 1; j < 20; j++) for (let i = 1; i < 20; i++) {
      const x = r.left + (r.width * i) / 20, y = r.top + (r.height * j) / 20;
      if (window.glintApp.pick(x, y) === 0) return { x, y };
    }
    return null;
  });
  if (!aim) throw new Error('no point on the canvas hits the object');
  const eyeBefore = await page.evaluate(() => window.glintApp.engine.camera.get().eye.join(','));
  const x0 = await page.evaluate(() => window.glintApp.engine.objectTransform(0)[12]);
  await page.mouse.move(aim.x, aim.y);
  await page.mouse.down();
  for (let k = 1; k <= 8; k++) await page.mouse.move(aim.x + k * 6, aim.y, { steps: 1 });
  await page.mouse.up();
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - b) > 1e-3, x0, { timeout: 1200000 });
  const x1 = await page.evaluate(() => window.glintApp.engine.objectTransform(0)[12]);
  const eyeAfter = await page.evaluate(() => window.glintApp.engine.camera.get().eye.join(','));
  check('dragging an object on the canvas moves it', x1 !== x0, `x ${x0.toFixed(3)} to ${x1.toFixed(3)}`);
  check('the camera stays put while an object is dragged', eyeBefore === eyeAfter);
  await page.click('#undoBtn');
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - b) < 1e-3, x0, { timeout: 1200000 });
  check('undo puts the dragged object back', true);
  const info = await page.evaluate(() => {
    const b = document.getElementById('objReset');
    const r = b.getBoundingClientRect();
    return { w: r.width, h: r.height, display: getComputedStyle(b).display, editHidden: document.getElementById('objectEdit').hidden, parentDisplay: getComputedStyle(b.parentElement).display };
  });
  console.log('  [reset button]', JSON.stringify(info));
  // A DOM click runs the same handler as a pointer click.
  await page.evaluate(() => document.getElementById('objReset').click());
  await page.waitForFunction((b) => Math.abs(window.glintApp.engine.objectTransform(0)[12] - b) < 1e-3, base, { timeout: 1200000 });
  check('reset puts the object back where the file placed it', true);
} catch (e) {
  check('object controls work', false, String(e.message ?? e).split('\n')[0]);
} finally {
  await browser.close();
  server.close();
}
failed = results.some((ok) => !ok);
console.log(`${results.filter(Boolean).length}/${results.length} checks passed`);
process.exit(failed ? 1 : 0);

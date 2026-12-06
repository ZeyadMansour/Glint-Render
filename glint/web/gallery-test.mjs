// Drives gallery.html in headless Chromium: scene buttons, controls, export, drop of a .gltf
// with its .bin, and the error banner path. Usage: npm run build && node gallery-test.mjs [shot.png]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { createRequire } from 'node:module';

const { chromium } = await import('playwright').catch(() => createRequire(import.meta.url)('playwright'));
const DIST = new URL('./dist/', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary' };
const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
  try { const f = join(DIST, path); const b = await readFile(f); res.writeHead(200, { 'content-type': TYPES[extname(f)] ?? 'application/octet-stream' }); res.end(b); }
  catch { res.writeHead(404).end(); }
}).listen(0);
const url = `http://127.0.0.1:${server.address().port}/gallery.html`;
const args = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUService', '--use-angle=vulkan', '--enable-unsafe-swiftshader', '--disable-gpu-watchdog', '--ignore-gpu-blocklist'];
let failed = false;
const check = (ok, msg) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failed = true; };
const browser = await chromium.launch({ args });
try {
  const page = await browser.newPage({ viewport: { width: 1100, height: 800 } });
  const errs = [];
  page.on('pageerror', (e) => errs.push(e.message));
  await page.goto(url);
  // Software rendering keeps the main thread busy, so Playwright's "wait until stable" starves:
  // fire the controls from inside the page instead.
  const click = (sel, text) => page.evaluate(([sel, text]) => {
    const els = [...document.querySelectorAll(sel)];
    (text ? els.find((e) => e.textContent === text) : els[0]).click();
  }, [sel, text]);
  const spp = (n) => page.waitForFunction((n) => window.gallery && window.gallery.samples >= n, n, { timeout: 240000 });
  await spp(4);
  check(true, 'gallery starts on Blocks and accumulates');
  const dl = page.waitForEvent('download', { timeout: 180000 });
  await click('#png');
  const d = await dl;
  check(d.suggestedFilename() === 'glint.png', `PNG downloads as ${d.suggestedFilename()}`);
  await click('#scenes button', 'Cornell box'); await spp(2);
  check(await page.evaluate(() => window.gallery.camera.get().eye[2] > 1), 'Cornell box scene loads');
  await page.evaluate(() => { const e = document.getElementById('exposure'); e.value = '1'; e.dispatchEvent(new Event('input')); });
  check(await page.evaluate(() => window.gallery.displaySettings.exposure === 1), 'exposure slider applies');
  await page.evaluate(() => { const e = document.getElementById('caustics'); e.value = 'mnee'; e.dispatchEvent(new Event('change')); }); await page.waitForFunction(() => window.gallery.samples >= 1, null, { timeout: 240000 });
  check(true, 'caustics select rebuilds the renderer and keeps rendering');
  // Drop a .gltf together with its .bin.
  await page.evaluate(async () => {
    const [j, b] = await Promise.all([fetch('/models/blocks.gltf').then((r) => r.blob()), fetch('/models/blocks.bin').then((r) => r.blob())]);
    const dt = new DataTransfer();
    dt.items.add(new File([j], 'blocks.gltf')); dt.items.add(new File([b], 'blocks.bin'));
    document.body.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  });
  await spp(2);
  check(true, 'dropped .gltf + .bin renders');
  // Dropping only the .gltf reports the missing resource.
  await page.evaluate(async () => {
    const j = await fetch('/models/blocks.gltf').then((r) => r.blob());
    const dt = new DataTransfer(); dt.items.add(new File([j], 'blocks.gltf'));
    document.body.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  });
  await page.waitForFunction(() => document.getElementById('status').className === 'err', null, { timeout: 150000 });
  const msg = await page.textContent('#status');
  check(/scene-load/.test(msg) && /blocks\.bin/.test(msg), `missing .bin gives a readable error: ${msg}`);
  await page.evaluate(() => window.gallery.stop()); // free the main thread for the screenshot
  const shot = process.argv[2]; if (shot) await page.screenshot({ path: shot, timeout: 120000 }).catch((e) => console.log('note: screenshot skipped:', e.message.split('\n')[0]));
  check(errs.length === 0, `no uncaught page errors ${errs.join('; ')}`);
  // No WebGPU: banner shows the reason.
  const p2 = await browser.newPage();
  await p2.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true }));
  await p2.goto(url);
  await p2.waitForFunction(() => !document.getElementById('banner').hidden, null, { timeout: 120000 });
  check(/WebGPU is not available/.test(await p2.textContent('#banner')), 'unsupported browser shows the reason in a banner');
} catch (e) { check(false, e.message); } finally { await browser.close(); server.close(); }
process.exit(failed ? 1 : 0);

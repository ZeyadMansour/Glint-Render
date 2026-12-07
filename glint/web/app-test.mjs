// Browser test of the Glint Render app (app.html): install metadata, the service worker, the
// default render, lights, the render-until-clean stop, the export downloads and error handling.
// Serves web/dist and drives the page like a visitor. Usage: npm run build && node app-test.mjs
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { createRequire } from 'node:module';

const { chromium } = await import('playwright').catch(() => createRequire(import.meta.url)('playwright'));

const DIST = new URL('./dist/', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.css': 'text/css', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.hdr': 'application/octet-stream', '.glb': 'model/gltf-binary', '.png': 'image/png' };

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
  try {
    const file = join(DIST, path === '/' ? 'app.html' : path);
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
}).listen(0);
const url = `http://127.0.0.1:${server.address().port}/app.html`;

const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUService', '--use-angle=vulkan', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
let failed = false;
const check = (ok, msg) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failed = true; };

try {
  const context = await browser.newContext({ viewport: { width: 1100, height: 900 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

  await page.goto(url);
  const manifest = await page.evaluate(async () => (await fetch('/manifest.webmanifest')).json());
  check(manifest.display === 'standalone' && manifest.icons.some((i) => i.sizes === '512x512'), 'manifest is installable (standalone, 512px icon)');
  check(await page.evaluate(() => !!document.querySelector('link[rel="apple-touch-icon"]')), 'apple touch icon linked for iPhone');

  // Default scene and light render, then reach the noise target.
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Ready'), null, { timeout: 900000 });
  check(true, 'app starts and loads the default scene');

  // Render until clean: a loose target so the test stays short on the software GPU.
  await page.evaluate(() => {
    const n = document.getElementById('noise');
    n.value = '8';
    n.dispatchEvent(new Event('input'));
    n.dispatchEvent(new Event('change'));
    document.getElementById('start').click();
  });
  await page.waitForFunction(() => /Clean|Done|Time limit/.test(document.getElementById('status').textContent), null, { timeout: 600000 });
  const done = await page.evaluate(() => document.getElementById('status').textContent);
  check(/Clean/.test(done), `render stops at the noise target: "${done}"`);
  const pillNoise = await page.evaluate(() => document.getElementById('pillNoise').textContent);
  check(/noise \d/.test(pillNoise), `noise pill shows an estimate (${pillNoise})`);

  // The g's fringe closes when the frame is clean (0.4px) and is wide while idle or noisy.
  const fringe = await page.evaluate(() => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--fringe')));
  check(fringe < 1, `fringe closed on a clean frame (${fringe}px)`);

  // Command palette: Ctrl+K opens it, typing filters, Enter runs, Escape closes.
  await page.keyboard.press('Control+k');
  check(await page.evaluate(() => !document.getElementById('cmdk').hidden), 'Ctrl+K opens the command palette');
  await page.keyboard.type('very clean');
  const hits = await page.evaluate(() => [...document.querySelectorAll('#cmdlist li')].map((li) => li.textContent));
  check(hits.length === 1 && /1% noise/.test(hits[0]), `palette filters to one command (${hits.length})`);
  await page.keyboard.press('Enter');
  check(await page.evaluate(() => document.getElementById('cmdk').hidden && document.getElementById('noise').value === '1' && document.getElementById('noiseOut').textContent === '1%'), 'palette command sets the noise target to 1%');
  await page.keyboard.press('Control+k');
  await page.keyboard.press('Escape');
  check(await page.evaluate(() => document.getElementById('cmdk').hidden), 'Escape closes the palette');

  // Light switching: sky has its own sun control; plain grey hides the map controls.
  await page.evaluate(() => document.querySelector('[data-env="sky"]').click());
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Light: sky'), null, { timeout: 900000 });
  check(await page.evaluate(() => !document.getElementById('skyRow').hidden), 'sky shows the sun height control');
  await page.evaluate(() => document.querySelector('[data-env="none"]').click());
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Light: plain'), null, { timeout: 900000 });
  check(await page.evaluate(() => document.getElementById('skyRow').hidden), 'plain grey light hides the sun control');

  // Lens: 50 mm is a 39.6 degree field of view on a 36 mm sensor.
  await page.evaluate(() => document.querySelector('[data-lens="50"]').click());
  const fov = await page.evaluate(() => window.glint.camera.get().fov);
  check(Math.abs(fov - 39.6) < 0.2, `50 mm lens sets a 39.6 degree field of view (${fov.toFixed(1)})`);

  // Sun dome: dragging to the rim moves the sun towards the horizon.
  await page.evaluate(() => document.querySelector('[data-env="sky"]').click());
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Light: sky'), null, { timeout: 900000 });
  const dome = await page.locator('#dome').boundingBox();
  const cx = dome.x + dome.width / 2, cy = dome.y + dome.height / 2;
  const before = await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).elevation);
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + dome.width * 0.45, cy, { steps: 4 });
  await page.mouse.up();
  const after = await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).elevation);
  check(after < before && after <= 15, `dragging the sun to the rim lowers it toward the horizon (${before}° to ${after}°)`);

  // Takes: save the framing, come back to it through the filmstrip, and see the wipe.
  await page.evaluate(() => document.querySelector('[data-env="studio"]').click());
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Light: studio'), null, { timeout: 900000 });
  // Changing the light or lens restarts the render, so render a loose frame before taking it.
  await page.evaluate(() => {
    const n = document.getElementById('noise');
    n.value = '8';
    n.dispatchEvent(new Event('input'));
    document.getElementById('start').click();
  });
  await page.waitForFunction(() => /Clean|Done|Time limit/.test(document.getElementById('status').textContent), null, { timeout: 900000 });
  await page.evaluate(() => document.getElementById('addTake').click());
  await page.waitForFunction(() => document.querySelectorAll('#takes .take').length === 1, null, { timeout: 900000 }).catch(async (e) => {
    console.log('  take status:', await page.evaluate(() => document.getElementById('status').textContent));
    throw e;
  });
  check(true, 'a take is saved to the filmstrip');
  await page.evaluate(() => document.querySelector('[data-env="none"]').click());
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Light: plain'), null, { timeout: 900000 });
  await page.evaluate(() => document.querySelector('#takes .take').click());
  await page.waitForFunction(() => document.getElementById('status').textContent.includes('Back at take'), null, { timeout: 900000 }).catch(async (e) => {
    console.log('  restore status:', await page.evaluate(() => document.getElementById('status').textContent));
    throw e;
  });
  check(await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).env === 'studio'), 'clicking a take restores its light');
  check(await page.evaluate(() => !document.getElementById('wipe').hidden && !document.getElementById('wipeRow').hidden), 'the take shows against the live frame with a wipe');

  // Depth of field: pick an f-number, then tap the image to focus on what is under the finger.
  await page.evaluate(() => { const f = document.getElementById('fstop'); f.value = '2.8'; f.dispatchEvent(new Event('change')); });
  check(await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).fstop === 2.8), 'depth of field f/2.8 is remembered');
  await page.evaluate(() => document.querySelector('[data-tap="focus"]').click());
  const cv = await page.locator('#view').boundingBox();
  await page.mouse.click(cv.x + cv.width / 2, cv.y + cv.height / 2);
  await page.waitForFunction(() => /Focus set|Nothing there/.test(document.getElementById('status').textContent), null, { timeout: 900000 });
  const focus = await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).focus);
  check(focus > 0 && /units/.test(await page.evaluate(() => document.getElementById('focusOut').textContent)), `tap to focus sets the focal distance (${focus})`);

  // Paint the highlight: tapping a surface places a softbox whose reflection lands on it.
  await page.evaluate(() => document.querySelector('[data-tap="paint"]').click());
  await page.mouse.click(cv.x + cv.width / 2, cv.y + cv.height / 2);
  await page.waitForFunction(() => /Highlight painted|Nothing there/.test(document.getElementById('status').textContent), null, { timeout: 900000 });
  const boxes = await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).boxes.length);
  check(boxes === 1, `paint highlight adds one softbox (${boxes})`);
  await page.evaluate(() => document.querySelector('[data-tap="orbit"]').click());
  check(await page.evaluate(() => document.querySelectorAll('#boxes .box-row').length === 1 && document.querySelectorAll('.mark-box').length === 1), 'the softbox is listed and marked on the image');

  // Drag a softbox marker: the light moves, and its centre is saved on release. A painted light can
  // sit outside the frame, so use one added at the camera, which is always in view.
  await page.evaluate(() => document.getElementById('addBox').click());
  await page.waitForFunction(() => document.querySelectorAll('.mark-box[data-index="1"]').length === 1, null, { timeout: 60000 });
  const boxBefore = await page.evaluate(() => JSON.parse(localStorage.getItem('glint-render')).boxes[1].center);
  const mk = await page.locator('.mark-box[data-index="1"]').boundingBox();
  await page.mouse.move(mk.x + mk.width / 2, mk.y + mk.height / 2);
  await page.mouse.down();
  await page.mouse.move(mk.x + mk.width / 2 + 40, mk.y + mk.height / 2 + 10, { steps: 4 });
  await page.mouse.up();
  // The release saves the new position; allow for the renderer being busy with the last rebuild.
  const moved = await page.waitForFunction((b) => JSON.parse(localStorage.getItem('glint-render')).boxes[1].center.some((v, i) => Math.abs(v - b[i]) > 1e-3), boxBefore, { timeout: 60000 }).then(() => true, () => false);
  if (!moved) console.log('  under the marker:', await page.evaluate(([x, y]) => { const e = document.elementFromPoint(x, y); return e ? `${e.tagName}#${e.id}.${e.className}` : 'none'; }, [mk.x + mk.width / 2, mk.y + mk.height / 2]));
  check(moved, 'dragging the softbox marker moves the light');

  // Overlay: the exposure check paints a colour map of the frame.
  await page.evaluate(() => { const o = document.getElementById('overlay'); o.value = 'exposure'; o.dispatchEvent(new Event('change')); });
  await page.waitForFunction(() => document.getElementById('heat').width > 1, null, { timeout: 900000 });
  check(true, 'exposure overlay draws over the frame');
  await page.evaluate(() => { const o = document.getElementById('overlay'); o.value = 'off'; o.dispatchEvent(new Event('change')); });

  // Remove the softbox again.
  await page.evaluate(() => document.querySelectorAll('#boxes .box-row button')[1].click());
  check(await page.evaluate(() => document.querySelectorAll('#boxes .box-row').length === 1), 'a softbox can be removed');

  // Exports download files.
  for (const [id, name] of [['png', 'glint-render.png'], ['exr', 'glint-render.exr']]) {
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 900000 }),
      page.evaluate((i) => document.getElementById(i).click(), id),
    ]);
    check(download.suggestedFilename() === name, `${id} export downloads ${name}`);
  }

  // Saved settings survive a reload.
  await page.evaluate(() => { localStorage.setItem('glint-render', JSON.stringify({ ...JSON.parse(localStorage.getItem('glint-render') ?? '{}'), exposure: 1 })); });
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 120000 });
  // The controls are wired once the engine is up (the 'caps' line is filled just before that).
  await page.waitForFunction(() => document.getElementById('caps').textContent.length > 0, null, { timeout: 900000 });
  check(await page.evaluate(() => document.getElementById('exposure').value === '1'), 'settings are remembered on this device');

  // Offline: after a visit the service worker serves the app shell.
  await page.waitForFunction(() => navigator.serviceWorker.ready.then(() => true), null, { timeout: 60000 }).catch(() => {});
  const swActive = await page.evaluate(async () => !!(await navigator.serviceWorker.ready).active);
  check(swActive, 'service worker is active');
  await context.setOffline(true);
  const offlineOk = await page.evaluate(async () => (await fetch('/app.html', { cache: 'no-store' })).ok).catch(() => false);
  check(offlineOk, 'app shell loads offline');
  // Open the app offline the way the home-screen icon does (start_url '/').
  // Only the document matters here; the engine starting up is slow on the software GPU.
  await page.goto(url.replace('/app.html', '/'), { waitUntil: 'domcontentloaded', timeout: 120000 }).catch(() => {});
  check((await page.title()) === 'Glint Render', `app opens offline from the home-screen URL (title "${await page.title()}")`);
  await context.setOffline(false);

  check(errors.length === 0, `no page errors (${errors.length})${errors.length ? `: ${errors.slice(0, 3).join(' | ')}` : ''}`);
} catch (e) {
  check(false, e.message);
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);

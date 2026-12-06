// Browser smoke test: serves web/dist, opens it in headless Chromium with
// WebGPU enabled, and asserts that
//   1. the GPU hash self-test is bit-exact with the CPU reference,
//   2. the progressive render accumulates the Cornell box (checked by reading
//      back the accumulation buffer: headless Chromium + SwiftShader does not
//      composite WebGPU canvases, so canvas pixels read as 0 even for a plain
//      clear — see docs/web.md),
//   3. a simulated device loss is recovered from automatically.
// Usage: npm run build && node smoke-test.mjs [--screenshot out.png]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { createRequire } from 'node:module';

// Prefer a local devDependency; fall back to a global install (NODE_PATH).
const { chromium } = await import('playwright').catch(() => createRequire(import.meta.url)('playwright'));

const DIST = new URL('./dist/', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.css': 'text/css' };

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
  try {
    const file = join(DIST, path === '/' ? 'index.html' : path);
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
}).listen(0);
const url = `http://127.0.0.1:${server.address().port}/`;

const browser = await chromium.launch({
  args: [
    '--enable-unsafe-webgpu',
    '--enable-features=Vulkan,WebGPUService',
    '--use-angle=vulkan',
    '--enable-unsafe-swiftshader', '--disable-gpu-watchdog',
    '--ignore-gpu-blocklist',
  ],
});
let failed = false;
const check = (ok, msg) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failed = true; };
try {
  const page = await browser.newPage({ viewport: { width: 1100, height: 1000 } });
  page.on('console', (m) => console.log(`  [console.${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => console.log(`  [pageerror] ${e.message}`));
  page.on('crash', () => console.log('  [page crashed]'));
  await page.goto(url);
  const hasGpu = await page.evaluate(() => 'gpu' in navigator && navigator.gpu.requestAdapter().then((a) => !!a));
  check(hasGpu, 'navigator.gpu adapter available');
  const r = await page.evaluate(() => window.glintSmoke);
  console.log(r.capabilities ?? r.error);
  check(r.passed === true && r.mismatches === 0, `GPU hash self-test bit-exact (mismatches=${r.mismatches})`);

  // Log progress while waiting, so a CI failure shows "slow" versus "stalled".
  const ticker = setInterval(() => page.evaluate(() => document.getElementById('status').textContent).then((t) => console.log(`  [status] ${t}`), () => {}), 20000);
  try {
    await page.waitForFunction(() => parseInt(document.getElementById('status').textContent) >= 8, null, { timeout: 240000 });
  } finally {
    clearInterval(ticker);
  }
  // Cornell box probes: mean linear RGB over regions (single pixels are too
  // noisy at a few spp without next-event estimation).
  const probe = () => page.evaluate(async () => {
    const c = document.getElementById('view');
    const r = (fx, fy, fw, fh) => window.glint.readRegionMean(
      Math.floor(c.width * fx), Math.floor(c.height * fy), Math.floor(c.width * fw), Math.floor(c.height * fh));
    return {
      red: await r(0.04, 0.25, 0.1, 0.5),
      green: await r(0.86, 0.25, 0.1, 0.5),
      light: await r(0.45, 0.13, 0.1, 0.02),
      samples: window.glint.samples,
    };
  });
  const px = await probe();
  const f = (v) => v.map((x) => x.toFixed(3));
  check(px.samples >= 8, `accumulated ${px.samples} samples`);
  check(px.red[0] > 2 * px.red[1], `left wall is red, linear rgb ${f(px.red)}`);
  check(px.green[1] > 1.5 * px.green[0], `right wall is green, linear rgb ${f(px.green)}`);
  check(px.light[0] > 5, `ceiling light is bright, linear rgb ${f(px.light)}`);

  await page.click('#lose', { timeout: 300000 });
  await page.waitForFunction(() => document.getElementById('log').textContent.includes('recovered'), null, { timeout: 180000 });
  await page.waitForFunction(() => parseInt(document.getElementById('status').textContent) >= 4, null, { timeout: 120000 });
  const after = await probe();
  check(after.red[0] > 2 * after.red[1] && after.light[0] > 5 && after.samples >= 4, `rendering resumed after device loss (${after.samples} spp)`);

  const shot = process.argv.indexOf('--screenshot');
  if (shot > 0) {
    // Pause rendering first: a busy software GPU starves the screenshot's stability waits.
    await page.evaluate(() => window.glint.stop());
    await page.screenshot({ path: process.argv[shot + 1], fullPage: true, timeout: 120000 });
  }
} catch (e) {
  check(false, e.message);
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);

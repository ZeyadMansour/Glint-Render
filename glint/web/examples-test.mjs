// Serves web/ as is (no bundler) and runs examples/quickstart.html in headless Chromium with
// WebGPU: proves the library build (dist-lib) works from a plain <script type="module">.
// Usage: npm run build:lib && node examples-test.mjs
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { createRequire } from 'node:module';

const { chromium } = await import('playwright').catch(() => createRequire(import.meta.url)('playwright'));
const ROOT = new URL('./', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary' };
const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^(\.\.[/\\])+/, '');
  try {
    const body = await readFile(join(ROOT, path));
    res.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream' });
    res.end(body);
  } catch { res.writeHead(404).end(); }
}).listen(0);
const url = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPUService', '--use-angle=vulkan', '--enable-unsafe-swiftshader', '--disable-gpu-watchdog', '--ignore-gpu-blocklist'] });
let failed = false;
const check = (ok, msg) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failed = true; };
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('response', (r) => { if (r.status() >= 400) errors.push(`${r.status()} ${r.url()}`); });
  await page.goto(url + 'examples/quickstart.html');
  await page.waitForFunction(() => window.glint && window.glint.samples >= 4, null, { timeout: 240000 });
  check(true, 'quickstart page created Glint, loaded the .glb and is accumulating samples');
  const mid = await page.evaluate(async () => {
    const g = window.glint;
    return g.readRegionMean(Math.floor(g.size.width * 0.4), Math.floor(g.size.height * 0.4), 64, 48);
  });
  check(mid.some((v) => v > 0.05), `image is lit (centre linear rgb ${mid.map((v) => v.toFixed(3))})`);
  check(errors.length === 0, `no page errors or failed requests ${errors.join('; ')}`);
} catch (e) { check(false, e.message); } finally { await browser.close(); server.close(); }
process.exit(failed ? 1 : 0);

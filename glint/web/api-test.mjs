// Browser test of the public API: serves web/dist (run `npm run build` first), opens
// api-test.html in headless Chromium with WebGPU and prints each check from src/api-test.ts.
// Usage: node api-test.mjs [api-test | adapters-test]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { createRequire } from 'node:module';

// Prefer a local devDependency; fall back to a global install (NODE_PATH).
const { chromium } = await import('playwright').catch(() => createRequire(import.meta.url)('playwright'));

const DIST = new URL('./dist/', import.meta.url).pathname;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.css': 'text/css', '.gltf': 'model/gltf+json', '.glb': 'model/gltf-binary', '.bin': 'application/octet-stream' };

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
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`  [pageerror] ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' || process.env.GLINT_TEST_CONSOLE) console.log(`  [console.${m.type()}] ${m.text()}`); });
  await page.goto(url + (process.argv[2] ?? 'api-test') + '.html');
  const checks = await page.evaluate(() => window.glintApiTest);
  for (const c of checks) {
    console.log(`${c.ok ? 'ok  ' : 'FAIL'} ${c.name}${c.detail ? `  (${c.detail})` : ''}`);
    if (!c.ok) failed = true;
  }
  console.log(`${checks.filter((c) => c.ok).length}/${checks.length} checks passed`);
} catch (e) {
  console.log(`FAIL ${e.message}`);
  failed = true;
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);

// Library build: `npm run build:lib` -> dist-lib/ (ES modules + the wasm file), usable from a
// plain <script type="module"> with no bundler. Three and Babylon stay external (peer deps).
import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

const r = (p: string) => fileURLToPath(new URL(p, import.meta.url));

// The wasm-bindgen glue stays a separate file next to the bundle (dist-lib/pkg/), so the browser
// streams and compiles the wasm instead of decoding a 3 MB base64 string; scripts/lib-dts.mjs copies it.
const keepGlue = {
  name: 'glint-keep-glue',
  enforce: 'pre' as const,
  resolveId(id: string) {
    return /pkg\/glint_web\.js$/.test(id) ? { id: './pkg/glint_web.js', external: true } : null;
  },
};

export default defineConfig({
  plugins: [keepGlue],
  publicDir: false,
  build: {
    target: 'es2022',
    outDir: 'dist-lib',
    emptyOutDir: true,
    assetsInlineLimit: 0,
    lib: {
      entry: { glint: r('src/glint.ts'), three: r('src/adapters/three.ts'), babylon: r('src/adapters/babylon.ts') },
      formats: ['es'],
    },
    rollupOptions: { external: [/^three/, /^@babylonjs/] },
  },
});

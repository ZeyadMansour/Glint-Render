import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL('index.html', import.meta.url)),
        bench: fileURLToPath(new URL('bench.html', import.meta.url)),
        'adapters-test': fileURLToPath(new URL('adapters-test.html', import.meta.url)),
        gallery: fileURLToPath(new URL('gallery.html', import.meta.url)),
        'api-test': fileURLToPath(new URL('api-test.html', import.meta.url)),
        'library-test': fileURLToPath(new URL('library-test.html', import.meta.url)),
        app: fileURLToPath(new URL('app.html', import.meta.url)),
      },
    },
  },
  server: { port: 5173 },
});

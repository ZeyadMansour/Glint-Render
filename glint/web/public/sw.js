// Glint Render service worker: lets the app open and render offline after the first visit.
// Pages come from the network when possible (so updates arrive); other same-origin files
// (scripts, WebAssembly, environment maps, models) are served from the cache first.
// Bump CACHE when the cached set changes.
const CACHE = 'glint-render-v2';
// The last page that loaded, kept under one key so the app opens offline whatever URL it was
// opened at (hosts such as Cloudflare Pages redirect /app.html to /app).
const SHELL = '/__glint_shell';

self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE);
      if (req.mode === 'navigate') {
        try {
          const res = await fetch(req);
          if (res.ok) {
            // Store a plain copy: a response that followed a redirect cannot answer a navigation.
            const copy = async () => new Response(await res.clone().blob(), { status: 200, headers: res.headers });
            cache.put(req, await copy());
            cache.put(SHELL, await copy());
          }
          return res;
        } catch {
          return (await cache.match(req)) ?? (await cache.match(SHELL)) ?? Response.error();
        }
      }
      const hit = await cache.match(req);
      if (hit) return hit;
      try {
        const res = await fetch(req);
        if (res.ok) cache.put(req, res.clone());
        return res;
      } catch {
        return Response.error();
      }
    })(),
  );
});

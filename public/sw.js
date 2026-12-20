/* Service worker: makes the app installable and fast.
   - App files: cached on install, refreshed in the background (stale-while-revalidate).
   - AI model + runtime (big files): cached the first time they are used, then served from the device.
   - Page loads: network first (so updates arrive), cache if offline.
   Bump VERSION when you change files that must reach users immediately. */
const VERSION = 'v2';   // shell (HTML/JS/CSS) version
const RUNTIME_VERSION = 'v1';   // models + vendor files; keep stable so users do not re-download them
const SHELL = `sv-shell-${VERSION}`;
const RUNTIME = `sv-runtime-${RUNTIME_VERSION}`;

const SHELL_FILES = [
  '/', '/manifest.webmanifest', '/css/app.css',
  '/js/main.js', '/js/config.js', '/js/detector.js', '/js/tracker.js', '/js/engine.js',
  '/js/camera.js', '/js/overlay.js', '/js/pwa.js', '/js/device.js', '/js/infer.worker.js',
  '/icons/mark.svg', '/icons/icon-192.png', '/icons/icon-512.png', '/icons/apple-touch-icon.png',
  '/fonts/SpaceGrotesk-Variable.woff2', '/fonts/JetBrainsMono-Variable.woff2',
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL);
    // allSettled: one missing optional file must not stop the app from installing
    await Promise.allSettled(SHELL_FILES.map((f) => cache.add(new Request(f, { cache: 'reload' }))));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key !== SHELL && key !== RUNTIME) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  if (url.pathname.startsWith('/models/') || url.pathname.startsWith('/vendor/')) {
    event.respondWith(cacheFirst(req));
  } else if (req.mode === 'navigate') {
    event.respondWith(networkFirst(req));
  } else {
    event.respondWith(staleWhileRevalidate(req));
  }
});

async function cacheFirst(req) {
  const cache = await caches.open(RUNTIME);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok && res.status === 200) cache.put(req, res.clone()).catch(() => {});
  return res;
}

async function networkFirst(req) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(req);
    if (res.ok) cache.put('/', res.clone()).catch(() => {});
    return res;
  } catch {
    return (await cache.match('/')) || Response.error();
  }
}

async function staleWhileRevalidate(req) {
  const cache = await caches.open(SHELL);
  const hit = await cache.match(req);
  const refresh = fetch(req).then((res) => {
    if (res.ok) cache.put(req, res.clone()).catch(() => {});
    return res;
  });
  if (hit) { refresh.catch(() => {}); return hit; }
  return refresh;
}

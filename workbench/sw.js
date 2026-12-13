/* SheetCheck service worker: network-first for code, cache-first for images. */
const C = 'kz-v9';
const CORE = ['./', 'index.html', 'cut.html', 'job.js', 'manifest.webmanifest', 'icons/icon-192.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(C).then(c => c.addAll(CORE)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  const p = new URL(req.url).pathname;
  const isDoc = req.mode === 'navigate' || /\.(html|js|webmanifest)$/.test(p);
  if (isDoc) {
    // network-first: a new build always reaches the user; fall back to cache offline
    e.respondWith(fetch(req).then(resp => {
      const cp = resp.clone();
      caches.open(C).then(c => c.put(req, cp));
      return resp;
    }).catch(() => caches.match(req)));
    return;
  }
  // cache-first for images / thumbs
  e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(resp => {
    const cp = resp.clone();
    caches.open(C).then(c => c.put(req, cp));
    return resp;
  })));
});

// Service worker simples: guarda a casca do app para abrir rápido e funcionar como app instalado.
// As chamadas à Binance nunca são guardadas (sempre dados ao vivo).
const CACHE = "melhor-short-v17";
const ARQUIVOS = ["./", "index.html", "manifest.webmanifest", "icons/ico_ZyomB.svg",
  "icons/icon-192.png", "icons/icon-512.png", "icons/maskable-192.png",
  "icons/maskable-512.png", "icons/apple-touch-icon.png", "icons/favicon-32.png"];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ARQUIVOS)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys()
    .then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if(e.request.method !== "GET" || u.origin !== location.origin) return;
  e.respondWith(
    fetch(e.request, { cache: "no-cache" }).then(r => {
      const copia = r.clone();
      caches.open(CACHE).then(c => c.put(e.request, copia));
      return r;
    }).catch(() => caches.match(e.request).then(r => r || caches.match("index.html")))
  );
});

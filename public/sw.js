// Cache version: bump this string whenever models are re-exported or
// edgeWorker.js is modified. The activate handler will automatically
// purge all older caches when this changes.
const CACHE_VERSION = "v4-2026-07-18";
const CACHE_NAME = `graynet-edge-${CACHE_VERSION}`;
const SHELL_URLS = [
  "/",
  "/lab",
  "/manifest.json",
  "/edgeWorker.js",
  "/ort.min.mjs",
  "/ort-wasm-simd-threaded.mjs",
  "/ort-wasm-simd-threaded.wasm",
  "/ort-wasm-simd-threaded.jsep.mjs",
  "/ort-wasm-simd-threaded.jsep.wasm"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_URLS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// Model assets (.onnx, head.json, WASM runtime) are static and same-origin.
// Strategy: network-first with cache fallback for model assets. This ensures
// re-exported models are picked up immediately while still allowing offline
// inference from cached copies.
self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;
  const url = new URL(request.url);

  const isModelAsset =
    url.pathname.startsWith("/models/") ||
    url.pathname.startsWith("/ort") ||
    url.pathname === "/edgeWorker.js";

  if (isModelAsset) {
    // Network-first: always try to fetch fresh, cache the response,
    // fall back to cache only if offline.
    event.respondWith(
      fetch(request)
        .then((res) => {
          if (res.ok) {
            const clone = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
          }
          return res;
        })
        .catch(() => caches.match(request))
    );
    return;
  }

  // Non-model assets: cache-first with background refresh
  event.respondWith(
    caches.match(request).then((cached) => {
      const network = fetch(request)
        .then((res) => {
          if (res.ok) {
            const clone = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
          }
          return res;
        })
        .catch(() => cached);

      return cached || network;
    })
  );
});

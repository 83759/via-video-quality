// Offline caching and cross-origin isolation for the phone web app.
//
// Models and pinned CDN libraries are kept after their first download. App
// files are fetched from the network when possible so updates arrive, and
// served from the cache offline. Every same-origin response gets the headers
// that enable multithreaded WebAssembly, since static hosts cannot set them.

const APP_CACHE = "app";
const MODEL_CACHE = "models";
const LIBRARY_CACHE = "libraries";
const LIBRARY_ORIGIN = "https://cdn.jsdelivr.net";

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") {
    return;
  }

  const url = new URL(request.url);
  if (url.origin === LIBRARY_ORIGIN) {
    event.respondWith(cacheFirst(event, LIBRARY_CACHE));
  } else if (url.origin === self.location.origin && url.pathname.endsWith(".onnx")) {
    event.respondWith(cacheFirst(event, MODEL_CACHE, url).then(isolated));
  } else if (url.origin === self.location.origin) {
    event.respondWith(networkFirst(APP_CACHE, request).then(isolated));
  }
});

// The page receives the download as it arrives while a copy goes to the cache.
async function cacheFirst(event, cacheName, url) {
  const request = event.request;
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);
  if (cached) {
    return cached;
  }

  const response = await fetch(request);
  if (response.ok) {
    const saved = cache.put(request, response.clone());
    event.waitUntil(saved.then(() => url && deleteOtherVersions(cache, url)).catch(() => {}));
  }
  return response;
}

async function networkFirst(cacheName, request) {
  const cache = await caches.open(cacheName);
  try {
    const response = await fetch(request);
    if (response.ok) {
      await cache.put(request, response.clone());
    }
    return response;
  } catch (error) {
    const cached = await cache.match(request, { ignoreSearch: true });
    if (cached) {
      return cached;
    }
    throw error;
  }
}

// Model URLs carry a version; drop earlier versions of the same file.
async function deleteOtherVersions(cache, url) {
  for (const key of await cache.keys()) {
    const keyUrl = new URL(key.url);
    if (keyUrl.pathname === url.pathname && keyUrl.search !== url.search) {
      await cache.delete(key);
    }
  }
}

function isolated(response) {
  if (response.status === 0) {
    return response;
  }
  const headers = new Headers(response.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "credentialless");
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

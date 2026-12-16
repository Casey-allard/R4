// Service worker enabling Cross-Origin Isolation (SharedArrayBuffer / multi-threaded WASM)
// on static hosts like GitHub Pages where custom HTTP response headers cannot be configured.

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
    return;
  }

  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }

  // Only add COOP/COEP headers to same-origin responses so third-party CORS requests
  // (e.g. Google Fonts, Hugging Face weights, GitHub public API) pass through cleanly.
  if (url.origin !== self.location.origin) {
    return;
  }

  const fetchReq =
    req.mode === 'navigate' ? new Request(req, { cache: 'no-cache' }) : req;

  event.respondWith(
    fetch(fetchReq)
      .then((response) => {
        if (!response || response.status === 0) {
          return response;
        }
        const headers = new Headers(response.headers);
        headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      })
      .catch(() => fetch(fetchReq))
  );
});

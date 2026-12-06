// GitHub Pages cannot set response headers, but multi-threaded onnxruntime-web needs
// SharedArrayBuffer, i.e. a cross-origin isolated page (COOP + COEP). This service worker
// adds those headers to every response of this site; index.html registers it and reloads
// once. Where the server already sends the headers (vite dev/preview) it is never registered.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
  e.respondWith(
    fetch(req).then((res) => {
      if (res.status === 0) return res; // opaque: cannot be modified
      const headers = new Headers(res.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      headers.set("Cross-Origin-Resource-Policy", "cross-origin");
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
    }),
  );
});

// Minimal Service Worker to satisfy PWA installability requirements
self.addEventListener('install', (event) => {
    // Force immediate takeover
    self.skipWaiting();
});

self.addEventListener('activate', (event) => {
    console.log('[Service Worker] Activated and ready to serve LiveAuth PWA');
});

// We only want to satisfy the PWA requirements. 
// We bypass caching for fetch events so the dynamic FastAPI server is always hit.
self.addEventListener('fetch', (event) => {
    // Just blindly proxy to the network to keep things fresh
    event.respondWith(fetch(event.request));
});

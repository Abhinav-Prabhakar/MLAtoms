/* MLAtoms — service worker: offline shell, visited pages, static assets.
 *
 * The worker is registered from the site root, so `registration.scope` is the
 * deployed root (https://abhinav-prabhakar.github.io/MLAtoms/). Every URL is
 * resolved against it; no GitHub Pages path is hard-coded.
 *
 *   navigations          network first (3 s) → cached page → cached 404 → offline
 *   css/js/json/images   stale-while-revalidate, query strings ignored
 *   other same-origin    network first → cache → 504
 *
 * Cache names carry `VERSION`, which the build replaces alongside the `?v=…`
 * suffix on assets. Activate drops every cache from a previous build, so a
 * deploy never serves yesterday's stylesheet. Pages are capped at 120 entries;
 * the precached shell lives in its own cache and is never pruned.
 */

const VERSION = "__ASSET_V__";

const CACHE_PREFIX = "mlatoms-";
const SHELL_CACHE = `${CACHE_PREFIX}shell-${VERSION}`;
const PAGES_CACHE = `${CACHE_PREFIX}pages-${VERSION}`;
const ASSETS_CACHE = `${CACHE_PREFIX}assets-${VERSION}`;
const CURRENT_CACHES = [SHELL_CACHE, PAGES_CACHE, ASSETS_CACHE];

const NAV_TIMEOUT = 3000;
const REFRESH_TIMEOUT = 10000;
const MAX_PAGES = 120;

const SCOPE = self.registration.scope;
// Normally the worker sits at the site root and the scope already is the site
// root. If a build ever drops it in `assets/`, trim that level so the shell
// still points at the site rather than `assets/assets/…`.
const BASE = /\/assets\/$/.test(SCOPE) ? SCOPE.replace(/assets\/$/, "") : SCOPE;

const urlFor = (path) => new URL(path, BASE).href;

const SHELL = [
  "./",
  "index.html",
  "404.html",
  "search-index.json",
  `assets/style.css?v=${VERSION}`,
  `assets/site.js?v=${VERSION}`,
  `assets/search.js?v=${VERSION}`,
  `assets/nav.js?v=${VERSION}`,
  `assets/reading.js?v=${VERSION}`,
  "assets/favicon.svg",
];

const SHELL_URLS = new Set(SHELL.map(urlFor));
const STATIC_ASSET =
  /\.(?:css|js|mjs|json|map|svg|png|jpe?g|gif|webp|avif|ico|woff2?|ttf|otf|webmanifest)$/i;
const MATCH = { ignoreSearch: true, ignoreVary: true };

/* A page with no connection and nothing cached still has to say something. */
const OFFLINE_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Offline · MLAtoms</title>
<style>
html{color-scheme:light dark}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:2rem;text-align:center;background:#fbfaf7;color:#1b1a17;font:16px/1.55 Georgia,serif}
h1{margin:0 0 .4rem;font-size:1.5rem;font-weight:600}
p{margin:0 0 1.2rem;color:#5c5850}
a{color:#a8481f}
@media (prefers-color-scheme:dark){body{background:#0d0e10;color:#f2f0ea}p{color:#a4a19a}a{color:#ff8f63}}
</style>
</head>
<body>
<div>
<h1>You are offline</h1>
<p>This page has not been saved yet. Reconnect and try again.</p>
<a href="${BASE}">Go to MLAtoms</a>
</div>
</body>
</html>`;

/* ------------------------------------------------------------------ cache -- */

async function openCache(name) {
  try {
    return await caches.open(name);
  } catch (error) {
    return null;
  }
}

async function put(cacheName, request, response) {
  const cache = await openCache(cacheName);
  if (!cache) return;
  await cache.put(request, response);
}

function isCacheable(response) {
  return (
    !!response &&
    response.ok &&
    response.status === 200 &&
    response.type !== "opaque" &&
    response.type !== "opaqueredirect"
  );
}

/* Cache API keys keep the full URL including `?v=…`, but pages and the shell
   can reach the same file with a different (or absent) query. Normalise the
   lookup instead of storing duplicates. */
function pageCandidates(request) {
  const url = new URL(request.url);
  const path = url.origin + url.pathname;
  const candidates = [path];
  if (url.pathname.endsWith("/")) {
    candidates.push(path + "index.html");
  } else if (url.pathname.endsWith("/index.html")) {
    candidates.push(path.slice(0, -"index.html".length));
  }
  return candidates;
}

async function findPage(request) {
  const candidates = pageCandidates(request);
  for (const name of [PAGES_CACHE, SHELL_CACHE]) {
    const cache = await openCache(name);
    if (!cache) continue;
    for (const candidate of candidates) {
      const hit = await cache.match(candidate, MATCH);
      if (hit) return hit;
    }
  }
  return null;
}

async function find404() {
  const cache = await openCache(SHELL_CACHE);
  if (!cache) return null;
  return (await cache.match(urlFor("404.html"))) || null;
}

/* Keep the runtime page cache bounded. `cache.keys()` is insertion ordered,
   so the oldest navigations go first; shell URLs are left alone. */
async function prunePages(cache) {
  const keys = await cache.keys();
  let excess = keys.length - MAX_PAGES;
  if (excess <= 0) return;
  for (const key of keys) {
    if (excess <= 0) break;
    if (SHELL_URLS.has(key.url)) continue;
    await cache.delete(key);
    excess -= 1;
  }
}

/* ----------------------------------------------------------------- events -- */

async function precache() {
  const cache = await openCache(SHELL_CACHE);
  if (!cache) return;
  // One missing or flaky file must not fail the whole install, so add them
  // individually and swallow each failure.
  await Promise.all(
    SHELL.map((path) => {
      const request = new Request(urlFor(path), { cache: "reload" });
      return cache.add(request).catch(() => {});
    })
  );
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    precache()
      .catch(() => {})
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      try {
        const names = await caches.keys();
        await Promise.all(
          names.map((name) => {
            if (name.indexOf(CACHE_PREFIX) !== 0) return null;
            if (CURRENT_CACHES.indexOf(name) !== -1) return null;
            return caches.delete(name);
          })
        );
      } catch (error) {
        /* storage unavailable: keep whatever is there and carry on */
      }
      await self.clients.claim();
    })()
  );
});

self.addEventListener("message", (event) => {
  const data = event.data;
  if (data && data.type === "SKIP_WAITING") self.skipWaiting();
});

/* ------------------------------------------------------------------ queue -- */

/* Cache writes and background refreshes have to outlive the response. The
   deferred promise is created synchronously in the fetch handler, because
   calling `event.waitUntil` after an `await` throws InvalidStateError. */
function createQueue() {
  const tasks = [];
  let release;
  const all = new Promise((resolve) => {
    release = resolve;
  });
  return {
    all,
    add(task) {
      tasks.push(Promise.resolve(task).catch(() => {}));
    },
    seal() {
      Promise.all(tasks).then(release, release);
    },
  };
}

function respond(event, queue, work, navigation) {
  event.respondWith(
    work.then(
      (response) => {
        queue.seal();
        return response;
      },
      () => {
        queue.seal();
        return navigation ? offlinePage() : offlineAsset();
      }
    )
  );
}

/* --------------------------------------------------------------- response -- */

function htmlResponse(markup, status) {
  return new Response(markup, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

function offlinePage() {
  return htmlResponse(OFFLINE_HTML, 503);
}

function offlineAsset() {
  return new Response("Offline.", {
    status: 504,
    statusText: "Gateway Timeout",
    headers: {
      "Content-Type": "text/plain; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function notFoundPage(response) {
  const type = response.headers.get("content-type") || "text/html; charset=utf-8";
  const body = await response.blob();
  return new Response(body, {
    status: 404,
    statusText: "Not Found",
    headers: { "Content-Type": type, "Cache-Control": "no-store" },
  });
}

/* -------------------------------------------------------------- strategies -- */

/* `fetch` without a timeout can hang forever on a captive portal, so give the
   network a few seconds and fall back to the cache. */
function fetchWithTimeout(request, ms) {
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  let timer = 0;
  const timeout = new Promise((resolve, reject) => {
    timer = setTimeout(() => {
      if (controller) controller.abort();
      reject(new Error("network timeout"));
    }, ms);
  });
  const network = controller ? fetch(request, { signal: controller.signal }) : fetch(request);
  return Promise.race([network, timeout]).then(
    (response) => {
      clearTimeout(timer);
      return response;
    },
    (error) => {
      clearTimeout(timer);
      throw error;
    }
  );
}

async function networkFirstPage(request, queue) {
  const network = await fetchWithTimeout(request, NAV_TIMEOUT).catch(() => null);

  if (network) {
    // Any real response wins, including the site's 404. Only a 200 is cached.
    if (isCacheable(network)) {
      const copy = network.clone();
      queue.add(
        (async () => {
          const cache = await openCache(PAGES_CACHE);
          if (!cache) return;
          await cache.put(request, copy);
          await prunePages(cache);
        })()
      );
    }
    return network;
  }

  const cached = await findPage(request);
  if (cached) return cached;

  const fallback = await find404();
  if (fallback) return notFoundPage(fallback);

  return offlinePage();
}

async function matchAsset(request) {
  for (const name of [ASSETS_CACHE, SHELL_CACHE]) {
    const cache = await openCache(name);
    if (!cache) continue;
    const hit = await cache.match(request, MATCH);
    if (hit) return { response: hit, cacheName: name };
  }
  return null;
}

async function revalidate(request, cacheName) {
  let response;
  try {
    response = await fetchWithTimeout(request, REFRESH_TIMEOUT);
  } catch (error) {
    return null;
  }
  if (isCacheable(response)) {
    try {
      // Write back to the cache that served the stale copy, so precached shell
      // files are refreshed in place instead of duplicated.
      await put(cacheName, request, response.clone());
    } catch (error) {
      /* quota full: still serve the fresh response */
    }
  }
  return response;
}

async function staleWhileRevalidate(request, queue) {
  const hit = await matchAsset(request);
  const refresh = revalidate(request, hit ? hit.cacheName : ASSETS_CACHE);
  queue.add(refresh);

  if (hit) return hit.response;

  const fresh = await refresh;
  return fresh || offlineAsset();
}

async function networkWithFallback(request, queue) {
  try {
    const response = await fetch(request);
    if (isCacheable(response)) {
      queue.add(put(ASSETS_CACHE, request, response.clone()));
    }
    return response;
  } catch (error) {
    let cached = null;
    try {
      cached = (await caches.match(request)) || (await caches.match(request, MATCH));
    } catch (matchError) {
      cached = null;
    }
    return cached || offlineAsset();
  }
}

/* ------------------------------------------------------------------ fetch -- */

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;

  let url;
  try {
    url = new URL(request.url);
  } catch (error) {
    return;
  }

  // Only same-origin HTTP(S). Everything else (MathJax on jsDelivr, browser
  // extensions, data URIs) goes straight to the network.
  if (url.protocol !== "http:" && url.protocol !== "https:") return;
  if (url.origin !== self.location.origin) return;
  // Range requests need byte-accurate responses; never intercept them.
  if (request.headers.has("range")) return;
  // Never cache or intercept the worker itself.
  if (request.destination === "serviceworker") return;
  if (url.pathname.endsWith("/sw.js")) return;

  const navigation = request.mode === "navigate" || request.destination === "document";
  const queue = createQueue();
  event.waitUntil(queue.all);

  if (navigation) {
    respond(event, queue, networkFirstPage(request, queue), true);
  } else if (STATIC_ASSET.test(url.pathname)) {
    respond(event, queue, staleWhileRevalidate(request, queue), false);
  } else {
    respond(event, queue, networkWithFallback(request, queue), false);
  }
});

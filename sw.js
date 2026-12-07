/* sw.js -- keeps the app on the phone so it opens and generates with no internet.
   The shell is cached during install; the weight chunks are warmed in the
   background right after activation, and anything the app fetches is cached
   as it goes. */
var CACHE = 'body-ai-v11';
var SHELL = ['./', 'index.html', 'app.js', 'model.js', 'trainer.js', 'worker.js', 'shared.js', 'manifest.json', 'icon.svg',
             'tokenizer.json', 'meta.json', 'anchors.json'];
var WARM = ['w1.b64', 'w2.b64', 'w3.b64', 'w4.b64', 'w5.b64'];

self.addEventListener('install', function (event) {
  event.waitUntil(
    caches.open(CACHE).then(function (cache) {
      // add one by one so a single missing file cannot fail the whole install
      return Promise.all(SHELL.map(function (url) {
        return cache.add(url).catch(function () { return null; });
      }));
    }).then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener('activate', function (event) {
  event.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.map(function (k) {
        return k === CACHE ? null : caches.delete(k);
      }));
    }).then(function () {
      return caches.open(CACHE).then(function (cache) {
        // pull the weights into the cache in the background, best effort
        return Promise.all(WARM.map(function (url) {
          return fetch(url).then(function (res) {
            if (res && res.ok) return cache.put(url, res);
            return null;
          }).catch(function () { return null; });
        }));
      });
    }).then(function () { return self.clients.claim(); })
  );
});

self.addEventListener('fetch', function (event) {
  var req = event.request;
  if (req.method !== 'GET') return;

  // the weight chunks never change: serve them from the cache first
  if (/\/w\d+\.b64$/.test(req.url)) {
    event.respondWith(
      caches.match(req, { ignoreSearch: true }).then(function (hit) {
        if (hit) return hit;
        return fetch(req).then(function (res) {
          if (res && res.status === 200) {
            var copy = res.clone();
            caches.open(CACHE).then(function (c) { c.put(req, copy); });
          }
          return res;
        }).catch(function () { return new Response('', { status: 504, statusText: 'offline' }); });
      })
    );
    return;
  }

  // everything else: fresh copy when there is a network, cache when there is not
  event.respondWith(
    fetch(req).then(function (res) {
      if (res && res.status === 200 && res.type === 'basic') {
        var copy = res.clone();
        caches.open(CACHE).then(function (c) { c.put(req, copy); });
      }
      return res;
    }).catch(function () {
      return caches.match(req, { ignoreSearch: true }).then(function (hit) {
        if (hit) return hit;
        return caches.match('index.html');
      });
    })
  );
});

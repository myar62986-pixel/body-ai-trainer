/* app.js -- loads the phase-1 weights and drives the page. */
(function () {
  'use strict';

  var el = function (id) { return document.getElementById(id); };
  var statusEl = el('status'), goBtn = el('go'), promptEl = el('prompt');
  var outBefore = el('out-before'), outAfter = el('out-after');
  var metaBefore = el('meta-before'), metaAfter = el('meta-after');

  var MAX_NEW = 40;      // tokens generated per model, keeps it instant on a phone
  var TEMP = 0.8;
  var TOP_K = 40;

  var brains = null, tok = null, info = null;

  function setStatus(text, cls) {
    statusEl.textContent = text;
    statusEl.className = 'status' + (cls ? ' ' + cls : '');
  }

  function loadJSON(url) {
    return fetch(url, { cache: 'no-cache' }).then(function (r) {
      if (!r.ok) throw new Error(url + ' ' + r.status);
      return r.json();
    });
  }

  function loadText(url) {
    return fetch(url, { cache: 'no-cache' }).then(function (r) {
      if (!r.ok) throw new Error(url + ' ' + r.status);
      return r.text();
    });
  }

  loadJSON('meta.json').then(function (meta) {
    var parts = [];
    for (var i = 1; i <= meta.chunks; i++) parts.push(i);
    return Promise.all([meta, loadJSON('tokenizer.json'),
                        Promise.all(parts.map(function (n) { return loadText('w' + n + '.b64'); }))]);
  })
    .then(function (res) {
      var meta = res[0], i8 = BrainKit.bytesToInt8(res[2].join(''));
      tok = new BrainKit.Tokenizer(res[1]);
      brains = {
        random: new BrainKit.Brain(meta.cfg, BrainKit.buildTensors(meta, i8, 'random')),
        trained: new BrainKit.Brain(meta.cfg, BrainKit.buildTensors(meta, i8, 'trained'))
      };
      info = { cfg: meta.cfg, n: meta.n_params, step: meta.steps.trained };
      goBtn.disabled = false;
      setStatus('جاهز. ' + info.n.toLocaleString('en-US') + ' باراميتر في تليفونك.', 'ok');
      run();   // show something immediately
    })
    .catch(function (err) {
      setStatus('مش قادر أجيب الأوزان: ' + err.message + '. افتح الصفحة والنت شغال مرة واحدة.', 'err');
    });

  function run() {
    if (!brains) return;
    goBtn.disabled = true;
    setStatus('بيكتب…');

    // let the browser paint the "busy" state before the maths blocks the thread
    setTimeout(function () {
      var text = (promptEl.value || '').trim() || 'الذكاء الاصطناعي';
      var promptIds = tok.encode(text).slice(-(info.cfg.ctx - MAX_NEW));
      var seed = (Math.random() * 1e9) | 0;
      var opts = { maxNew: MAX_NEW, temp: TEMP, topK: TOP_K, seed: seed };

      try {
        var a = brains.random.generate(promptIds, opts);
        var b = brains.trained.generate(promptIds, opts);
        outBefore.textContent = tok.decode(promptIds.concat(a.ids));
        outAfter.textContent = tok.decode(promptIds.concat(b.ids));
        metaBefore.textContent = a.ids.length + ' tokens · ' + Math.round(a.ms) + ' ms';
        metaAfter.textContent = b.ids.length + ' tokens · ' + Math.round(b.ms) + ' ms';
        setStatus('تم. دوس تاني لو عايز صياغة تانية.', 'ok');
      } catch (err) {
        setStatus('حصل خطأ: ' + err.message, 'err');
      }
      goBtn.disabled = false;
    }, 30);
  }

  goBtn.addEventListener('click', run);

  // small hook so the deploy check can drive the model without a real tap
  window.__generate = function (text, seed) {
    if (!brains) return null;
    var ids = tok.encode(text).slice(-(info.cfg.ctx - MAX_NEW));
    var opts = { maxNew: MAX_NEW, temp: TEMP, topK: TOP_K, seed: seed || 7 };
    var a = brains.random.generate(ids, opts);
    var b = brains.trained.generate(ids, opts);
    return {
      prompt: text,
      before: tok.decode(ids.concat(a.ids)),
      after: tok.decode(ids.concat(b.ids)),
      msBefore: Math.round(a.ms),
      msAfter: Math.round(b.ms)
    };
  };
  promptEl.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); run(); }
  });

  // ---------------------------------------------------------- install prompt
  var deferred = null, installBtn = el('install'), panel = el('install-panel');

  function standalone() {
    return (window.matchMedia && window.matchMedia('(display-mode: standalone)').matches) ||
           window.navigator.standalone === true;
  }

  window.addEventListener('beforeinstallprompt', function (e) {
    e.preventDefault();
    deferred = e;
    window.__installable = true;   // Chrome's own verdict, used by the deploy check
    installBtn.classList.remove('hidden');
    el('install-hint').classList.add('hidden');
  });

  installBtn.addEventListener('click', function () {
    if (!deferred) return;
    deferred.prompt();
    deferred.userChoice.then(function () { deferred = null; });
  });

  window.addEventListener('appinstalled', function () {
    panel.classList.add('hidden');
  });

  if (standalone()) panel.classList.add('hidden');
  else if (!('onbeforeinstallprompt' in window)) installBtn.classList.add('hidden');

  // --------------------------------------------------------------- offline
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', function () {
      navigator.serviceWorker.register('sw.js').then(function (reg) {
        return navigator.serviceWorker.ready;
      }).then(function () {
        // confirm every asset the app needs is really in the cache
        if (!window.caches) return null;
        window.__swReady = true;
        return caches.open('body-ai-v3').then(function (cache) {
          var base = new URL('./', location.href).href;
          var need = ['index.html', 'app.js', 'model.js', 'meta.json', 'tokenizer.json',
                      'w1.b64', 'w2.b64', 'w3.b64', 'w4.b64', 'w5.b64'];
          return Promise.all(need.map(function (u) { return cache.match(new Request(base + u)); }))
            .then(function (hits) {
              window.__cached = hits.filter(Boolean).length;
              window.__cachedOf = need.length;
              if (hits.every(Boolean)) el('offline-badge').classList.remove('hidden');
            });
        });
      }).catch(function (e) { window.__swErr = String(e && e.message || e); });
    });
  }
})();

/* app.js -- chat, teach, real training, persistence, search. */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var MAX_NEW = 24;          // tokens the chat answer may use
  var STOP = 10;             // newline ends the answer
  var LR = 0.005;
  var MAX_STEPS = 60;
  var TEACH_BUDGET_MS = 25000;

  var meta = null, cfg = null, tok = null, P = null, anchors = [];
  var taught = [];           // [{q, a, ids, targets, steps, lossBefore, lossAfter, ms}]
  var stats = { steps: 0, ms: 0 };
  var ready = false;

  function setStatus(el, text, cls) {
    el.textContent = text || '';
    el.className = 'status' + (cls ? ' ' + cls : '');
  }
  function fmt(n) { return n.toLocaleString('en-US'); }

  // ------------------------------------------------------------- storage
  var DB = 'body-ai', STORE = 'store';
  function db() {
    return new Promise(function (res, rej) {
      var r = indexedDB.open(DB, 1);
      r.onupgradeneeded = function () {
        var d = r.result;
        if (!d.objectStoreNames.contains(STORE)) d.createObjectStore(STORE);
      };
      r.onsuccess = function () { res(r.result); };
      r.onerror = function () { rej(r.error); };
    });
  }
  function dbGet(key) {
    return db().then(function (d) {
      return new Promise(function (res, rej) {
        var tx = d.transaction(STORE, 'readonly').objectStore(STORE).get(key);
        tx.onsuccess = function () { res(tx.result); };
        tx.onerror = function () { rej(tx.error); };
      });
    }).catch(function () { return null; });
  }
  function dbPut(key, val) {
    return db().then(function (d) {
      return new Promise(function (res, rej) {
        var tx = d.transaction(STORE, 'readwrite').objectStore(STORE).put(val, key);
        tx.onsuccess = function () { res(true); };
        tx.onerror = function () { rej(tx.error); };
      });
    }).catch(function () { return false; });
  }

  // weights <-> one flat buffer, in meta.order
  function packParams(p) {
    var total = 0, i;
    for (i = 0; i < meta.order.length; i++) total += p[meta.order[i]].length;
    var buf = new Float32Array(total), off = 0;
    for (i = 0; i < meta.order.length; i++) {
      var a = p[meta.order[i]];
      buf.set(a, off);
      off += a.length;
    }
    return buf;
  }
  function unpackParams(buf) {
    var p = {}, off = 0;
    for (var i = 0; i < meta.order.length; i++) {
      var name = meta.order[i], n = meta.shapes[name][0] * (meta.shapes[name][1] || 1);
      p[name] = new Float32Array(buf.buffer ? buf.buffer.slice(buf.byteOffset + off * 4, buf.byteOffset + (off + n) * 4) : buf.slice(off, off + n));
      off += n;
    }
    return p;
  }

  // ------------------------------------------------------------- loading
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

  function boot() {
    loadJSON('meta.json').then(function (m) {
      meta = m; cfg = m.cfg;
      var parts = [];
      for (var i = 1; i <= m.chunks; i++) parts.push(loadText('w' + i + '.b64'));
      return Promise.all([loadJSON('tokenizer.json'), loadJSON('anchors.json'), dbGet('weights'), dbGet('taught'), dbGet('stats'), Promise.all(parts)]);
    }).then(function (all) {
      tok = new BrainKit.Tokenizer(all[0]);
      anchors = (all[1].lines || []).map(function (l) {
        return { ids: l.ids, targets: Trainer.makeTargets(l.ids, 1) };
      });
      var saved = all[2];
      if (saved && saved.buf && (saved.buf.byteLength || saved.buf.length)) {
        P = unpackParams(new Float32Array(saved.buf));
      } else {
        var i8 = BrainKit.bytesToInt8(all[5].join(''));
        P = BrainKit.buildTensors(meta, i8, 'trained');
      }
      taught = (all[3] || []).map(function (t) {
        t.targets = Int32Array.from(t.targets);
        return t;
      });
      if (all[4]) stats = all[4];
      ready = true;
      renderNumbers();
      if (taught.length) {
        addBot('من الذاكرة: عندي ' + taught.length + ' زوج اتعلمتهم قبل كده. اكتب وأنا أرد من الأوزان اللي اتدربت.');
      }
      $('send').disabled = false;
    }).catch(function (e) {
      setStatus($('chat-status'), 'الموديل مش قادر يحمّل: ' + (e && e.message || e), 'bad');
    });
  }

  function renderNumbers() {
    $('s-params').textContent = fmt(meta ? meta.n_params : 103936);
    $('s-pairs').textContent = fmt(taught.length);
    $('s-steps').textContent = fmt(stats.steps);
    var bytes = 0;
    if (P) for (var k in P) bytes += P[k].length * 4;
    $('s-size').textContent = (bytes / 1048576).toFixed(2);
  }

  // ------------------------------------------------------------- answers
  function answerFromWeights(prompt) {
    var ids = tok.encode(prompt);
    if (!ids.length) return { text: '', ms: 0, tokens: 0 };
    var b = new BrainKit.Brain(cfg, P);
    var room = cfg.ctx - MAX_NEW;
    var win = ids.slice(-Math.max(1, room));
    var lg = b.prefill(win);
    var out = [], t0 = performance.now();
    for (var i = 0; i < MAX_NEW; i++) {
      var best = 0;
      for (var v = 1; v < lg.length; v++) if (lg[v] > lg[best]) best = v;
      if (best === STOP) break;
      out.push(best);
      if (b.pos >= cfg.ctx) lg = b.prefill(out.slice(-room));
      else lg = b.step(best);
    }
    var ms = performance.now() - t0;
    return { text: tok.decode(out).replace(/\s+/g, ' ').trim(), ms: ms, tokens: out.length };
  }

  // ------------------------------------------------------------- messages
  function addMe(text) {
    var d = document.createElement('div');
    d.className = 'msg me';
    d.textContent = text;
    $('messages').appendChild(d);
    return d;
  }
  function addBot(text) {
    var d = document.createElement('div');
    d.className = 'msg bot';
    d.textContent = text;
    $('messages').appendChild(d);
    d.scrollIntoView({ block: 'end' });
    return d;
  }
  function addAnswerCard(prompt, res) {
    var d = document.createElement('div');
    d.className = 'msg bot';
    var head = document.createElement('div');
    head.className = 'from';
    var tag = document.createElement('span');
    tag.className = 'tag';
    tag.textContent = 'من أوزان الموديل · ' + res.tokens + ' توكن · ' + Math.round(res.ms) + ' ms';
    var fix = document.createElement('button');
    fix.className = 'fix';
    fix.type = 'button';
    fix.textContent = 'صحّح';
    head.appendChild(tag);
    head.appendChild(fix);
    var body = document.createElement('div');
    body.textContent = res.text || '(مفيش رد)';
    d.appendChild(head);
    d.appendChild(body);
    $('messages').appendChild(d);
    d.scrollIntoView({ block: 'end' });

    var target = { prompt: prompt, shown: res.text };
    fix.addEventListener('click', function () { openTeach(target); });
    return d;
  }

  // --------------------------------------------------------------- search
  function searchWikipedia(q) {
    var base = 'https://ar.wikipedia.org/w/api.php';
    var u = base + '?action=query&format=json&origin=*&list=search&srlimit=3&srsearch=' + encodeURIComponent(q);
    return fetch(u, { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('search ' + r.status);
      return r.json();
    }).then(function (j) {
      var hits = (j.query && j.query.search) || [];
      if (!hits.length) return { hits: [] };
      var ids = hits.map(function (h) { return h.pageid; }).join('|');
      var u2 = base + '?action=query&format=json&origin=*&prop=extracts&exintro=1&explaintext=1&exsentences=2&pageids=' + ids;
      return fetch(u2, { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (j2) {
        hits.forEach(function (h) {
          var p = j2.query && j2.query.pages && j2.query.pages[h.pageid];
          h.extract = p && p.extract ? p.extract.replace(/\s+/g, ' ').slice(0, 240) : '';
        });
        return { hits: hits };
      }).catch(function () { return { hits: hits }; });
    });
  }

  function addSearchBlock(q) {
    var d = document.createElement('div');
    d.className = 'msg bot';
    var h = document.createElement('h4');
    h.textContent = 'بحث في ويكيبيديا عن: ' + q;
    d.appendChild(h);
    var body = document.createElement('div');
    body.className = 'search';
    body.style.borderTop = '0';
    body.style.paddingTop = '0';
    var note = document.createElement('div');
    note.className = 'note';
    note.textContent = 'دي نتايج حقيقية من الإنترنت بجوايز روابطها. الموديل بتاعك 104 ألف باراميتر — مش بيقراها ومش بيتعلم منها، وجوابه اللي فوق من أوزانه هو.';
    body.appendChild(note);
    var list = document.createElement('div');
    list.style.marginTop = '7px';
    list.textContent = 'بيدور…';
    body.appendChild(list);
    d.appendChild(body);
    $('messages').appendChild(d);
    d.scrollIntoView({ block: 'end' });

    searchWikipedia(q).then(function (res) {
      list.textContent = '';
      if (!res.hits.length) {
        list.textContent = 'مفيش نتايج.';
        return;
      }
      res.hits.forEach(function (hit) {
        var a = document.createElement('a');
        a.className = 'hit';
        a.href = 'https://ar.wikipedia.org/?curid=' + hit.pageid;
        a.target = '_blank';
        a.rel = 'noopener';
        var b = document.createElement('b');
        b.textContent = hit.title;
        var s = document.createElement('span');
        s.textContent = hit.extract || (hit.snippet || '').replace(/<[^>]+>/g, '');
        var i = document.createElement('i');
        i.textContent = 'ar.wikipedia.org/?curid=' + hit.pageid;
        a.appendChild(b);
        a.appendChild(s);
        a.appendChild(i);
        list.appendChild(a);
      });
    }).catch(function (e) {
      list.textContent = 'البحث مش شغال دلوقتي (' + (navigator.onLine ? (e && e.message || e) : 'مفيش نت') + '). الشات شغال عادي.';
    });
  }

  // ---------------------------------------------------------------- teach
  var teaching = false;

  function openTeach(target) {
    $('teach-box').classList.remove('hidden');
    $('teach-answer').value = '';
    $('teach-answer').placeholder = target.shown || 'اكتب الجواب الصح';
    $('teach-box').dataset.prompt = target.prompt;
    setStatus($('teach-status'), '');
    $('teach-answer').focus();
  }

  function yieldToUI() {
    return new Promise(function (r) { setTimeout(r, 0); });
  }

  function teach(prompt, answerText) {
    if (teaching) return;
    teaching = true;
    $('teach-go').disabled = true;
    var st = $('teach-status');
    var ex = Trainer.makeExample(tok, prompt, answerText);
    var before = Trainer.scoreSequence(P, cfg, ex.ids, ex.targets);
    var opt = new Trainer.Adam(P, LR);
    var t0 = performance.now(), steps = 0, loss = before, done = false;

    setStatus(st, 'بدء التدريب… خسارة قبل = ' + before.toFixed(4));

    function loop() {
      if (steps >= MAX_STEPS || performance.now() - t0 > TEACH_BUDGET_MS) return finish();
      var batch = [ex];
      for (var i = Math.max(0, taught.length - 2); i < taught.length; i++) batch.push(taught[i]);
      if (anchors.length) batch.push(anchors[steps % anchors.length]);
      loss = Trainer.trainStep(P, cfg, batch, opt, 1.0);
      steps++;
      var cur = Trainer.scoreSequence(P, cfg, ex.ids, ex.targets);
      setStatus(st, 'خطوة ' + steps + ' · خسارة ' + cur.toFixed(4) + ' · ' + Math.round(performance.now() - t0) + ' ms');
      if (cur < 0.01) return finish();
      return yieldToUI().then(loop);
    }

    function finish() {
      var after = Trainer.scoreSequence(P, cfg, ex.ids, ex.targets);
      var ms = performance.now() - t0;
      var rec = {
        q: prompt, a: answerText, ids: Array.from(ex.ids), targets: Array.from(ex.targets),
        steps: steps, lossBefore: before, lossAfter: after, ms: ms
      };
      taught.push(rec);
      stats.steps += steps; stats.ms += ms;
      teaching = false;
      $('teach-go').disabled = false;
      $('teach-box').classList.add('hidden');
      renderNumbers();

      var check = answerFromWeights(prompt);
      var card = document.createElement('div');
      card.className = 'msg bot';
      card.innerHTML = '';
      var t = document.createElement('div');
      t.className = 'tag';
      t.textContent = 'اتدرّب فعلاً · ' + steps + ' خطوة · ' + Math.round(ms) + ' ms · خسارة ' +
        before.toFixed(4) + ' → ' + after.toFixed(4);
      var b = document.createElement('div');
      b.textContent = 'بعد التدريب، سؤال "' + prompt + '" بقى يرد: ' + (check.text || '(فاضي)');
      card.appendChild(t);
      card.appendChild(b);
      $('messages').appendChild(card);
      card.scrollIntoView({ block: 'end' });

      dbPut('weights', { buf: packParams(P).buffer, at: Date.now() });
      dbPut('taught', taught.map(function (x) {
        return { q: x.q, a: x.a, ids: x.ids, targets: x.targets, steps: x.steps,
                 lossBefore: x.lossBefore, lossAfter: x.lossAfter, ms: x.ms };
      }));
      dbPut('stats', stats);
    }

    loop();
  }

  // ------------------------------------------------------------------ demo
  var demoRandom = null, demoTrained = null;

  function runDemo() {
    var prompt = $('demo-prompt').value || 'الذكاء الاصطناعي';
    var ids = tok.encode(prompt);
    if (!demoTrained) {
      var parts = [];
      for (var i = 1; i <= meta.chunks; i++) parts.push(loadText('w' + i + '.b64'));
      setStatus($('demo-status'), 'بحمّل أوزان المرحلة الأولى…');
      Promise.all(parts).then(function (txt) {
        var i8 = BrainKit.bytesToInt8(txt.join(''));
        demoRandom = new BrainKit.Brain(cfg, BrainKit.buildTensors(meta, i8, 'random'));
        demoTrained = new BrainKit.Brain(cfg, BrainKit.buildTensors(meta, i8, 'trained'));
        setStatus($('demo-status'), '');
        go();
      }).catch(function (e) { setStatus($('demo-status'), 'فشل التحميل: ' + e.message, 'bad'); });
      return;
    }
    go();

    function go() {
      var a = demoRandom.generate(ids, { maxNew: 40, temp: 0.8, topK: 40, seed: 7 });
      $('demo-before').textContent = tok.decode(a.ids).replace(/\s+/g, ' ').trim();
      $('demo-meta-before').textContent = a.ids.length + ' توكن · ' + Math.round(a.ms) + ' ms';
      var b = demoTrained.generate(ids, { maxNew: 40, temp: 0.8, topK: 40, seed: 7 });
      $('demo-after').textContent = tok.decode(b.ids).replace(/\s+/g, ' ').trim();
      $('demo-meta-after').textContent = b.ids.length + ' توكن · ' + Math.round(b.ms) + ' ms';
    }
  }

  // ------------------------------------------------------------------ wire
  $('composer').addEventListener('submit', function (e) {
    e.preventDefault();
    if (!ready) return;
    var text = $('prompt').value.trim();
    if (!text) return;
    $('prompt').value = '';
    addMe(text);
    var res = answerFromWeights(text);
    addAnswerCard(text, res);
    addSearchBlock(text);
  });

  $('teach-cancel').addEventListener('click', function () {
    $('teach-box').classList.add('hidden');
    setStatus($('teach-status'), '');
  });
  $('teach-go').addEventListener('click', function () {
    var p = $('teach-box').dataset.prompt || '';
    var a = $('teach-answer').value.trim();
    if (!a) { setStatus($('teach-status'), 'اكتب الجواب الصح الأول.', 'bad'); return; }
    teach(p, a);
  });

  Array.prototype.forEach.call(document.querySelectorAll('.tab'), function (btn) {
    btn.addEventListener('click', function () {
      Array.prototype.forEach.call(document.querySelectorAll('.tab'), function (b) { b.classList.remove('active'); });
      btn.classList.add('active');
      $('tab-chat').classList.toggle('hidden', btn.dataset.tab !== 'chat');
      $('tab-demo').classList.toggle('hidden', btn.dataset.tab !== 'demo');
    });
  });
  $('demo-go').addEventListener('click', runDemo);

  // ------------------------------------------------------------------- sw
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', function () {
      navigator.serviceWorker.register('sw.js').then(function () {
        return navigator.serviceWorker.ready;
      }).then(function () {
        window.__swReady = true;
        return caches.open('body-ai-v5');
      }).then(function (cache) {
        var base = new URL('./', location.href).href;
        var need = ['index.html', 'app.js', 'model.js', 'trainer.js', 'meta.json', 'tokenizer.json', 'anchors.json',
                    'w1.b64', 'w2.b64', 'w3.b64', 'w4.b64', 'w5.b64'];
        return Promise.all(need.map(function (u) { return cache.match(new Request(base + u)); }))
          .then(function (hits) {
            window.__cached = hits.filter(Boolean).length;
            window.__cachedOf = need.length;
            if (hits.every(Boolean)) $('offline-badge').classList.remove('hidden');
          });
      }).catch(function (e) { window.__swErr = String(e && e.message || e); });
    });
  }

  window.__generate = answerFromWeights;
  window.__teach = teach;
  window.__taught = function () { return taught.length; };
  window.__stats = function () { return { steps: stats.steps, ms: stats.ms, pairs: taught.length, cached: window.__cached }; };

  $('send').disabled = true;
  boot();
})();

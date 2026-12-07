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
  var sharedReq = null;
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
  function dbDel(key) {
    return db().then(function (d) {
      return new Promise(function (res, rej) {
        var tx = d.transaction(STORE, 'readwrite').objectStore(STORE).delete(key);
        tx.onsuccess = function () { res(true); };
        tx.onerror = function () { rej(tx.error); };
      });
    }).catch(function () { return false; });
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
      startWorker();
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
  // ------------------------------------------------------- abstention rule
  // Measured on the real model (see PROJECT-NOTES.md): next-token confidence
  // and the contrastive margin do NOT separate taught from untaught at any
  // threshold (taught margin +1.12..+4.96, untaught -0.29..+2.17: they overlap).
  // So abstention here is a RULE written in the app, and the screen says so.
  // The margin is used only as a silent guard in the clearly negative band and
  // is never shown as a confidence number.
  function norm(t) {
    return String(t || '')
      .replace(/[\u0623\u0625\u0622]/g, '\u0627')
      .replace(/\u0629/g, '\u0647')
      .replace(/\u0649/g, '\u064a')
      .replace(/[\u064b-\u0652]/g, '')
      .replace(/[^\u0600-\u06FF0-9a-zA-Z ]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }
  function taughtMatch(text) {
    var n = norm(text);
    if (!n) return null;
    var i;
    for (i = taught.length - 1; i >= 0; i--) if (norm(taught[i].q) === n) return taught[i];
    for (i = taught.length - 1; i >= 0; i--) {
      var q = norm(taught[i].q);
      if (q && q.length > 3 && (n.indexOf(q) === 0 || q.indexOf(n) === 0)) return taught[i];
    }
    return null;
  }
  function seqBits(prompt, answer) {
    var aIds = tok.encode(answer).concat([STOP]);
    var pIds = tok.encode(prompt);
    var room = cfg.ctx - aIds.length;
    if (room < 2) {
      aIds = aIds.slice(0, Math.max(1, cfg.ctx - 4)).concat([STOP]);
      room = cfg.ctx - aIds.length;
    }
    var win = pIds.slice(-Math.max(1, room));
    var b = new BrainKit.Brain(cfg, P);
    var lg = b.prefill(win);
    var s = 0, n = 0, i, v;
    for (i = 0; i < aIds.length; i++) {
      var mx = -Infinity;
      for (v = 0; v < lg.length; v++) if (lg[v] > mx) mx = lg[v];
      var sum = 0;
      for (v = 0; v < lg.length; v++) sum += Math.exp(lg[v] - mx);
      var pr = Math.exp(lg[aIds[i]] - mx) / sum;
      s += -Math.log2(Math.max(pr, 1e-9)); n++;
      if (b.pos >= cfg.ctx) lg = b.prefill(win.concat(aIds.slice(0, i + 1)).slice(-Math.max(1, cfg.ctx - 1)));
      else lg = b.step(aIds[i]);
    }
    return s / Math.max(n, 1);
  }
  function marginOf(prompt, answer) {
    if (!answer) return -1;
    var ref = (norm(prompt) === norm('الذكاء الاصطناعي')) ? 'التدريب يغير الأوزان' : 'الذكاء الاصطناعي';
    try { return seqBits(ref, answer) - seqBits(prompt, answer); } catch (e) { return -1; }
  }
  function abstainOn(card, why) {
    if (!card || card.dataset.abstained) return;
    card.dataset.abstained = '1';
    var body = card.querySelector('.ansbody');
    var tag = card.querySelector('.tag');
    if (body) { body.textContent = 'مش عارف'; body.style.fontWeight = '700'; }
    if (tag) tag.textContent = 'مش عارف · قاعدة مكتوبة في التطبيق، مش الموديل بيقيس ثقته';
    var note = document.createElement('div');
    note.className = 'note';
    note.style.marginTop = '6px';
    note.textContent = why === 'search'
      ? 'السؤال ده مفيش زوج اتعلمته بيه، والبحث ملقاش حاجة عنه. القاعدة: لو مفيش تعليم ومفيش نتيجة بحث، أقول مش عارف بدل ما أخترع. دي قاعدة في التطبيق، والموديل نفسه مش بيعرف يقيس ثقته (قيست على أسئلة حقيقية وفشلت).'
      : 'السؤال ده مفيش زوج اتعلمته بيه، والجواب اللي طلع من الأوزان مالوش علاقة بالسؤال. القاعدة: أقول مش عارف بدل ما أخترع. دي قاعدة في التطبيق، مش الموديل بيقيس ثقته.';
    card.appendChild(note);
  }
  var abstainQueue = [];

  // ---------------------------------------------- int8 wire format (pool)
  // The pool stores the same format as meta.json + w*.b64: int8 bytes with the
  // model's per-tensor scale, 103,936 bytes for this model. Publishing float32
  // is what produced blank answers in version 1, so this is the only format
  // that leaves the device.
  function bytesToB64(u8) {
    var s = '', CH = 0x8000;
    for (var i = 0; i < u8.length; i += CH) s += String.fromCharCode.apply(null, u8.subarray(i, i + CH));
    return btoa(s);
  }
  function packInt8B64() {
    var i8 = new Int8Array(meta.n_params), off = 0, k, i;
    for (k = 0; k < meta.order.length; k++) {
      var name = meta.order[k], a = P[name], sc = meta.scales.trained[name];
      if (!sc) {
        var mx = 0;
        for (i = 0; i < a.length; i++) if (Math.abs(a[i]) > mx) mx = Math.abs(a[i]);
        sc = mx / 127 || 1;
      }
      for (i = 0; i < a.length; i++) {
        var v = Math.round(a[i] / sc);
        i8[off + i] = v > 127 ? 127 : (v < -127 ? -127 : v);
      }
      off += a.length;
    }
    if (off !== meta.n_params) throw new Error('الشكل مش مطابق: ' + off + ' بدل ' + meta.n_params);
    return bytesToB64(new Uint8Array(i8.buffer));
  }
  function fromInt8B64(b64, m) {
    var i8;
    try { i8 = BrainKit.bytesToInt8(b64); } catch (e) { return null; }
    if (!i8 || i8.length !== meta.n_params) return null;
    // a different model shape (bigger vocab, longer context) cannot run on this
    // tokenizer or this code: refuse it instead of producing garbage
    var mc = (m && m.cfg) || null;
    if (mc && (mc.vocab_size !== meta.cfg.vocab_size || mc.ctx !== meta.cfg.ctx ||
               mc.d_model !== meta.cfg.d_model || mc.n_layers !== meta.cfg.n_layers)) return null;
    var T;
    try { T = BrainKit.buildTensors(m || meta, i8, 'trained'); } catch (e) { return null; }
    for (var i = 0; i < meta.order.length; i++) if (!T[meta.order[i]]) return null;
    return packParams(T);
  }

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
    body.className = 'ansbody';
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
  var API = 'https://body-ai-api.body-ai.workers.dev';

  function isArabic(t) { return /[\u0600-\u06FF]/.test(t); }

  function apiJSON(u) {
    return fetch(u, { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error(u.split('?')[0].split('/').pop() + ' ' + r.status);
      return r.json();
    });
  }

  // /search already mixes web + encyclopedia + news; /news is asked separately
  // so a real news query still shows its items even if the mix ranks them low.
  function apiSearch(q) {
    var lang = isArabic(q) ? 'ar' : 'en';
    var qs = 'q=' + encodeURIComponent(q) + '&lang=' + lang;
    var pSearch = apiJSON(API + '/search?' + qs + '&limit=10').catch(function () { return { results: [], count: 0 }; });
    var pNews = apiJSON(API + '/news?' + qs).catch(function () { return { results: [], count: 0 }; });
    return Promise.all([pSearch, pNews]).then(function (both) {
      var s = both[0] || {}, n = both[1] || {};
      var seen = {}, out = [], sr = s.results || [], nr = n.results || [];
      for (var i = 0; i < Math.max(sr.length, nr.length); i++) {
        if (sr[i] && sr[i].url && !seen[sr[i].url]) { seen[sr[i].url] = 1; out.push(sr[i]); }
        if (nr[i] && nr[i].url && !seen[nr[i].url]) { seen[nr[i].url] = 1; out.push(nr[i]); }
      }
      return {
        hits: out.slice(0, 10),
        lang: lang,
        counts: { search: (s.results || []).length, news: (n.results || []).length }
      };
    });
  }

  function apiRead(hit) {
    var host = '';
    try { host = new URL(hit.url).hostname; } catch (e) { host = ''; }
    if (host.indexOf('wikipedia.org') > -1) {
      var lang = (host.split('.')[0] || 'ar');
      var uw = API + '/wiki?title=' + encodeURIComponent(hit.title) + '&lang=' + lang;
      return apiJSON(uw).then(function (j) {
        if (!j.ok) throw new Error(j.error || 'wiki failed');
        var ex = j.extract || '';
        return { title: j.title || hit.title, chars: ex.length, text: ex, clean: true };
      });
    }
    var u = API + '/read?url=' + encodeURIComponent(hit.url);
    return apiJSON(u).then(function (j) {
      if (!j.ok) throw new Error(j.error || 'read failed');
      return { title: j.title || '', chars: j.chars || 0, text: j.text || '', clean: false };
    });
  }

  // the worker returns the whole page as one block, menu bars and all
  function cleanPageText(t) {
    var s = (t || '').replace(/\s+/g, ' ').trim();
    var mark = 'الموسوعة الحرة';
    var cut = s.indexOf(mark);
    if (cut > -1 && cut < s.length - 120) {
      s = s.slice(cut + mark.length);
    } else {
      var m = s.match(/[^.!?؟]{140,}/);
      if (m && m.index > 0 && m.index < 800) s = s.slice(m.index);
    }
    return s.replace(/^[\s\-–,،.:؛]+/, '').trim();
  }

  // --------------------------------------------- extractive answer / digest
  // Nothing here writes text. Every sentence shown is copied out of a source
  // and ranked by how many of his words it contains.
  var AR_DIAC = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]/g;
  var STOP = ['في', 'من', 'على', 'عن', 'الى', 'إلى', 'الي', 'هو', 'هي', 'هل', 'ما', 'ماذا', 'ايه', 'إيه',
              'او', 'أو', 'و', 'the', 'and', 'for', 'with', 'what', 'how', 'is', 'are', 'of', 'a', 'to',
              // words about the news itself, not about its subject: "أخبار غزة"
              // is a question about Gaza, so اخبار must not count as a subject
              // word or every real sentence fails the subject test
              'اخبار', 'خبر', 'اليوم', 'اخر', 'احدث', 'جديد', 'news', 'today', 'latest'];

  function normAr(t) {
    return (t || '').replace(AR_DIAC, '')
      .replace(/[أإآٱ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه')
      .replace(/[^\u0600-\u06FF0-9a-zA-Z ]+/g, ' ')
      .replace(/\s+/g, ' ').trim().toLowerCase();
  }

  function queryTerms(q) {
    var n = normAr(q).split(' ');
    var out = [];
    for (var i = 0; i < n.length; i++) {
      var w = n[i];
      if (w.length < 3) continue;
      if (STOP.indexOf(w) > -1) continue;
      if (out.indexOf(w) < 0) out.push(w);
    }
    return out;
  }

  // "الطقس في القاهرة": the words before في are the subject of the question,
  // the words after it are the place. A sentence that only matches the place
  // name says nothing about what he asked, so it does not qualify at all.
  function queryParts(q) {
    var n = normAr(q).split(' ');
    var subject = [], place = [], seen = {}, inPlace = false, i, w;
    for (i = 0; i < n.length; i++) {
      w = n[i];
      if (w === 'في' || w === 'فى') { inPlace = true; continue; }
      if (w.length < 3 || STOP.indexOf(w) > -1 || seen[w]) continue;
      seen[w] = 1;
      (inPlace ? place : subject).push(w);
    }
    return { all: subject.concat(place), subject: subject, place: place };
  }

  // page menus, login bars, "see also", footers: not article text. They are
  // removed before a sentence is ever scored, so glued navigation text cannot
  // become a candidate sentence in the first place.
  var CHROME = ['تسجيل الدخول', 'انظر أيضا', 'انظر أيضًا', 'مراجع', 'الرئيسية', 'الأكثر قراءة',
                'شارك', 'طباعة', 'ارسل لصديق', 'إرسال لصديق', 'كاريكاتير', 'انفوجرافيك',
                'عدد اليوم', 'سياسة الخصوصية', 'اتصل بنا', 'جميع الحقوق', 'تابعنا',
                'اشترك', 'اقرا الصفحة', 'افتح الأصل', 'فيسبوك واتساب', 'شعار'];
  var CHROME_SEP = /\s*(?:-->|\||←|→|▶|·{2,})\s*/;

  function looksChrome(s) {
    for (var i = 0; i < CHROME.length; i++) if (s.indexOf(CHROME[i]) > -1) return true;
    return false;
  }

  // cut the text at the last menu marker, then keep the longest clean run
  function stripChrome(s) {
    var out = (s || '').replace(/\s+/g, ' ').trim();
    if (!out) return '';
    var lastAt = -1, i, k;
    for (i = 0; i < CHROME.length; i++) {
      k = out.lastIndexOf(CHROME[i]);
      if (k > -1 && k + CHROME[i].length > lastAt) lastAt = k + CHROME[i].length;
    }
    if (lastAt > 0) out = out.slice(lastAt);
    var parts = out.split(CHROME_SEP), keep = [];
    for (i = 0; i < parts.length; i++) {
      var p = parts[i].replace(/\s+/g, ' ').trim();
      if (p.length < 45 || looksChrome(p)) continue;
      keep.push(p);
    }
    if (!keep.length) return '';
    keep.sort(function (a, b) { return b.length - a.length; });
    return keep[0];
  }

  function splitSentences(t) {
    var s = (t || '').replace(/\s+/g, ' ');
    var parts = s.split(/[.!?؟]+/);
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var x = parts[i].trim();
      if (x.length >= 45 && x.length <= 400) out.push(x);
    }
    return out;
  }

  function scoreSentence(sent, parts) {
    var n = normAr(sent), hits = 0, subHits = 0, i;
    for (i = 0; i < parts.all.length; i++) if (n.indexOf(parts.all[i]) > -1) hits++;
    for (i = 0; i < parts.subject.length; i++) if (n.indexOf(parts.subject[i]) > -1) subHits++;
    if (!hits) return 0;
    // a place name on its own is not an answer
    if (parts.subject.length && !subHits) return 0;
    // one shared word out of three is a coincidence, not a match
    if (hits < 2 && parts.all.length > 2) return 0;
    // more query words matched wins; long sentences are slightly penalised
    return (hits / parts.all.length) * 2 + subHits + hits / Math.sqrt(n.length / 120 + 1);
  }

  function similar(a, b) {
    var A = normAr(a).split(' '), B = normAr(b).split(' '), set = {}, i, inter = 0;
    if (!A.length || !B.length) return false;
    for (i = 0; i < A.length; i++) set[A[i]] = 1;
    for (i = 0; i < B.length; i++) if (set[B[i]]) inter++;
    return inter / Math.min(A.length, B.length) > 0.75;
  }

  function hostOf(u) { try { return new URL(u).hostname.replace(/^www\./, ''); } catch (e) { return ''; } }

  function buildDigest(q, hits, container) {
    var parts = queryParts(q);
    var top = hits.slice(0, 4);
    if (!parts.all.length || !top.length) {
      container.textContent = 'مفيش كلمات كفاية في سؤالك أدور بيها في المصادر.';
      return Promise.resolve();
    }
    container.textContent = 'بقرا المصادر…';
    var jobs = top.map(function (hit) {
      return apiRead(hit).then(function (r) {
        return { hit: hit, text: r.clean ? r.text : cleanPageText(r.text) };
      }).catch(function () { return null; });
    });
    return Promise.all(jobs).then(function (sources) {
      var picked = [], usedSources = {}, i, j, chromeDropped = 0, offDropped = 0;
      sources = sources.filter(Boolean);
      for (i = 0; i < sources.length; i++) {
        var sents = splitSentences(sources[i].text);
        var scored = [];
        for (j = 0; j < sents.length; j++) {
          var cleanSent = stripChrome(sents[j]);
          if (!cleanSent) { chromeDropped++; continue; }
          var sc = scoreSentence(cleanSent, parts);
          if (sc > 0) scored.push({ s: cleanSent, sc: sc, src: sources[i] });
          else offDropped++;
        }
        scored.sort(function (a, b) { return b.sc - a.sc; });
        for (j = 0; j < scored.length && j < 3; j++) picked.push(scored[j]);
      }
      picked.sort(function (a, b) { return b.sc - a.sc; });

      var chosen = [];
      for (i = 0; i < picked.length && chosen.length < 5; i++) {
        var dup = false;
        for (j = 0; j < chosen.length; j++) if (similar(picked[i].s, chosen[j].s)) { dup = true; break; }
        if (!dup) chosen.push(picked[i]);
      }

      container.textContent = '';
      if (!chosen.length) {
        var none = document.createElement('div');
        none.className = 'note';
        none.textContent = 'مفيش جملة في المصادر دي بتجاوب على سؤالك. مش هعرض حاجة مش من سؤالك.';
        container.appendChild(none);
        return;
      }
      var head = document.createElement('div');
      head.className = 'note';
      head.textContent = 'خلاصة من المصادر: الجمل دي منقولة زي ما هي من الصفحات، مش من الموديل ومش من كلامه.';
      container.appendChild(head);

      var ol = document.createElement('ol');
      ol.style.margin = '6px 0 0';
      ol.style.paddingRight = '18px';
      ol.style.fontSize = '12.5px';
      ol.style.lineHeight = '1.8';
      for (i = 0; i < chosen.length; i++) {
        var li = document.createElement('li');
        li.style.marginBottom = '7px';
        var txt = document.createElement('div');
        txt.textContent = chosen[i].s;
        var src = document.createElement('a');
        src.href = chosen[i].src.hit.url;
        src.target = '_blank';
        src.rel = 'noopener';
        src.className = 'tag';
        src.style.display = 'inline-block';
        src.style.marginTop = '3px';
        src.textContent = 'المصدر: ' + (SRC_AR[chosen[i].src.hit.source] || chosen[i].src.hit.source || '') + ' · ' + hostOf(chosen[i].src.hit.url);
        usedSources[chosen[i].src.hit.url] = 1;
        li.appendChild(txt);
        li.appendChild(src);
        ol.appendChild(li);
      }
      container.appendChild(ol);

      var nSrc = Object.keys(usedSources).length;
      var foot = document.createElement('div');
      foot.className = 'tag';
      foot.style.marginTop = '6px';
      foot.textContent = 'الخلاصة دي من ' + nSrc + ' مصدر، ' + chosen.length + ' جملة. ' +
        (chromeDropped + offDropped > 0
          ? 'اتشال ' + chromeDropped + ' جملة كانت من قوائم الصفحة و' + offDropped + ' جملة ملهاش علاقة بالسؤال. '
          : '') +
        (nSrc < 2 || chosen.length < 3 ? 'المادة قليلة، دي كل اللي في المصادر.' : '');
      container.appendChild(foot);
    }).catch(function (e) {
      container.textContent = 'مش قادر أقرا المصادر دلوقتي (' + (e && e.message || e) + ').';
    });
  }

  var SRC_AR = { 'wikipedia-ar': 'ويكيبيديا', 'bing': 'خبر', 'bing-news': 'أخبار', 'wikipedia-en': 'Wikipedia' };

  function addSearchBlock(q, onHits) {
    var d = document.createElement('div');
    d.className = 'msg bot';
    var h = document.createElement('h4');
    h.textContent = 'بحث: ' + q;
    d.appendChild(h);
    var body = document.createElement('div');
    body.className = 'search';
    body.style.borderTop = '0';
    body.style.paddingTop = '0';
    var note = document.createElement('div');
    note.className = 'note';
    note.textContent = 'نتايج حقيقية من الإنترنت. الخلاصة تحت منقولة من الصفحات زي ما هي؛ الموديل بتاعك 104 ألف باراميتر مش بيقراها، وجوابه اللي فوق من أوزانه هو.';
    body.appendChild(note);
    var digest = document.createElement('div');
    digest.style.marginTop = '7px';
    body.appendChild(digest);
    var list = document.createElement('div');
    list.style.marginTop = '9px';
    body.appendChild(list);
    d.appendChild(body);
    $('messages').appendChild(d);
    d.scrollIntoView({ block: 'end' });

    if (!navigator.onLine) {
      digest.textContent = 'مفيش نت دلوقتي. البحث والخلاصة محتاجين اتصال؛ الشات والتدريب شغالين من غير نت.';
      if (onHits) onHits(0);
      return;
    }

    apiSearch(q).then(function (res) {
      list.textContent = '';
      if (onHits) onHits(res.hits.length);
      if (!res.hits.length) {
        digest.textContent = 'مفيش نتايج من البحث، فمفيش خلاصة.';
        return;
      }
      var counts = document.createElement('div');
      counts.className = 'tag';
      counts.style.margin = '2px 0 6px';
      counts.textContent = 'من البحث: ' + res.counts.search + ' · من الأخبار: ' + res.counts.news;
      list.appendChild(counts);

      res.hits.forEach(function (hit) {
        var card = document.createElement('div');
        card.className = 'hit';
        var b = document.createElement('b');
        b.textContent = hit.title || '(بدون عنوان)';
        var s = document.createElement('span');
        s.textContent = (hit.snippet || '').slice(0, 220);
        var meta = document.createElement('i');
        meta.textContent = (SRC_AR[hit.source] || hit.source || '') + ' · ' + hostOf(hit.url);
        card.appendChild(b);
        card.appendChild(s);
        card.appendChild(meta);

        var open = document.createElement('button');
        open.className = 'fix';
        open.type = 'button';
        open.style.marginTop = '6px';
        open.textContent = 'اقرا الصفحة';
        var full = document.createElement('div');
        full.className = 'out';
        full.style.display = 'none';
        full.style.marginTop = '6px';
        open.addEventListener('click', function () {
          if (full.style.display !== 'none') { full.style.display = 'none'; open.textContent = 'اقرا الصفحة'; return; }
          full.style.display = 'block';
          full.textContent = 'بيفتح الصفحة…';
          open.textContent = 'اقفل';
          apiRead(hit).then(function (r) {
            var clean = r.clean ? r.text : cleanPageText(r.text);
            var body2 = clean.slice(0, 3000);
            full.textContent = body2 + (clean.length > 3000 ? '…' : '');
            var m = document.createElement('div');
            m.className = 'meta';
            m.textContent = r.chars + ' حرف من الصفحة · ' + (r.title || '');
            full.appendChild(m);
          }).catch(function (e) {
            full.textContent = 'مش قادر يقرا الصفحة دي (' + (e && e.message || e) + ').';
          });
        });
        card.appendChild(open);
        card.appendChild(full);

        var link = document.createElement('a');
        link.href = hit.url;
        link.target = '_blank';
        link.rel = 'noopener';
        link.className = 'tag';
        link.style.display = 'inline-block';
        link.style.marginTop = '6px';
        link.textContent = 'افتح الأصل ↗';
        card.appendChild(link);

        list.appendChild(card);
      });

      buildDigest(q, res.hits, digest);
    }).catch(function (e) {
      digest.textContent = 'البحث مش شغال دلوقتي (' + (e && e.message || e) + '). الشات شغال عادي.';
    });
  }

  // ---------------------------------------------------------------- teach
  // Training runs in worker.js so the page never freezes. The worker does the
  // steps in ~100 ms chunks and reports the loss as it goes.
  var teaching = false, worker = null, workerReady = false, pending = null, lastTick = 0;
  var MAX_SEQ = 60;          // the model's context is 64 tokens

  function startWorker() {
    if (typeof Worker === 'undefined') return;
    try { worker = new Worker('worker.js'); } catch (e) { worker = null; return; }
    worker.onmessage = function (ev) {
      var m = ev.data || {};
      if (m.type === 'ready') { workerReady = true; return; }
      if (sharedReq) {
        if (m.type === 'progress') { if (sharedReq.onProgress) sharedReq.onProgress(m); return; }
        if (m.type === 'done') { var rq = sharedReq; sharedReq = null; P = unpackParams(new Float32Array(m.buf)); rq.resolve(m); return; }
        if (m.type === 'failed') { var rj = sharedReq; sharedReq = null; rj.reject(new Error(m.error || 'worker failed')); return; }
      }
      if (m.type === 'progress') { onProgress(m); return; }
      if (m.type === 'done') { onDone(m); return; }
      if (m.type === 'failed') { onFailed(m.error || 'worker failed'); }
    };
    worker.onerror = function (e) {
      onFailed('المدرب وقف (' + ((e && e.message) || 'worker error') + ')');
    };
    var base = packParams(P);
    worker.postMessage({
      type: 'init', cfg: cfg, order: meta.order, shapes: meta.shapes, buf: base.buffer,
      anchors: anchors.map(function (a) { return { ids: Array.from(a.ids), targets: Array.from(a.targets) }; })
    });
  }

  // the context is 64 tokens: a long paste has to be trimmed, and the page
  // has to say so instead of hanging
  function fitToContext(prompt, answer) {
    var pIds = tok.encode(prompt);
    var aIds = tok.encode(answer).concat([10]);
    var trimmed = { prompt: false, answer: false, kept: 0 };
    if (aIds.length > MAX_SEQ - 12) {
      aIds = aIds.slice(0, MAX_SEQ - 13).concat([10]);
      trimmed.answer = true;
    }
    var room = MAX_SEQ - aIds.length;
    if (pIds.length > room) {
      pIds = pIds.slice(pIds.length - room);
      trimmed.prompt = true;
    }
    var ids = pIds.concat(aIds);
    trimmed.kept = ids.length;
    return { ids: ids, pLen: pIds.length, targets: Array.from(Trainer.makeTargets(ids, pIds.length)), trimmed: trimmed };
  }

  function setBusy(busy) {
    teaching = busy;
    $('teach-go').disabled = busy;
    $('send').disabled = busy;
    $('prompt').disabled = busy;
    $('teach-answer').disabled = busy;
  }

  function openTeach(target) {
    $('teach-box').classList.remove('hidden');
    $('teach-answer').value = '';
    $('teach-answer').placeholder = target.shown || 'اكتب الجواب الصح';
    $('teach-box').dataset.prompt = target.prompt;
    setStatus($('teach-status'), '');
    $('teach-answer').focus();
  }

  function teach(prompt, answerText) {
    if (teaching) return;
    var st = $('teach-status');
    if (!worker || !workerReady) {
      setStatus(st, 'المدرب لسه بيجهز… استنى ثانية وجرب تاني. لو فضل كده، اعمل تحديث للصفحة.', 'bad');
      return;
    }
    var fit = fitToContext(prompt, answerText);
    pending = { prompt: prompt, answer: answerText, fit: fit, t0: performance.now() };
    setBusy(true);
    lastTick = performance.now();
    var note = '';
    if (fit.trimmed.prompt || fit.trimmed.answer) {
      note = ' (الجملة أطول من اللي الموديل بيشيله، الذاكرة 64 توكن: اتعلم ' + fit.trimmed.kept + ' توكن' + (fit.trimmed.answer ? '، أول الجواب' : '') + (fit.trimmed.prompt ? '، آخر السؤال' : '') + ')';
    }
    setStatus(st, 'بدأ التدريب… بختبر الجواب قبل التدريب' + note);
    worker.postMessage({
      type: 'teach', ids: fit.ids, targets: fit.targets,
      replay: taught.slice(-2).map(function (t) { return { ids: t.ids, targets: t.targets }; }),
      lr: LR, maxSteps: MAX_STEPS, budgetMs: TEACH_BUDGET_MS
    });
    watch();
  }

  function watch() {
    if (!teaching) return;
    if (performance.now() - lastTick > 25000) {
      onFailed('المدرب وقف ومردش. جرب تدريب أقصر أو اعمل تحديث للصفحة.');
      return;
    }
    setTimeout(watch, 3000);
  }

  function onProgress(m) {
    lastTick = performance.now();
    var st = $('teach-status');
    setStatus(st, 'خطوة ' + m.steps + ' · خسارة ' + m.loss.toFixed(4) + ' · ' + Math.round(m.ms) + ' ms');
  }

  function onFailed(msg) {
    setBusy(false);
    pending = null;
    setStatus($('teach-status'), 'التدريب مكملش: ' + msg, 'bad');
  }

  function onDone(m) {
    var p = pending;
    if (!p) { setBusy(false); return; }
    P = unpackParams(new Float32Array(m.buf));
    var rec = {
      q: p.prompt, a: p.answer, ids: p.fit.ids, targets: p.fit.targets,
      steps: m.steps, lossBefore: m.before, lossAfter: m.after, ms: m.ms
    };
    taught.push(rec);
    stats.steps += m.steps;
    stats.ms += m.ms;
    setBusy(false);
    pending = null;
    $('teach-box').classList.add('hidden');
    renderNumbers();
    if (abstainQueue.length) {
      var nx = abstainQueue.shift();
      setStatus($('teach-status'), 'اتعلم زوج مش عارف (' + (abstainQueue.length + 1) + ' باقي)…');
      setTimeout(function () { teach(nx[0], nx[1]); }, 250);
      return;
    }

    var check = answerFromWeights(p.prompt);
    var card = document.createElement('div');
    card.className = 'msg bot';
    var t = document.createElement('div');
    t.className = 'tag';
    t.textContent = 'اتدرّب فعلاً في الوركر · ' + m.steps + ' خطوة · ' + Math.round(m.ms) + ' ms · خسارة ' +
      m.before.toFixed(4) + ' → ' + m.after.toFixed(4);
    var b = document.createElement('div');
    b.textContent = 'بعد التدريب، سؤال "' + p.prompt + '" بقى يرد: ' + (check.text || '(فاضي)');
    card.appendChild(t);
    card.appendChild(b);
    $('messages').appendChild(card);
    card.scrollIntoView({ block: 'end' });

    dbPut('weights', { buf: packParams(P).buffer, at: Date.now() });
    if (window.Shared && window.Shared.afterTeach) {
      window.Shared.afterTeach(rec, !!(p.fit.trimmed.prompt || p.fit.trimmed.answer), m.after < 0.1);
    }
    dbPut('taught', taught.map(function (x) {
      return { q: x.q, a: x.a, ids: x.ids, targets: x.targets, steps: x.steps,
               lossBefore: x.lossBefore, lossAfter: x.lossAfter, ms: x.ms };
    }));
    dbPut('stats', stats);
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
    var hit = taughtMatch(text);
    var res = answerFromWeights(text);
    var margin = hit ? 99 : marginOf(text, res.text);
    var card = addAnswerCard(text, res);
    addSearchBlock(text, function (nHits) {
      if (hit) return;
      if (margin < 0) abstainOn(card, 'margin');
      else if (nHits === 0) abstainOn(card, 'search');
    });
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

  // abstention as behaviour: same trainer, same weights, labelled as taught pairs
  (function () {
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'fix';
    btn.id = 'teach-abstain';
    btn.textContent = 'علّمه يقول مش عارف (3 أزواج)';
    var host = document.getElementById('teach-box') || document.getElementById('composer');
    if (host && host.parentNode) host.parentNode.insertBefore(btn, host);
    btn.addEventListener('click', function () {
      if (teaching) return;
      if (abstainQueue.length) return;
      abstainQueue = [
        ['ما هو الطقس اليوم', 'مش عارف'],
        ['من هو رئيس فرنسا', 'مش عارف'],
        ['كم سعر الدولار', 'مش عارف']
      ];
      var first = abstainQueue.shift();
      teach(first[0], first[1]);
    });
  })();

  // ------------------------------------------------------------------- sw
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', function () {
      navigator.serviceWorker.register('sw.js').then(function () {
        return navigator.serviceWorker.ready;
      }).then(function () {
        window.__swReady = true;
        return caches.open('body-ai-v15');
      }).then(function (cache) {
        var base = new URL('./', location.href).href;
        var need = ['index.html', 'app.js', 'model.js', 'trainer.js', 'worker.js', 'meta.json', 'tokenizer.json', 'anchors.json',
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

  function sharedTeachOne(q, a, onProgress) {
    return new Promise(function (resolve, reject) {
      if (!worker || !workerReady) { reject(new Error('المدرب لسه بيجهز')); return; }
      var fit = fitToContext(q, a);
      sharedReq = { resolve: resolve, reject: reject, onProgress: onProgress };
      worker.postMessage({ type: 'teach', ids: fit.ids, targets: fit.targets, replay: [], lr: LR, maxSteps: MAX_STEPS, budgetMs: TEACH_BUDGET_MS });
    });
  }

  function applyWeights(buf, version) {
    var bytes = buf.byteLength || (buf.length * 4), expect = 0, i;
    for (i = 0; i < meta.order.length; i++) {
      var sh = meta.shapes[meta.order[i]];
      expect += sh[0] * (sh[1] || 1);
    }
    // a downloaded model must be exactly the size of this model, or it is not
    // this model: refuse it instead of replacing the weights with garbage
    if (bytes !== expect * 4) {
      throw new Error('الأوزان المنزّلة ' + bytes + ' بايت والموديل ' + (expect * 4) +
        ' بايت، فرفضتها والجهاز فضل على أوزانه');
    }
    P = unpackParams(new Float32Array(buf));
    dbPut('weights', { buf: packParams(P).buffer, at: Date.now(), version: version });
  }

  // drop whatever weights this device stored and go back to the bundled
  // phase-1 weights. Used when the pool withdraws a version, and available to
  // him as a button so he is never stuck with a model he cannot fix.
  function resetWeights(notice) {
    try { localStorage.setItem('bodyai.weightsVersion', '0'); } catch (e) {}
    if (notice) { try { localStorage.setItem('bodyai.notice', notice); } catch (e) {} }
    return dbDel('weights').then(function () { location.reload(); });
  }

  window.BODY = { meta: meta, pack: function () { return packParams(P); }, packInt8B64: packInt8B64, fromInt8B64: fromInt8B64, teachOne: sharedTeachOne, applyWeights: applyWeights, resetWeights: resetWeights, fit: fitToContext };

  window.__generate = answerFromWeights;
  window.__teach = teach;
  window.__taught = function () { return taught.length; };
  window.__stats = function () { return { steps: stats.steps, ms: stats.ms, pairs: taught.length, cached: window.__cached }; };
  if (window.Shared && window.Shared.init) { try { window.Shared.init(); } catch (e) {} }

  $('send').disabled = true;
  boot();
})();

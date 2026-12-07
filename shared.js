/*
 * shared.js -- the shared learning pool client.
 *
 * One rule governs this file: it never says something is shared unless the
 * server said so. No badge, no count and no version is invented. When the
 * pool cannot be reached, the panel says the device is on its own weights and
 * keeps working offline.
 *
 * Server contract (fixed):
 *   POST /shared/pairs   {pairs:[{q,a,device}]} -> {ok, added, skipped}
 *   GET  /shared/pairs?since=N -> {ok, pairs:[{q,a,device,ts}], next}
 *   GET  /shared/health  -> {ok, pairs, weightsVersion}
 *   GET  /shared/weights -> {ok, version, meta, b64}
 *   POST /shared/weights {version, meta, b64} -> {ok, version}
 */
(function (root) {
  'use strict';

  var API = 'https://body-ai-api.body-ai.workers.dev';
  var LS_DEV = 'bodyai.device';
  var LS_VER = 'bodyai.weightsVersion';
  var LS_SINCE = 'bodyai.poolSince';

  var state = {
    reachable: false,
    pairs: 0,
    poolVersion: 0,
    localVersion: 0,
    lastCheck: 0,
    lastError: '',
    busy: false,
    pendingWeights: 0
  };

  function $(id) { return document.getElementById(id); }
  function lsGet(k) { try { return localStorage.getItem(k) || ''; } catch (e) { return ''; } }
  function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }

  function deviceId() {
    var d = lsGet(LS_DEV);
    if (!d) {
      d = 'd' + Math.random().toString(36).slice(2, 10);
      lsSet(LS_DEV, d);
    }
    return d;
  }

  function api(path, opts) {
    return fetch(API + path, opts).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) {
          var e = new Error(path.split('?')[0] + ' ' + r.status);
          e.status = r.status;
          e.body = j;
          throw e;
        }
        return j;
      });
    });
  }

  var SKIP_DEVICES = ['worker-smoke-test', 'app-v1'];

  function nowAr() {
    var d = new Date();
    function two(n) { return (n < 10 ? '0' : '') + n; }
    return two(d.getHours()) + ':' + two(d.getMinutes());
  }

  // ------------------------------------------------------------------ render
  function render() {
    var box = $('shared-state');
    if (!box) return;
    var lines = [];
    if (state.reachable) {
      lines.push('المخزن المشترك شغال: فيه ' + state.pairs + ' زوج متعلّم.');
      lines.push('نسخة الأوزان في المخزن: ' + (state.poolVersion ? 'v' + state.poolVersion : 'لسه مفيش'));
      lines.push('نسخة الأوزان على الجهاز: ' + (state.localVersion ? 'v' + state.localVersion : 'أوزان المرحلة الأولى'));
      if (state.pendingWeights > state.localVersion) {
        lines.push('فيه أوزان أحدث (v' + state.pendingWeights + ') نزلت خلاص: اعمل تحديث للصفحة عشان تشتغل بيها.');
      }
    } else {
      lines.push('المخزن المشترك مش متاح دلوقتي' + (state.lastError ? ' (' + state.lastError + ')' : '') + '.');
      lines.push('الجهاز شغال على أوزانه لوحده، وكل حاجة اتعلمتها محفوظة عليه. لما النت يرجع هحاول تاني.');
    }
    if (state.lastCheck) lines.push('آخر محاولة: ' + nowAr() + '.');
    box.textContent = lines.join('\n');
    box.className = 'status' + (state.reachable ? '' : ' bad');
    box.style.whiteSpace = 'pre-line';

    var btn = $('shared-train');
    if (btn) {
      btn.disabled = state.busy || !state.reachable;
      btn.textContent = state.busy ? 'بيدرّب…' : 'درّب على كل اللي في المخزن';
    }
  }

  function say(msg, bad) {
    var el = $('shared-status');
    if (!el) return;
    el.textContent = msg;
    el.className = 'status' + (bad ? ' bad' : '');
  }

  // ------------------------------------------------------------------ health
  function refresh() {
    return api('/shared/health').then(function (j) {
      state.reachable = !!j.ok;
      state.pairs = j.pairs || 0;
      state.poolVersion = j.weightsVersion || 0;
      state.lastError = '';
      state.lastCheck = Date.now();
      render();
      return j;
    }).catch(function (e) {
      state.reachable = false;
      state.lastError = String(e && e.message || e);
      state.lastCheck = Date.now();
      render();
      throw e;
    });
  }

  // --------------------------------------------------- send a taught pair up
  // Called only after the pair really trained on this device. A trimmed or
  // unconverged pair is never sent as if it had been taught.
  function afterTeach(rec, trimmed, converged) {
    if (!rec || !rec.q || !rec.a) return Promise.resolve({ sent: false, why: 'empty' });
    if (trimmed) {
      say('الزوج ده اتقص عشان أطول من الذاكرة، فمتشاركش. عشان ينتشر على الأجهزة التانية لازم يكون أقصر.', true);
      return Promise.resolve({ sent: false, why: 'trimmed' });
    }
    if (!converged) {
      say('الزوج اتدرب بس الخسارة لسه عالية (' + (rec.lossAfter || 0).toFixed(4) + ')، فمشاركتش. قصّره وجرب تاني.', true);
      return Promise.resolve({ sent: false, why: 'not-converged' });
    }
    var body = { pairs: [{ q: rec.q, a: rec.a, device: deviceId() }] };
    return api('/shared/pairs', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body)
    }).then(function (j) {
      if (!j.ok) throw new Error(j.error || 'رفض');
      say('اترفع للمخزن المشترك (' + (j.added || 0) + ' جديد، ' + (j.skipped || 0) + ' كان موجود). ' +
          'بيظهر على الأجهزة التانية خلال دقيقة تقريبًا.');
      refresh().catch(function () {});
      return { sent: true, added: j.added || 0, skipped: j.skipped || 0 };
    }).catch(function (e) {
      say('الرفع فشل (' + String(e && e.message || e) + '). الزوج محفوظ على جهازك بس، مش متشارك.', true);
      return { sent: false, why: 'upload-failed', error: String(e && e.message || e) };
    });
  }

  // ------------------------------------------------------------- weights sync
  function b64ToBuf(b64) {
    var s = atob(b64), u = new Uint8Array(s.length);
    for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }

  function bufToB64(buf) {
    var u = new Uint8Array(buf), parts = [], CH = 0x8000, i;
    for (i = 0; i < u.length; i += CH) {
      parts.push(String.fromCharCode.apply(null, u.subarray(i, i + CH)));
    }
    return btoa(parts.join(''));
  }

  // on load: is there a newer model than the one this device runs?
  function checkWeights() {
    return api('/shared/weights').then(function (j) {
      if (!j || !j.ok) return { updated: false };
      var local = parseInt(lsGet(LS_VER) || '0', 10);
      state.localVersion = local;
      state.poolVersion = j.version || 0;

      // nothing published (version 0, null weights) is a normal state: keep
      // what this device has and say nothing alarming
      if (!j.version || !j.weights) {
        if (local > 0 && root.BODY && root.BODY.resetWeights) {
          lsSet(LS_VER, '0');
          root.BODY.resetWeights('الأوزان اللي كانت على جهازك كانت من نسخة سحبتها الخدمة، فشلتها ورجّعتك لأوزان المرحلة الأولى. اللي علّمته محفوظ في قائمة الأزواج ومش ضايع.');
          return { updated: false, withdrawn: local };
        }
        render();
        return { updated: false, empty: true, version: 0 };
      }

      if (j.version > local && root.BODY && root.BODY.applyWeights) {
        var buf = root.BODY.fromInt8B64 ? root.BODY.fromInt8B64(j.weights, j.meta || null) : null;
        if (!buf) {
          say('نسخة الأوزان اللي في المخزن شكلها مش مطابق للموديل ده (المفروض ' + (root.BODY.meta ? root.BODY.meta.n_params : '؟') + ' بايت)، فرفضتها والجهاز فضل على أوزانه.', true);
          return;
        }
        root.BODY.applyWeights(buf, j.version);
        lsSet(LS_VER, String(j.version));
        state.pendingWeights = j.version;
        render();
        return { updated: true, version: j.version };
      }
      render();
      return { updated: false, version: j.version };
    }).catch(function (e) {
      say('مش هطبّق أوزان جديدة: ' + String(e && e.message || e), true);
      return { updated: false, rejected: String(e && e.message || e) };
    });
  }

  // --------------------------------------------------------------- train all
  // Pull the whole pool, train the model on every pair inside the existing Web
  // Worker (one pair at a time, the page stays alive), then upload the result
  // with a version higher than the pool's, so it is traceable and reversible.
  function trainAll() {
    if (state.busy) return Promise.resolve({ ok: false, why: 'busy' });
    if (!root.BODY) { say('المدرب مش جاهز لسه.', true); return Promise.resolve({ ok: false }); }
    state.busy = true;
    render();
    var t0 = Date.now();
    var done = 0, total = 0, sumSteps = 0, firstLoss = null, lastLoss = null;
    var collected = [];
    function page(since) {
      return api('/shared/pairs?since=' + since).then(function (j) {
        if (!j.ok) throw new Error('pull failed');
        (j.pairs || []).forEach(function (p) {
          if (p && p.q && p.a && SKIP_DEVICES.indexOf(p.device) < 0) collected.push(p);
        });
        if (j.more) return page(typeof j.next === 'number' ? j.next : (j.count || collected.length));
      });
    }
    return page(0).then(function () {
      var pairs = collected;
      total = pairs.length;
      if (!total) { throw new Error('المخزن فاضي، مفيش حاجة أدرّب عليها'); }
      var chain = Promise.resolve();
      pairs.forEach(function (p) {
        chain = chain.then(function () {
          say('بدرّب ' + (done + 1) + ' من ' + total + ': ' + p.q);
          return root.BODY.teachOne(p.q, p.a, function (m) {
            say('بدرّب ' + (done + 1) + ' من ' + total + ' · خطوة ' + m.steps + ' · خسارة ' + m.loss.toFixed(4));
          }).then(function (m) {
            done++;
            sumSteps += m.steps;
            if (firstLoss === null) firstLoss = m.before;
            lastLoss = m.after;
          });
        });
      });
      return chain;
    }).then(function () {
      var b64 = root.BODY.packInt8B64 ? root.BODY.packInt8B64() : bufToB64(root.BODY.pack());
      var pubMeta = root.BODY.meta || null;
      var note = 'app ' + deviceId() + ' · ' + done + ' زوج · ' + sumSteps + ' خطوة';
      say('خلصت التدريب على ' + done + ' زوج (' + sumSteps + ' خطوة). برفع الأوزان…');
      function push(version) {
        return api('/shared/weights', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ version: version, weights: b64, meta: pubMeta, note: note })
        }).catch(function (e) {
          if (e.status === 409 && e.body && e.body.current) return push(e.body.current + 1);
          throw e;
        });
      }
      return push(Math.max(state.poolVersion, state.localVersion, 0) + 1).then(function (w) {
        if (!w.ok) throw new Error(w.error || 'upload rejected');
        lsSet(LS_VER, String(w.version));
        lsSet(LS_SINCE, String(total));
        state.localVersion = w.version;
        state.poolVersion = w.version;
        say('اترفعت الأوزان v' + w.version + ' (' + done + ' زوج، ' + sumSteps + ' خطوة، ' +
            Math.round((Date.now() - t0) / 1000) + ' ثانية، خسارة ' +
            (firstLoss === null ? '—' : firstLoss.toFixed(4)) + ' → ' +
            (lastLoss === null ? '—' : lastLoss.toFixed(4)) + '). الأجهزة التانية هتنزلها لما تفتح.');
        return { ok: true, version: w.version, pairs: done, steps: sumSteps };
      });
    }).catch(function (e) {
      say('التدريب المشترك وقف: ' + String(e && e.message || e), true);
      return { ok: false, error: String(e && e.message || e) };
    }).then(function (r) {
      state.busy = false;
      refresh().catch(function () {});
      render();
      return r;
    });
  }

  function init() {
    var notice = lsGet('bodyai.notice');
    if (notice) { try { localStorage.removeItem('bodyai.notice'); } catch (e) {} say(notice); }
    state.localVersion = parseInt(lsGet(LS_VER) || '0', 10);
    render();
    refresh().then(checkWeights).catch(function () {});
    var btn = $('shared-train');
    if (btn) btn.addEventListener('click', function () { trainAll(); });
    var rs = $('shared-reset');
    if (rs) rs.addEventListener('click', function () {
      if (root.BODY && root.BODY.resetWeights) {
        root.BODY.resetWeights('رجّعت أوزان المرحلة الأولى. اللي علّمته محفوظ في قائمة الأزواج.');
      }
    });
    var re = $('shared-refresh');
    if (re) re.addEventListener('click', function () {
      say('بسأل المخزن…');
      refresh().then(function () { say('المخزن رد.'); }).catch(function () { say('المخزن مش متاح دلوقتي.', true); });
    });
  }

  // shared.js loads after app.js, so the app's own init call finds nothing.
  // Start here instead, once the DOM is there.
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { setTimeout(init, 0); });
  } else {
    setTimeout(init, 0);
  }

  root.Shared = {
    init: init,
    state: function () { return state; },
    refresh: refresh,
    checkWeights: checkWeights,
    afterTeach: afterTeach,
    trainAll: trainAll,
    deviceId: deviceId,
    bufToB64: bufToB64
  };
})(window);

/*
 * trainer.js -- real training inside the page.
 *
 * This is a hand-written forward AND backward pass for the same 103,936
 * parameter Transformer as model.js, in float32, plus Adam. Nothing here is a
 * lookup table: teach() runs gradient descent on the actual weights, and the
 * reply afterwards comes out of those weights.
 *
 * Layout: every tensor is a flat Float32Array, row major, batch size 1.
 */
(function (root, factory) {
  var api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Trainer = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var GELU_C = Math.sqrt(2 / Math.PI);

  function gelu(x) {
    var t = Math.tanh(GELU_C * (x + 0.044715 * x * x * x));
    return 0.5 * x * (1 + t);
  }
  function geluGrad(x) {
    var t = Math.tanh(GELU_C * (x + 0.044715 * x * x * x));
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GELU_C * (1 + 3 * 0.044715 * x * x);
  }

  // y = x @ W  (n x k) @ (k x m) -> (n x m)
  function matmul(x, W, n, k, m, out) {
    out = out || new Float32Array(n * m);
    out.fill(0);
    for (var i = 0; i < n; i++) {
      var xb = i * k, ob = i * m;
      for (var p = 0; p < k; p++) {
        var xv = x[xb + p];
        if (xv === 0) continue;
        var wb = p * m;
        for (var j = 0; j < m; j++) out[ob + j] += xv * W[wb + j];
      }
    }
    return out;
  }

  // out = x^T @ y  (n x k)^T @ (n x m) -> (k x m)
  function matmulTA(x, y, n, k, m, out) {
    out = out || new Float32Array(k * m);
    out.fill(0);
    for (var i = 0; i < n; i++) {
      var xb = i * k, yb = i * m;
      for (var p = 0; p < k; p++) {
        var xv = x[xb + p];
        if (xv === 0) continue;
        var ob = p * m;
        for (var j = 0; j < m; j++) out[ob + j] += xv * y[yb + j];
      }
    }
    return out;
  }

  // y = x @ W^T  (n x k) @ (m x k)^T -> (n x m)
  function matmulBT(x, W, n, k, m, out) {
    out = out || new Float32Array(n * m);
    for (var i = 0; i < n; i++) {
      var xb = i * k, ob = i * m;
      for (var j = 0; j < m; j++) {
        var wb = j * k, acc = 0;
        for (var p = 0; p < k; p++) acc += x[xb + p] * W[wb + p];
        out[ob + j] = acc;
      }
    }
    return out;
  }

  function addBias(x, b, n, m) {
    for (var i = 0; i < n; i++) {
      var ob = i * m;
      for (var j = 0; j < m; j++) x[ob + j] += b[j];
    }
  }

  function lnForward(x, g, b, T, D, a, xhat, rstd) {
    for (var t = 0; t < T; t++) {
      var base = t * D, i, mu = 0;
      for (i = 0; i < D; i++) mu += x[base + i];
      mu /= D;
      var v = 0, d;
      for (i = 0; i < D; i++) { d = x[base + i] - mu; v += d * d; }
      v /= D;
      var r = 1 / Math.sqrt(v + 1e-5);
      rstd[t] = r;
      for (i = 0; i < D; i++) {
        var xh = (x[base + i] - mu) * r;
        xhat[base + i] = xh;
        a[base + i] = xh * g[i] + b[i];
      }
    }
  }

  function lnBackward(dy, g, xhat, rstd, T, D, dx, dg, db) {
    for (var t = 0; t < T; t++) {
      var base = t * D, i, sum1 = 0, sum2 = 0, r = rstd[t];
      for (i = 0; i < D; i++) {
        var dyv = dy[base + i];
        dg[i] += dyv * xhat[base + i];
        db[i] += dyv;
        var dxh = dyv * g[i];
        sum1 += dxh;
        sum2 += dxh * xhat[base + i];
      }
      for (i = 0; i < D; i++) {
        var dxh2 = dy[base + i] * g[i];
        dx[base + i] = (r / D) * (D * dxh2 - sum1 - xhat[base + i] * sum2);
      }
    }
  }

  function cfgOf(cfg) {
    return {
      V: cfg.vocab_size, D: cfg.d_model, nh: cfg.n_heads, hd: cfg.d_model / cfg.n_heads,
      L: cfg.n_layers, F: cfg.d_ff, ctx: cfg.ctx
    };
  }

  // ---------------------------------------------------------------- forward
  function forward(P, cfg, ids, targets) {
    var c = cfgOf(cfg), T = ids.length, D = c.D, V = c.V, F = c.F, nh = c.nh, hd = c.hd, L = c.L;
    var h = new Float32Array(T * D), t, d, i;
    for (t = 0; t < T; t++) {
      var base = t * D, eb = ids[t] * D;
      for (d = 0; d < D; d++) h[base + d] = P.tok_emb[eb + d] + P.pos_emb[base + d];
    }

    var layers = [];
    for (i = 0; i < L; i++) {
      var k = 'b' + i + '.';
      var a = new Float32Array(T * D), xhat1 = new Float32Array(T * D), rstd1 = new Float32Array(T);
      lnForward(h, P[k + 'ln1.g'], P[k + 'ln1.b'], T, D, a, xhat1, rstd1);

      var qkv = matmul(a, P[k + 'Wqkv'], T, D, 3 * D);
      addBias(qkv, P[k + 'bqkv'], T, 3 * D);

      var att = new Float32Array(nh * T * T), outm = new Float32Array(T * D);
      var scale = 1 / Math.sqrt(hd);
      for (var hh = 0; hh < nh; hh++) {
        var off = hh * hd;
        for (t = 0; t < T; t++) {
          var rowBase = (hh * T + t) * T, mx = -1e30, s;
          for (s = 0; s <= t; s++) {
            var dot = 0, qb = t * 3 * D + off, kb = s * 3 * D + D + off;
            for (d = 0; d < hd; d++) dot += qkv[qb + d] * qkv[kb + d];
            dot *= scale;
            att[rowBase + s] = dot;
            if (dot > mx) mx = dot;
          }
          var sum = 0;
          for (s = 0; s <= t; s++) { var e = Math.exp(att[rowBase + s] - mx); att[rowBase + s] = e; sum += e; }
          for (s = 0; s <= t; s++) att[rowBase + s] /= sum;
          for (s = t + 1; s < T; s++) att[rowBase + s] = 0;
        }
        for (t = 0; t < T; t++) {
          var ob = t * D + off, rb = (hh * T + t) * T, ss;
          for (ss = 0; ss <= t; ss++) {
            var av = att[rb + ss];
            if (av === 0) continue;
            var vb = ss * 3 * D + 2 * D + off;
            for (d = 0; d < hd; d++) outm[ob + d] += av * qkv[vb + d];
          }
        }
      }

      var y = matmul(outm, P[k + 'Wo'], T, D, D);
      addBias(y, P[k + 'bo'], T, D);
      for (t = 0; t < T * D; t++) h[t] += y[t];

      var m2 = new Float32Array(T * D), xhat2 = new Float32Array(T * D), rstd2 = new Float32Array(T);
      lnForward(h, P[k + 'ln2.g'], P[k + 'ln2.b'], T, D, m2, xhat2, rstd2);
      var pre = matmul(m2, P[k + 'W1'], T, D, F);
      addBias(pre, P[k + 'b1'], T, F);
      var f1 = new Float32Array(T * F);
      for (t = 0; t < T * F; t++) f1[t] = gelu(pre[t]);
      var g = matmul(f1, P[k + 'W2'], T, F, D);
      addBias(g, P[k + 'b2'], T, D);
      for (t = 0; t < T * D; t++) h[t] += g[t];

      layers.push({ a: a, xhat1: xhat1, rstd1: rstd1, qkv: qkv, att: att, outm: outm, m2: m2, xhat2: xhat2, rstd2: rstd2, pre: pre, f1: f1, hIn: null });
    }

    var hf = new Float32Array(T * D), xhatf = new Float32Array(T * D), rstdff = new Float32Array(T);
    lnForward(h, P['lnf.g'], P['lnf.b'], T, D, hf, xhatf, rstdff);

    var logits = matmulBT(hf, P.tok_emb, T, D, V);   // weight tying: (T,D) @ (V,D)^T

    var loss = null;
    if (targets) {
      var total = 0, count = 0;
      for (t = 0; t < T; t++) {
        if (targets[t] < 0) continue;
        var lb = t * V, mx2 = -1e30, vv;
        for (vv = 0; vv < V; vv++) if (logits[lb + vv] > mx2) mx2 = logits[lb + vv];
        var se = 0;
        for (vv = 0; vv < V; vv++) se += Math.exp(logits[lb + vv] - mx2);
        var logz = mx2 + Math.log(se);
        total += logz - logits[lb + targets[t]];
        count++;
      }
      loss = count ? total / count : 0;
    }

    return { logits: logits, loss: loss, cache: { ids: ids, targets: targets, T: T, layers: layers, hf: hf, logits: logits, xhatf: xhatf, rstdff: rstdff, h: h } };
  }

  // --------------------------------------------------------------- backward
  function backward(P, cfg, cache) {
    var c = cfgOf(cfg), T = cache.T, D = c.D, V = c.V, F = c.F, nh = c.nh, hd = c.hd, L = c.L;
    var ids = cache.ids, targets = cache.targets;
    var grads = {};
    for (var name in P) grads[name] = new Float32Array(P[name].length);

    // d loss / d logits  = (softmax - onehot) / count, only where mask is set
    var count = 0, t, d, i;
    for (t = 0; t < T; t++) if (targets[t] >= 0) count++;
    if (!count) return grads;
    var dlogits = new Float32Array(T * V);
    for (t = 0; t < T; t++) {
      if (targets[t] < 0) continue;
      var lb = t * V, mx = -1e30, vv;
      for (vv = 0; vv < V; vv++) if (cache.logits[lb + vv] > mx) mx = cache.logits[lb + vv];
      var se = 0;
      for (vv = 0; vv < V; vv++) { var e = Math.exp(cache.logits[lb + vv] - mx); dlogits[lb + vv] = e; se += e; }
      for (vv = 0; vv < V; vv++) dlogits[lb + vv] /= se;
      dlogits[lb + targets[t]] -= 1;
      for (vv = 0; vv < V; vv++) dlogits[lb + vv] /= count;
    }

    // tied output layer: dW = dlogits^T @ hf ; dhf = dlogits @ tok_emb
    matmulTA(dlogits, cache.hf, T, V, D, grads.tok_emb);
    var dhf = matmul(dlogits, P.tok_emb, T, V, D);
    var dh = new Float32Array(T * D);
    lnBackward(dhf, P['lnf.g'], cache.xhatf, cache.rstdff, T, D, dh, grads['lnf.g'], grads['lnf.b']);

    for (i = L - 1; i >= 0; i--) {
      var k = 'b' + i + '.', lc = cache.layers[i];

      // ---- feed forward block (residual): h_out = h_in + gelu(m2 W1 + b1) W2 + b2
      matmulTA(lc.f1, dh, T, F, D, grads[k + 'W2']);
      for (t = 0; t < T; t++) for (d = 0; d < D; d++) grads[k + 'b2'][d] += dh[t * D + d];
      var df1 = matmulBT(dh, P[k + 'W2'], T, D, F);      // (T,F) = dh @ W2^T
      var dpre = new Float32Array(T * F);
      for (t = 0; t < T * F; t++) dpre[t] = df1[t] * geluGrad(lc.pre[t]);
      matmulTA(lc.m2, dpre, T, D, F, grads[k + 'W1']);
      for (t = 0; t < T; t++) for (var f = 0; f < F; f++) grads[k + 'b1'][f] += dpre[t * F + f];
      var dm2 = matmulBT(dpre, P[k + 'W1'], T, F, D);
      var dln2 = new Float32Array(T * D);
      lnBackward(dm2, P[k + 'ln2.g'], lc.xhat2, lc.rstd2, T, D, dln2, grads[k + 'ln2.g'], grads[k + 'ln2.b']);
      for (t = 0; t < T * D; t++) dh[t] += dln2[t];

      // ---- attention block (residual): h_out = h_in + attn(ln1(h_in)) Wo + bo
      matmulTA(lc.outm, dh, T, D, D, grads[k + 'Wo']);
      for (t = 0; t < T; t++) for (d = 0; d < D; d++) grads[k + 'bo'][d] += dh[t * D + d];
      var doutm = matmulBT(dh, P[k + 'Wo'], T, D, D);    // (T,D) = dh @ Wo^T
      var dqkv = new Float32Array(T * 3 * D);
      var scale = 1 / Math.sqrt(hd);
      for (var hh = 0; hh < nh; hh++) {
        var off = hh * hd;
        for (t = 0; t < T; t++) {
          var rb = (hh * T + t) * T, s;
          // datt[s] = dout . v[s] ; dv[s] += att[s] * dout
          var datt = new Float32Array(t + 1), dsum = 0, dd;
          for (s = 0; s <= t; s++) {
            var dot = 0, ob = t * D + off, vb = s * 3 * D + 2 * D + off;
            for (dd = 0; dd < hd; dd++) dot += doutm[ob + dd] * lc.qkv[vb + dd];
            datt[s] = dot;
            var av = lc.att[rb + s];
            dsum += dot * av;
            for (dd = 0; dd < hd; dd++) dqkv[vb + dd] += av * doutm[ob + dd];
          }
          var dsco = new Float32Array(t + 1);
          for (s = 0; s <= t; s++) dsco[s] = lc.att[rb + s] * (datt[s] - dsum) * scale;
          var qb2 = t * 3 * D + off;
          for (s = 0; s <= t; s++) {
            var kb = s * 3 * D + D + off;
            for (dd = 0; dd < hd; dd++) {
              dqkv[qb2 + dd] += dsco[s] * lc.qkv[kb + dd];
              dqkv[kb + dd] += dsco[s] * lc.qkv[qb2 + dd];
            }
          }
        }
      }
      matmulTA(lc.a, dqkv, T, D, 3 * D, grads[k + 'Wqkv']);
      for (t = 0; t < T; t++) for (d = 0; d < 3 * D; d++) grads[k + 'bqkv'][d] += dqkv[t * 3 * D + d];
      var da = matmulBT(dqkv, P[k + 'Wqkv'], T, 3 * D, D);
      var dln1 = new Float32Array(T * D);
      lnBackward(da, P[k + 'ln1.g'], lc.xhat1, lc.rstd1, T, D, dln1, grads[k + 'ln1.g'], grads[k + 'ln1.b']);
      for (t = 0; t < T * D; t++) dh[t] += dln1[t];
    }

    // ---- embeddings
    for (t = 0; t < T; t++) {
      var pb = t * D;
      for (d = 0; d < D; d++) grads.pos_emb[pb + d] += dh[pb + d];
      var eb = ids[t] * D;
      for (d = 0; d < D; d++) grads.tok_emb[eb + d] += dh[pb + d];
    }
    return grads;
  }

  // ------------------------------------------------------------------ Adam
  function Adam(params, lr) {
    this.lr = lr;
    this.t = 0;
    this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8;
    this.m = {}; this.v = {};
    for (var n in params) { this.m[n] = new Float32Array(params[n].length); this.v[n] = new Float32Array(params[n].length); }
  }
  Adam.prototype.step = function (params, grads, clip) {
    this.t++;
    var norm = 0, n, i;
    for (n in grads) { var gg = grads[n]; for (i = 0; i < gg.length; i++) norm += gg[i] * gg[i]; }
    norm = Math.sqrt(norm);
    var sc = (clip && norm > clip) ? clip / (norm + 1e-12) : 1;
    var bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
    for (n in params) {
      var p = params[n], g = grads[n], m = this.m[n], v = this.v[n];
      for (i = 0; i < p.length; i++) {
        var gi = g[i] * sc;
        m[i] = this.b1 * m[i] + (1 - this.b1) * gi;
        v[i] = this.b2 * v[i] + (1 - this.b2) * gi * gi;
        p[i] -= this.lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + this.eps);
      }
    }
    return norm;
  };

  // ------------------------------------------------------------ one step
  // One Adam step over a batch of examples (the correction plus replays of
  // everything taught before, so old answers are not wiped out).
  function trainStep(P, cfg, examples, opt, clip) {
    var names = Object.keys(P), sum = {}, i, n;
    for (i = 0; i < names.length; i++) sum[names[i]] = new Float32Array(P[names[i]].length);
    var totalLoss = 0;
    for (var e = 0; e < examples.length; e++) {
      var ex = examples[e];
      var res = forward(P, cfg, ex.ids, ex.targets);
      totalLoss += res.loss;
      var g = backward(P, cfg, res.cache);
      for (i = 0; i < names.length; i++) {
        var nm = names[i], gg = g[nm], ss = sum[nm];
        for (n = 0; n < gg.length; n++) ss[n] += gg[n];
      }
    }
    var inv = 1 / examples.length;
    for (i = 0; i < names.length; i++) {
      var a = sum[names[i]];
      for (n = 0; n < a.length; n++) a[n] *= inv;
    }
    opt.step(P, sum, clip);
    return totalLoss / examples.length;
  }

  // build a training example: the question, then the answer the owner wants,
  // then a newline that teaches the model where to stop.
  function makeExample(tok, prompt, answer) {
    var pIds = tok.encode(prompt);
    var text = prompt + ' ' + answer;
    var ids = tok.encode(text).concat([10]);
    var pLen = pIds.length;
    if (ids.length < pLen + 2) ids = tok.encode(prompt + ' ' + answer + '\n');
    return { ids: ids, targets: makeTargets(ids, pLen), promptIds: pIds, prompt: prompt, answer: answer };
  }

  // -------------------------------------------------------------- sampling
  function argmax(a, from, n) {
    var best = 0, bv = -1e30;
    for (var i = 0; i < n; i++) if (a[from + i] > bv) { bv = a[from + i]; best = i; }
    return best;
  }

  function sample(logits, offset, V, temp, topK, rng) {
    if (!temp || temp <= 0) return argmax(logits, offset, V);
    var idx = [], i;
    for (i = 0; i < V; i++) idx.push(i);
    idx.sort(function (a, b) { return logits[offset + b] - logits[offset + a]; });
    var keep = idx.slice(0, Math.min(topK || V, V));
    var mx = -1e30;
    for (i = 0; i < keep.length; i++) if (logits[offset + keep[i]] > mx) mx = logits[offset + keep[i]];
    var probs = [], sum = 0;
    for (i = 0; i < keep.length; i++) { var e = Math.exp((logits[offset + keep[i]] - mx) / temp); probs.push(e); sum += e; }
    var r = rng() * sum, acc = 0;
    for (i = 0; i < keep.length; i++) { acc += probs[i]; if (r <= acc) return keep[i]; }
    return keep[keep.length - 1];
  }

  // generate from a token list; returns new ids
  function generate(P, cfg, ids, maxNew, temp, topK, rng, stopId) {
    var out = ids.slice(), ctx = cfg.ctx, produced = [];
    for (var step = 0; step < maxNew; step++) {
      var window = out.length > ctx ? out.slice(out.length - ctx) : out;
      var res = forward(P, cfg, window, null);
      var T = window.length, V = cfg.vocab_size;
      var nxt = sample(res.logits, (T - 1) * V, V, temp, topK, rng || Math.random);
      out.push(nxt);
      produced.push(nxt);
      if (stopId !== undefined && stopId !== null && nxt === stopId) break;
    }
    return produced;
  }

  // targets[t] = the token position t must predict, or -1 to ignore it.
  // The first `firstTarget` tokens are context only (the question), the rest
  // are the answer we want the model to produce.
  function makeTargets(ids, firstTarget) {
    var T = ids.length, out = new Int32Array(T);
    for (var t = 0; t < T; t++) out[t] = (t >= firstTarget - 1 && t < T - 1) ? ids[t + 1] : -1;
    return out;
  }

  // score one fixed sequence: mean cross entropy over the answer positions
  function scoreSequence(P, cfg, ids, targets) {
    var res = forward(P, cfg, ids, targets);
    return res.loss;
  }

  function cloneParams(P) {
    var out = {};
    for (var n in P) out[n] = new Float32Array(P[n]);
    return out;
  }

  function paramCount(P) {
    var n = 0;
    for (var k in P) n += P[k].length;
    return n;
  }

  return {
    forward: forward, backward: backward, Adam: Adam, generate: generate,
    scoreSequence: scoreSequence, makeTargets: makeTargets, trainStep: trainStep, makeExample: makeExample, cloneParams: cloneParams, paramCount: paramCount,
    sample: sample, matmul: matmul, matmulTA: matmulTA, matmulBT: matmulBT, gelu: gelu
  };
});

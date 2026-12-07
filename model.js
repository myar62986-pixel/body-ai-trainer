/*
 * model.js -- the phase-1 brain, running in the browser.
 *
 * This is a direct port of the NumPy model that was trained: same layers,
 * same weights (quantised to int8 with a per-tensor scale, then expanded back
 * to float32 here), same byte-level BPE tokenizer. Nothing is trained in the
 * browser and nothing is downloaded from a model hub: the numbers in
 * weights.json are the numbers that came out of the 1000-step run.
 */
(function (root, factory) {
  var api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.BrainKit = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function b64ToBytes(b64) {
    if (typeof atob === 'function') {
      var s = atob(b64), u = new Uint8Array(s.length);
      for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      return u;
    }
    var buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  function bytesToInt8(b64) {
    var u8 = b64ToBytes(b64);
    return new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength);
  }

  // meta carries, for one model, the byte offset and scale of every tensor
  function buildTensors(meta, i8, which) {
    var T = {}, off = meta.offsets[which], sc = meta.scales[which];
    for (var name in off) {
      var start = off[name][0], n = off[name][1], scale = sc[name];
      var f = new Float32Array(n);
      for (var i = 0; i < n; i++) f[i] = i8[start + i] * scale;
      T[name] = f;
    }
    return T;
  }

  // ---------------------------------------------------------------- tokenizer
  function Tokenizer(spec) {
    this.merges = spec.merges;
    this.vocabSize = spec.vocab_size;
    this.ranks = new Map();
    for (var i = 0; i < this.merges.length; i++) {
      this.ranks.set(this.merges[i][0] * 1024 + this.merges[i][1], i);
    }
    this.expandCache = [];
    this.enc = new TextEncoder();
    this.dec = new TextDecoder('utf-8');
  }

  Tokenizer.prototype._expand = function (id) {
    var cached = this.expandCache[id];
    if (cached) return cached;
    var out;
    if (id < 256) {
      out = new Uint8Array([id]);
    } else {
      var m = this.merges[id - 256];
      var a = this._expand(m[0]), b = this._expand(m[1]);
      out = new Uint8Array(a.length + b.length);
      out.set(a, 0);
      out.set(b, a.length);
    }
    this.expandCache[id] = out;
    return out;
  };

  Tokenizer.prototype._mergeAll = function (ids, a, b, newId) {
    var out = [];
    for (var i = 0; i < ids.length;) {
      if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(newId); i += 2; }
      else { out.push(ids[i]); i += 1; }
    }
    return out;
  };

  Tokenizer.prototype._encodeChunk = function (ids) {
    ids = ids.slice();
    while (ids.length >= 2) {
      var best = null, bestRank = null;
      for (var i = 0; i < ids.length - 1; i++) {
        var r = this.ranks.get(ids[i] * 1024 + ids[i + 1]);
        if (r !== undefined && (bestRank === null || r < bestRank)) { bestRank = r; best = [ids[i], ids[i + 1]]; }
      }
      if (best === null) break;
      ids = this._mergeAll(ids, best[0], best[1], 256 + bestRank);
    }
    return ids;
  };

  Tokenizer.prototype.encode = function (text) {
    var out = [];
    var pieces = text.split(' ');
    for (var p = 0; p < pieces.length; p++) {
      var bytes = this.enc.encode(pieces[p]);
      var ids = this._encodeChunk(Array.prototype.slice.call(bytes));
      for (var i = 0; i < ids.length; i++) out.push(ids[i]);
      out.push(32);
    }
    if (out.length) out.pop();
    return out;
  };

  Tokenizer.prototype.decode = function (ids) {
    var total = 0, i, parts = [];
    for (i = 0; i < ids.length; i++) {
      var e = this._expand(ids[i]);
      parts.push(e); total += e.length;
    }
    var all = new Uint8Array(total), off = 0;
    for (i = 0; i < parts.length; i++) { all.set(parts[i], off); off += parts[i].length; }
    return this.dec.decode(all);
  };

  // ------------------------------------------------------------------- model
  function gelu(x) {
    var c = Math.sqrt(2 / Math.PI);
    return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
  }

  function layernorm(x, g, b, out, eps) {
    var D = x.length, mean = 0, i;
    for (i = 0; i < D; i++) mean += x[i];
    mean /= D;
    var v = 0;
    for (i = 0; i < D; i++) { var d = x[i] - mean; v += d * d; }
    v /= D;
    var rstd = 1 / Math.sqrt(v + eps);
    for (i = 0; i < D; i++) out[i] = (x[i] - mean) * rstd * g[i] + b[i];
    return out;
  }

  // out[j] = sum_i a[i] * W[i * outDim + j]   (W is row-major, in x out)
  function matvec(a, W, outDim, out, addBias) {
    for (var j = 0; j < outDim; j++) out[j] = addBias ? addBias[j] : 0;
    var inDim = a.length;
    for (var i = 0; i < inDim; i++) {
      var ai = a[i], row = i * outDim;
      if (ai === 0) continue;
      for (var j2 = 0; j2 < outDim; j2++) out[j2] += ai * W[row + j2];
    }
    return out;
  }

  function Brain(cfg, T) {
    this.cfg = cfg;
    this.T = T;
    this.D = cfg.d_model;
    this.H = cfg.n_heads;
    this.hd = cfg.d_model / cfg.n_heads;
    this.L = cfg.n_layers;
    this.F = cfg.d_ff;
    this.ctx = cfg.ctx;
    this.V = cfg.vocab_size;
    this.reset();
  }

  Brain.prototype.reset = function () {
    this.K = []; this.Vv = [];
    for (var l = 0; l < this.L; l++) {
      var kh = [], vh = [];
      for (var h = 0; h < this.H; h++) {
        kh.push(new Float32Array(this.ctx * this.hd));
        vh.push(new Float32Array(this.ctx * this.hd));
      }
      this.K.push(kh); this.Vv.push(vh);
    }
    this.pos = 0;
    this._a = new Float32Array(this.D);
    this._qkv = new Float32Array(3 * this.D);
    this._out = new Float32Array(this.D);
    this._mlp = new Float32Array(this.F);
    this._g = new Float32Array(this.D);
    this._hf = new Float32Array(this.D);
    this._scores = new Float32Array(this.ctx);
    this.logits = new Float32Array(this.V);
  };

  Brain.prototype.step = function (token) {
    var D = this.D, H = this.H, hd = this.hd, F = this.F, T = this.T;
    var p = this.pos;
    if (p >= this.ctx) throw new Error('position ' + p + ' past context ' + this.ctx);
    var x = new Float32Array(D), i, d, l, h;
    var te = T.tok_emb, pe = T.pos_emb;
    for (i = 0; i < D; i++) x[i] = te[token * D + i] + pe[p * D + i];

    var a = this._a, qkv = this._qkv, out = this._out, mlp = this._mlp, g = this._g;
    for (l = 0; l < this.L; l++) {
      var pre = 'b' + l + '.';
      layernorm(x, T[pre + 'ln1.g'], T[pre + 'ln1.b'], a, 1e-5);
      matvec(a, T[pre + 'Wqkv'], 3 * D, qkv, T[pre + 'bqkv']);

      for (h = 0; h < H; h++) {
        var kbuf = this.K[l][h], vbuf = this.Vv[l][h];
        var qoff = h * hd;
        for (d = 0; d < hd; d++) {
          kbuf[p * hd + d] = qkv[D + qoff + d];
          vbuf[p * hd + d] = qkv[2 * D + qoff + d];
        }
        var max = -1e30, j, s, sc = this._scores, inv = 1 / Math.sqrt(hd);
        for (j = 0; j <= p; j++) {
          s = 0;
          for (d = 0; d < hd; d++) s += qkv[qoff + d] * kbuf[j * hd + d];
          s *= inv; sc[j] = s; if (s > max) max = s;
        }
        var sum = 0;
        for (j = 0; j <= p; j++) { sc[j] = Math.exp(sc[j] - max); sum += sc[j]; }
        for (d = 0; d < hd; d++) {
          var acc = 0;
          for (j = 0; j <= p; j++) acc += sc[j] * vbuf[j * hd + d];
          out[qoff + d] = acc / sum;
        }
      }
      matvec(out, T[pre + 'Wo'], D, g, T[pre + 'bo']);
      for (i = 0; i < D; i++) x[i] += g[i];

      layernorm(x, T[pre + 'ln2.g'], T[pre + 'ln2.b'], a, 1e-5);
      matvec(a, T[pre + 'W1'], F, mlp, T[pre + 'b1']);
      for (i = 0; i < F; i++) mlp[i] = gelu(mlp[i]);
      matvec(mlp, T[pre + 'W2'], D, g, T[pre + 'b2']);
      for (i = 0; i < D; i++) x[i] += g[i];
    }

    var hf = layernorm(x, T['lnf.g'], T['lnf.b'], this._hf, 1e-5);
    var logits = this.logits;
    for (var v = 0; v < this.V; v++) {
      var acc2 = 0, row = v * D;
      for (d = 0; d < D; d++) acc2 += hf[d] * te[row + d];
      logits[v] = acc2;
    }
    this.pos = p + 1;
    return logits;
  };

  Brain.prototype.prefill = function (ids) {
    this.reset();
    var win = ids.slice(-this.ctx), lg = null;
    for (var i = 0; i < win.length; i++) lg = this.step(win[i]);
    return lg;
  };

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function sample(logits, temp, topK, rng) {
    var i, V = logits.length;
    if (temp <= 0) {
      var bi = 0;
      for (i = 1; i < V; i++) if (logits[i] > logits[bi]) bi = i;
      return bi;
    }
    var order = new Array(V);
    for (i = 0; i < V; i++) order[i] = i;
    order.sort(function (x, y) { return logits[y] - logits[x]; });
    var k = Math.min(topK, V), max = logits[order[0]], sum = 0, probs = [];
    for (i = 0; i < k; i++) {
      var pr = Math.exp(logits[order[i]] / temp - max / temp);
      probs.push(pr); sum += pr;
    }
    var r = rng() * sum;
    for (i = 0; i < k; i++) {
      r -= probs[i];
      if (r <= 0) return order[i];
    }
    return order[0];
  }

  // Generate up to maxNew tokens. Returns the produced ids and the elapsed ms.
  Brain.prototype.generate = function (promptIds, opts) {
    opts = opts || {};
    var maxNew = opts.maxNew || 40;
    var temp = opts.temp === undefined ? 0.8 : opts.temp;
    var topK = opts.topK || 40;
    var rng = mulberry32(opts.seed || 12345);
    var out = promptIds.slice(-(this.ctx - maxNew));
    var lg = this.prefill(out);
    var produced = [], t0 = (typeof performance !== 'undefined' ? performance.now() : Date.now());
    for (var i = 0; i < maxNew; i++) {
      var next = sample(lg, temp, topK, rng);
      produced.push(next);
      out.push(next);
      if (this.pos < this.ctx) {
        lg = this.step(next);
      } else {
        lg = this.prefill(out);
      }
    }
    var ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return { ids: produced, ms: ms };
  };

  return {
    Tokenizer: Tokenizer,
    Brain: Brain,
    bytesToInt8: bytesToInt8,
    buildTensors: buildTensors,
    mulberry32: mulberry32,
    sample: sample
  };
});

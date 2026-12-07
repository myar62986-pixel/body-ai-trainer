/* worker.js -- training runs here, off the page's main thread, so the screen
   never freezes. The page sends the tokens, this worker runs the steps in
   short chunks and posts the loss back as it goes. */

importScripts('trainer.js');

var P = null, cfg = null, order = null, anchors = [];

function pack(P, order) {
  var total = 0, i;
  for (i = 0; i < order.length; i++) total += P[order[i]].length;
  var buf = new Float32Array(total), off = 0;
  for (i = 0; i < order.length; i++) {
    buf.set(P[order[i]], off);
    off += P[order[i]].length;
  }
  return buf;
}

function unpack(f32, order, shapes) {
  var p = {}, off = 0;
  for (var i = 0; i < order.length; i++) {
    var name = order[i], sh = shapes[name], n = sh[0] * (sh[1] || 1);
    p[name] = f32.slice(off, off + n);
    off += n;
  }
  return p;
}

self.onmessage = function (e) {
  var m = e.data || {};

  if (m.type === 'init') {
    cfg = m.cfg;
    order = m.order;
    P = unpack(new Float32Array(m.buf), order, m.shapes);
    anchors = (m.anchors || []).map(function (a) {
      return { ids: Int32Array.from(a.ids), targets: Int32Array.from(a.targets) };
    });
    self.postMessage({ type: 'ready' });
    return;
  }

  if (m.type === 'teach') runTeach(m);
};

function runTeach(m) {
  var ex = { ids: Int32Array.from(m.ids), targets: Int32Array.from(m.targets) };
  var replay = (m.replay || []).map(function (r) {
    return { ids: Int32Array.from(r.ids), targets: Int32Array.from(r.targets) };
  });
  var t0 = (self.performance || Date).now();
  var now = function () { return (self.performance || Date).now(); };
  var before, loss;
  try {
    before = Trainer.scoreSequence(P, cfg, ex.ids, ex.targets);
    loss = before;
  } catch (err) {
    self.postMessage({ type: 'failed', error: String(err && err.message || err) });
    return;
  }
  var opt = new Trainer.Adam(P, m.lr);
  var steps = 0;

  function finish() {
    var after = Trainer.scoreSequence(P, cfg, ex.ids, ex.targets);
    var ms = now() - t0;
    var buf = pack(P, order);
    self.postMessage({ type: 'done', buf: buf.buffer, steps: steps, before: before, after: after, ms: ms }, [buf.buffer]);
  }

  function chunk() {
    try {
      // about 100 ms of work per chunk, then hand control back so messages
      // (progress, cancel) are delivered and the page keeps painting
      var until = now() + 100;
      while (steps < m.maxSteps && now() < until) {
        var batch = [ex];
        for (var i = Math.max(0, replay.length - 2); i < replay.length; i++) batch.push(replay[i]);
        if (anchors.length) batch.push(anchors[steps % anchors.length]);
        loss = Trainer.trainStep(P, cfg, batch, opt, 1.0);
        steps++;
      }
      var cur = Trainer.scoreSequence(P, cfg, ex.ids, ex.targets);
      self.postMessage({ type: 'progress', steps: steps, loss: cur, ms: now() - t0 });
      if (cur < 0.01) return finish();
      if (steps >= m.maxSteps || now() - t0 > m.budgetMs) return finish();
      setTimeout(chunk, 0);
    } catch (err) {
      self.postMessage({ type: 'failed', error: String(err && err.message || err), steps: steps });
    }
  }

  chunk();
}

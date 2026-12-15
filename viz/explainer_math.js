/* The arithmetic behind the explainer page -- no DOM, no rendering.
 *
 * Kept separate so it can run under node with nothing attached, which is how
 * explainer_check.py verifies it: the same toy inputs go through layers.py and
 * the two sets of numbers must agree. If this file ever stops matching the
 * repo, that check fails rather than the page quietly teaching the wrong thing.
 *
 * Loads as a plain <script> in the browser (attaches to window.EX) and as a
 * CommonJS module under node.
 */
(function (root) {
  'use strict';

  /* ---------- matrices as arrays of arrays, row-major ---------- */
  const M = {
    zeros: (h, w) => Array.from({ length: h }, () => new Array(w).fill(0)),
    shape: (a) => [a.length, a[0].length],
    map: (a, f) => a.map((r, i) => r.map((v, j) => f(v, i, j))),
    T: (a) => a[0].map((_, j) => a.map((r) => r[j])),
    add: (a, b) => a.map((r, i) => r.map((v, j) => v + b[i][j])),
    addRow: (a, row) => a.map((r) => r.map((v, j) => v + row[j])),
    matmul(a, b) {
      const [n, k] = M.shape(a);
      const m = M.shape(b)[1];
      const out = M.zeros(n, m);
      for (let i = 0; i < n; i++)
        for (let p = 0; p < k; p++) {
          const av = a[i][p];
          if (av === 0) continue;
          for (let j = 0; j < m; j++) out[i][j] += av * b[p][j];
        }
      return out;
    },
  };

  /* =================== shared toy image and filter =================== */

  /* A 5x5 "stroke": bright vertical bar, a little noise either side. */
  const IMG = [
    [0, 0, 3, 0, 0],
    [0, 2, 8, 1, 0],
    [1, 7, 9, 6, 0],
    [0, 3, 8, 2, 0],
    [0, 0, 4, 0, 0],
  ];

  /* Vertical-stroke detector: +2 down the middle, -1 either side. */
  const KER = [
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1],
  ];

  const K = 3, STRIDE = 1, PAD = 0;
  const OH = (IMG.length + 2 * PAD - K) / STRIDE + 1;      // 3
  const OW = (IMG[0].length + 2 * PAD - K) / STRIDE + 1;   // 3

  /* The 3x3 patch feeding output cell (oi, oj). */
  const window3 = (oi, oj) =>
    Array.from({ length: K }, (_, u) =>
      Array.from({ length: K }, (_, v) => IMG[oi * STRIDE + u][oj * STRIDE + v]));

  /* ---- 1. convolution, the obvious way: one output cell at a time ---- */
  function convDirect() {
    const out = M.zeros(OH, OW);
    for (let oi = 0; oi < OH; oi++)
      for (let oj = 0; oj < OW; oj++) {
        const w = window3(oi, oj);
        let s = 0;
        for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) s += w[u][v] * KER[u][v];
        out[oi][oj] = s;
      }
    return out;
  }

  /* ---- 2. im2col, built the way layers.py builds it ----
     Rows are the K*K filter offsets, columns are the OH*OW window positions.
     For a fixed offset (u, v) the pixels beneath it form one regular strided
     slice of the input, so a whole row is filled by a single copy. */
  function im2col() {
    const cols = M.zeros(K * K, OH * OW);
    for (let u = 0; u < K; u++)
      for (let v = 0; v < K; v++)
        for (let oi = 0; oi < OH; oi++)
          for (let oj = 0; oj < OW; oj++)
            cols[u * K + v][oi * OW + oj] = IMG[oi * STRIDE + u][oj * STRIDE + v];
    return cols;
  }

  /* The filter as one row, so the convolution is a single matmul. */
  const kerRow = () => [KER.flat()];

  /* ---- 3. ReLU ---- */
  const relu = (a) => M.map(a, (v) => (v > 0 ? v : 0));
  const reluMask = (a) => M.map(a, (v) => (v > 0 ? 1 : 0));

  /* ---- 4 & 7. max pool, forward and backward ----
     A 4x4 input so a 2x2 pool gives a clean 2x2 answer. Deliberately includes
     a window whose winner is NOT in the obvious corner. */
  const POOL_IN = [
    [1, 7, 2, 0],
    [4, 3, 6, 5],
    [0, 2, 9, 1],
    [8, 3, 4, 2],
  ];
  const POOL = 2;

  /* Window (oi, oj) flattened in the order layers.py flattens it: row-major
     within the window, which is what argmax indexes into. */
  const poolWindow = (oi, oj) => [
    POOL_IN[oi * POOL][oj * POOL], POOL_IN[oi * POOL][oj * POOL + 1],
    POOL_IN[oi * POOL + 1][oj * POOL], POOL_IN[oi * POOL + 1][oj * POOL + 1],
  ];

  function maxPool() {
    const oh = POOL_IN.length / POOL, ow = POOL_IN[0].length / POOL;
    const out = M.zeros(oh, ow), idx = M.zeros(oh, ow);
    for (let oi = 0; oi < oh; oi++)
      for (let oj = 0; oj < ow; oj++) {
        const w = poolWindow(oi, oj);
        let best = 0;
        for (let t = 1; t < w.length; t++) if (w[t] > w[best]) best = t;
        out[oi][oj] = w[best];
        idx[oi][oj] = best;             // which of the four won
      }
    return { out, idx };
  }

  /* The gradient arriving at the pooled output. Distinct values so you can see
     exactly which one lands where. */
  const POOL_DOUT = [
    [1.0, 2.0],
    [3.0, 4.0],
  ];

  /* Backward: each incoming gradient goes to the winner, and nowhere else. */
  function maxPoolBackward() {
    const { idx } = maxPool();
    const dx = M.zeros(POOL_IN.length, POOL_IN[0].length);
    for (let oi = 0; oi < idx.length; oi++)
      for (let oj = 0; oj < idx[0].length; oj++) {
        const t = idx[oi][oj];
        dx[oi * POOL + Math.floor(t / POOL)][oj * POOL + (t % POOL)] = POOL_DOUT[oi][oj];
      }
    return dx;
  }

  /* ---- 5. softmax + cross-entropy ----
     Four classes, and the model's favourite is NOT the right answer, so there
     is a real mistake to correct in bench 6. */
  const LOGITS = [2.0, 0.5, -1.0, 2.6];
  const TRUE_CLASS = 0;

  function softmax(z) {
    const c = Math.max(...z);
    const ex = z.map((v) => Math.exp(v - c));
    const s = ex.reduce((a, b) => a + b, 0);
    return ex.map((v) => v / s);
  }
  function crossEntropy(z, trueClass) {
    const p = softmax(z);
    return { probs: p, loss: -Math.log(p[trueClass]),
             dz: p.map((v, i) => v - (i === trueClass ? 1 : 0)) };
  }

  /* ---- 6. backprop through a tiny 3 -> 2 -> 2 network ----
     Chosen so hidden unit 0 is switched OFF by the ReLU: its gradient row is
     zero on the way back, in two separate places. That is the lesson. */
  const NET = {
    x: [[1, 0, 2]],
    W1: [[0.5, -0.4], [1.0, 0.3], [-0.5, 0.6]],
    b1: [0.2, -0.1],
    W2: [[0.8, -0.6], [-0.3, 0.9]],
    b2: [0.05, 0.0],
    trueClass: 0,
  };

  function netForwardBackward() {
    const { x, W1, b1, W2, b2, trueClass } = NET;
    const z1 = M.addRow(M.matmul(x, W1), b1);
    const mask = reluMask(z1);
    const a1 = relu(z1);
    const z2 = M.addRow(M.matmul(a1, W2), b2);
    const { probs, loss, dz } = crossEntropy(z2[0], trueClass);

    /* N = 1, so the 1/N in SoftmaxCrossEntropy.backward is a no-op here. */
    const dz2 = [dz];
    const dW2 = M.matmul(M.T(a1), dz2);          // a1.T @ dz2
    const db2 = dz2[0].slice();                  // column sums, one row
    const da1 = M.matmul(dz2, M.T(W2));          // dz2 @ W2.T
    const dz1 = M.map(da1, (v, i, j) => v * mask[i][j]);
    const dW1 = M.matmul(M.T(x), dz1);           // x.T @ dz1
    const db1 = dz1[0].slice();
    const dx = M.matmul(dz1, M.T(W1));

    return { z1, mask, a1, z2, probs: [probs], loss,
             dz2, dW2, db2, da1, dz1, dW1, db1, dx };
  }

  /* ---- 8. col2im: overlapping gradients accumulate ----
     The gradient of the convolution's columns, scattered back onto the image.
     Using 1s makes the count visible: each input pixel's total is exactly the
     number of windows that used it. */
  const COL_DOUT = M.map(M.zeros(K * K, OH * OW), () => 1);

  function col2im() {
    const dx = M.zeros(IMG.length, IMG[0].length);
    const steps = [];
    for (let u = 0; u < K; u++)
      for (let v = 0; v < K; v++) {
        for (let oi = 0; oi < OH; oi++)
          for (let oj = 0; oj < OW; oj++)
            dx[oi * STRIDE + u][oj * STRIDE + v] += COL_DOUT[u * K + v][oi * OW + oj];
        steps.push({ u, v, snapshot: dx.map((r) => r.slice()) });
      }
    return { dx, steps };
  }

  /* ---- 9. three optimizers down a ravine ----
     f(w) = 0.5 * (w0^2 + 40 * w1^2): forty times steeper across the valley
     than along it, which is the situation momentum exists for. Sixty steps is
     enough for all three to arrive, which is the point -- they differ in how
     they travel, not in where they end up. Update rules
     are copied from optim.py, sign conventions included. */
  const SURFACE = { a: 1, b: 40, start: [-2.6, 0.9], nSteps: 60 };
  const fLoss = (w) => 0.5 * (SURFACE.a * w[0] * w[0] + SURFACE.b * w[1] * w[1]);
  const fGrad = (w) => [SURFACE.a * w[0], SURFACE.b * w[1]];

  function optimPaths() {
    const n = SURFACE.nSteps;

    /* SGD: theta -= lr * g */
    const sgd = { lr: 0.04, path: [SURFACE.start.slice()] };
    let w = SURFACE.start.slice();
    for (let t = 0; t < n; t++) {
      const g = fGrad(w);
      w = [w[0] - sgd.lr * g[0], w[1] - sgd.lr * g[1]];
      sgd.path.push(w.slice());
    }

    /* Momentum: v = mu*v - lr*g ; theta += v  (v carries the minus) */
    const mom = { lr: 0.04, mu: 0.9, path: [SURFACE.start.slice()] };
    w = SURFACE.start.slice();
    let v = [0, 0];
    for (let t = 0; t < n; t++) {
      const g = fGrad(w);
      v = [mom.mu * v[0] - mom.lr * g[0], mom.mu * v[1] - mom.lr * g[1]];
      w = [w[0] + v[0], w[1] + v[1]];
      mom.path.push(w.slice());
    }

    /* Adam, with the bias correction folded into a scalar on lr, as optim.py
       does: lr_t = lr * sqrt(1 - b2^t) / (1 - b1^t) */
    const adam = { lr: 0.4, b1: 0.9, b2: 0.999, eps: 1e-8, path: [SURFACE.start.slice()] };
    w = SURFACE.start.slice();
    let m = [0, 0], vv = [0, 0];
    for (let t = 1; t <= n; t++) {
      const g = fGrad(w);
      const lrt = adam.lr * Math.sqrt(1 - Math.pow(adam.b2, t)) / (1 - Math.pow(adam.b1, t));
      m = [adam.b1 * m[0] + (1 - adam.b1) * g[0], adam.b1 * m[1] + (1 - adam.b1) * g[1]];
      vv = [adam.b2 * vv[0] + (1 - adam.b2) * g[0] * g[0],
            adam.b2 * vv[1] + (1 - adam.b2) * g[1] * g[1]];
      w = [w[0] - lrt * m[0] / (Math.sqrt(vv[0]) + adam.eps),
           w[1] - lrt * m[1] / (Math.sqrt(vv[1]) + adam.eps)];
      adam.path.push(w.slice());
    }

    return { sgd, mom, adam };
  }

  const EX = {
    M, IMG, KER, K, STRIDE, PAD, OH, OW, window3,
    convDirect, im2col, kerRow, relu, reluMask,
    POOL_IN, POOL, POOL_DOUT, poolWindow, maxPool, maxPoolBackward,
    LOGITS, TRUE_CLASS, softmax, crossEntropy,
    NET, netForwardBackward,
    COL_DOUT, col2im,
    SURFACE, fLoss, fGrad, optimPaths,
  };

  if (typeof module === 'object' && module.exports) module.exports = EX;
  else root.EX = EX;
})(typeof globalThis !== 'undefined' ? globalThis : this);

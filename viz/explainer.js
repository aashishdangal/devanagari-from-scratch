/* Explainer: the network's operations at a size a person can check by hand.
 *
 * All arithmetic lives in explainer_math.js and is verified against layers.py
 * by explainer_check.py. This file only decides what to show at each step, so
 * the page cannot say one thing while the repo does another.
 *
 * Navigation is the only interaction: the examples are fixed, you step through
 * them. Each bench re-renders from scratch per step -- no incremental DOM
 * state that can fall out of sync with the step index.
 */
'use strict';

const { M, IMG, KER, K, OH, OW, window3 } = EX;
const CONV = EX.convDirect();
const COLS = EX.im2col();
const KROW = EX.kerRow();
const RELU_OUT = EX.relu(CONV);
const POOL = EX.maxPool();
const POOL_DX = EX.maxPoolBackward();
const CE = EX.crossEntropy(EX.LOGITS, EX.TRUE_CLASS);
const NET = EX.netForwardBackward();
const COL2IM = EX.col2im();
const PATHS = EX.optimPaths();

const GLYPHS = ['क', 'ख', 'ग', 'घ'];

/* ---------- rendering helpers ---------- */

const fmt = (v, dp = 0) => {
  if (Object.is(v, -0)) v = 0;
  if (dp === 0) return String(Math.round(v));
  const s = v.toFixed(dp);
  return s === (0).toFixed(dp) && v < 0 ? (0).toFixed(dp) : s;
};

/* A labelled matrix. `marks` maps "i,j" -> extra class names, so a step
   declares which cells matter and the rest follows. */
function matrix(mat, { label = '', dp = 0, marks = {}, cellCls = '', cls = '',
                       rowLabels = null, colLabels = null } = {}) {
  const [h, w] = M.shape(mat);
  /* "-0.9630" is seven characters and will not fit the standard cell. */
  if (dp >= 4) cellCls += ' w4';
  const wrap = document.createElement('div');
  wrap.className = 'mat ' + cls;
  if (label) {
    const l = document.createElement('div');
    l.className = 'mlabel';
    l.innerHTML = label;
    wrap.appendChild(l);
  }
  const grid = document.createElement('div');
  grid.className = 'cells';
  grid.style.gridTemplateColumns =
    (rowLabels ? 'max-content ' : '') + `repeat(${w}, max-content)`;

  if (colLabels) {
    if (rowLabels) grid.appendChild(axisCell(''));
    colLabels.forEach((t) => grid.appendChild(axisCell(t)));
  }
  for (let i = 0; i < h; i++) {
    if (rowLabels) grid.appendChild(axisCell(rowLabels[i]));
    for (let j = 0; j < w; j++) {
      const c = document.createElement('div');
      const v = mat[i][j];
      c.className = 'cell ' + cellCls + (v === 0 ? ' zero' : ' ink') +
        (marks[`${i},${j}`] ? ' ' + marks[`${i},${j}`] : '');
      c.textContent = fmt(v, dp);
      grid.appendChild(c);
    }
  }
  wrap.appendChild(grid);
  return wrap;
}

function axisCell(text) {
  const a = document.createElement('div');
  a.className = 'cell axis';
  a.textContent = text;
  return a;
}

function op(sym, dir = '') {
  const d = document.createElement('div');
  d.className = 'op ' + dir;
  d.innerHTML = sym;
  return d;
}

/* Probability bars: numbers alone do not show how lopsided a softmax is. */
function bars(values, { label = '', marks = {}, labels = GLYPHS } = {}) {
  const wrap = document.createElement('div');
  wrap.className = 'mat barsblock';
  if (label) {
    const l = document.createElement('div');
    l.className = 'mlabel';
    l.innerHTML = label;
    wrap.appendChild(l);
  }
  const box = document.createElement('div');
  box.className = 'bars';
  const peak = Math.max(...values.map(Math.abs), 1e-9);
  values.forEach((v, i) => {
    const r = document.createElement('div');
    r.className = 'barrow ' + (marks[i] || '');
    r.innerHTML =
      `<span class="bglyph">${labels[i]}</span>` +
      `<span class="btrack"><i style="width:${(Math.abs(v) / peak) * 100}%"></i></span>` +
      `<span class="bval">${v.toFixed(4)}</span>`;
    box.appendChild(r);
  });
  wrap.appendChild(box);
  return wrap;
}

function row(children, wrapLine = false) {
  const r = document.createElement('div');
  r.className = 'flowrow' + (wrapLine ? ' wrapline' : '');
  children.filter(Boolean).forEach((c) => r.appendChild(c));
  return r;
}

function code(where, lines) {
  return `<span class="where">${where}</span><pre>${lines}</pre>`;
}

/* ---------- the stepper ---------- */
function bench(id, spec) {
  const root = document.getElementById(id);
  if (!root) return;
  const stageEl = root.querySelector('.stage-area');
  const sayEl = root.querySelector('.say');
  const srcEl = root.querySelector('.srcline');
  const bar = root.querySelector('.stepbar');
  const steps = spec.steps;
  let i = 0, playing = null;

  const mk = (txt, title, fn, cls = '') => {
    const b = document.createElement('button');
    b.textContent = txt;
    b.title = title;
    b.setAttribute('aria-label', title);
    b.className = cls;
    b.addEventListener('click', fn);
    bar.appendChild(b);
    return b;
  };

  const bFirst = mk('⏮', 'first step', () => go(0));
  const bPrev = mk('◀', 'previous step', () => go(i - 1));
  const bNext = mk('step ▶', 'next step', () => go(i + 1));
  const bLast = mk('⏭', 'last step', () => go(steps.length - 1));
  const bPlay = mk('▶ play', 'play through the steps', togglePlay, 'primary');
  const count = document.createElement('span');
  count.className = 'count';
  bar.appendChild(count);
  const range = document.createElement('input');
  range.type = 'range';
  range.min = 0;
  range.max = steps.length - 1;
  range.value = 0;
  range.setAttribute('aria-label', 'step');
  range.addEventListener('input', () => go(+range.value));
  bar.appendChild(range);

  function stop() {
    if (playing) {
      clearInterval(playing);
      playing = null;
      bPlay.textContent = '▶ play';
    }
  }
  function togglePlay() {
    if (playing) return stop();
    if (i >= steps.length - 1) go(0);
    bPlay.textContent = '❚❚ pause';
    playing = setInterval(() => {
      if (i >= steps.length - 1) return stop();
      go(i + 1, true);
    }, spec.delay || 950);
  }

  function go(n, fromPlay = false) {
    if (!fromPlay) stop();
    i = Math.max(0, Math.min(steps.length - 1, n));
    const s = steps[i];
    stageEl.replaceChildren(s.draw());
    sayEl.innerHTML = s.say;
    srcEl.innerHTML = s.src || spec.src || '';
    count.textContent = `${i + 1} / ${steps.length}`;
    range.value = i;
    bFirst.disabled = bPrev.disabled = i === 0;
    bLast.disabled = bNext.disabled = i === steps.length - 1;
  }

  root.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowRight') { e.preventDefault(); go(i + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); go(i - 1); }
  });

  go(0);
}

/* =====================================================================
   1. Convolution: a window slides over the picture
   ===================================================================== */
function benchConv() {
  const kerLabel = 'filter <b>W</b> · 3×3';
  const steps = [{
    say: `A filter is a small pattern the network looks for. This one detects a
      <em>vertical stroke</em>: <span class="num">+2</span> down the middle column,
      <span class="num">−1</span> either side. Wherever the picture has a bright
      vertical line with darkness on both sides, the answer comes out large.`,
    draw: () => row([
      matrix(IMG, { label: 'input <b>x</b> · 5×5' }),
      op('✳'),
      matrix(KER, { label: kerLabel, cellCls: 'wide' }),
      op('='),
      matrix(M.zeros(OH, OW), { label: 'output · 3×3', cellCls: 'wide' }),
    ]),
  }];

  for (let n = 0; n < OH * OW; n++) {
    const oi = Math.floor(n / OW), oj = n % OW;
    const w = window3(oi, oj);
    const terms = [];
    for (let u = 0; u < K; u++)
      for (let v = 0; v < K; v++)
        if (w[u][v] !== 0) terms.push(`${w[u][v]}×${KER[u][v]}`.replace('×-1', '×−1'));

    const srcMarks = {};
    for (let u = 0; u < K; u++)
      for (let v = 0; v < K; v++) srcMarks[`${oi + u},${oj + v}`] = 'src';
    const outMarks = {};
    for (let m = 0; m < n; m++) outMarks[`${Math.floor(m / OW)},${m % OW}`] = 'out';
    outMarks[`${oi},${oj}`] = 'out pulse';
    const partial = M.map(CONV, (v, i, j) => (i * OW + j <= n ? v : 0));

    steps.push({
      say: `Window at row <span class="hl">${oi}</span>, column
        <span class="hl">${oj}</span>. Multiply each covered pixel by the filter value
        above it and add:
        ${terms.length ? terms.join(' + ') + ' = ' : 'every pixel here is 0, so '}<span
        class="num">${CONV[oi][oj]}</span>. One window, one number.`,
      draw: () => row([
        matrix(IMG, { label: 'input <b>x</b> · 5×5', marks: srcMarks }),
        op('✳'),
        matrix(KER, { label: kerLabel, cellCls: 'wide' }),
        op('='),
        matrix(partial, { label: 'output · 3×3', cellCls: 'wide', marks: outMarks }),
      ]),
    });
  }

  steps.push({
    say: `Nine windows, nine numbers — and the middle column came out at
      <span class="num">24, 29, 24</span> against negatives at the edges. The filter
      found the stroke, and it would have found it just as well two pixels to the left,
      because <em>the same filter is used at every position</em>. A real layer runs 16
      of these over a 32×32 image instead of one over a 5×5. Nothing else changes.`,
    draw: () => {
      const marks = {};
      for (let i = 0; i < OH; i++) marks[`${i},1`] = 'out';
      return row([
        matrix(IMG, { label: 'input <b>x</b> · 5×5' }),
        op('✳'),
        matrix(KER, { label: kerLabel, cellCls: 'wide' }),
        op('='),
        matrix(CONV, { label: 'output · 3×3', cellCls: 'wide', marks }),
      ]);
    },
  });

  bench('bench-conv', {
    steps,
    src: code('layers.py · Conv2D.forward', [
      '<span class="c"># one filter, every position, same weights</span>',
      'cols, (OH, OW) = <span class="s">im2col</span>(x, k, k, s, p)',
      'out = cols_flat @ W_row + <span class="s">self</span>.params[<span class="s">"b"</span>]',
    ].join('\n')),
  });
}

/* =====================================================================
   2. im2col: nine windows become one matrix multiply
   ===================================================================== */
function benchIm2col() {
  const colsLabel = 'cols · 9 filter offsets × 9 window positions';
  const product = M.matmul(KROW, COLS);
  const steps = [{
    say: `The sliding window is correct and far too slow — a Python loop over every
      position of a 32×32 image, for every filter, for 78,200 images. So
      <code>im2col</code> rewrites the whole convolution as <em>one matrix
      multiply</em>. The matrix starts empty: nine rows, one per position inside the
      filter; nine columns, one per window.`,
    draw: () => row([
      matrix(IMG, { label: 'input <b>x</b> · 5×5' }),
      op('→'),
      matrix(M.zeros(K * K, OH * OW), { label: colsLabel, cellCls: 'narrow' }),
    ]),
  }];

  for (let n = 0; n < K * K; n++) {
    const u = Math.floor(n / K), v = n % K;
    const srcMarks = {}, colMarks = {};
    for (let oi = 0; oi < OH; oi++)
      for (let oj = 0; oj < OW; oj++) {
        srcMarks[`${oi + u},${oj + v}`] = 'src';
        colMarks[`${n},${oi * OW + oj}`] = 'out pulse';
      }
    for (let m = 0; m < n; m++)
      for (let c = 0; c < OH * OW; c++) colMarks[`${m},${c}`] = 'out';
    const partial = M.map(COLS, (val, i) => (i <= n ? val : 0));

    steps.push({
      say: `Filter offset (<span class="hl">${u}</span>,<span class="hl">${v}</span>).
        Look at the pixel sitting under this one filter position in all nine windows:
        highlighted on the left, they form a <em>regular grid</em>. So NumPy copies all
        nine in a single strided slice, filling row <span class="hl">${n}</span> at
        once. <em>Nine copies and the matrix is built</em> — not one copy per window,
        and no index arrays at all.`,
      draw: () => row([
        matrix(IMG, { label: 'input <b>x</b> · 5×5', marks: srcMarks }),
        op('→'),
        matrix(partial, { label: colsLabel, cellCls: 'narrow', marks: colMarks }),
      ]),
    });
  }

  steps.push({
    say: `Flatten the filter the same way — nine values in a row — and the whole
      convolution is one multiply of a <span class="hl">1×9</span> row by a
      <span class="hl">9×9</span> matrix.`,
    draw: () => row([
      matrix(KER, { label: 'filter <b>W</b> · 3×3', cellCls: 'wide' }),
      op('→'),
      matrix(KROW, { label: '<b>W</b> as one row · 1×9', cellCls: 'narrow' }),
      op('@'),
      matrix(COLS, { label: colsLabel, cellCls: 'narrow' }),
    ], true),
  });

  steps.push({
    say: `Nine answers in one operation — and reshaped to 3×3 they are
      <em>identical to what the sliding window produced</em>, number for number.
      im2col copies each pixel into up to nine places, so it costs about 9× the memory
      and buys about 100× the speed. <em>A performance device, not new maths.</em>`,
    draw: () => {
      const reshaped = M.zeros(OH, OW);
      for (let j = 0; j < OH * OW; j++)
        reshaped[Math.floor(j / OW)][j % OW] = product[0][j];
      const pm = {}, om = {};
      for (let j = 0; j < OH * OW; j++) pm[`0,${j}`] = 'out';
      for (let i = 0; i < OH; i++) for (let j = 0; j < OW; j++) om[`${i},${j}`] = 'out';
      return row([
        matrix(KROW, { label: '<b>W</b> · 1×9', cellCls: 'narrow' }),
        op('@'),
        matrix(COLS, { label: colsLabel, cellCls: 'narrow' }),
        op('='),
        matrix(product, { label: 'answers · 1×9', cellCls: 'narrow', marks: pm }),
        op('→'),
        matrix(reshaped, { label: 'reshaped · 3×3', cellCls: 'wide', marks: om }),
      ], true);
    },
  });

  bench('bench-im2col', {
    steps,
    delay: 1050,
    src: code('layers.py · im2col', [
      '<span class="k">for</span> u <span class="k">in</span> <span class="s">range</span>(kh):',
      '    <span class="k">for</span> v <span class="k">in</span> <span class="s">range</span>(kw):',
      '        cols[:, :, u, v] = xp[:, :, u:u_hi:stride,',
      '                               v:v_hi:stride]',
      '<span class="c"># nine vectorized copies, no index arrays</span>',
    ].join('\n')),
  });
}

/* =====================================================================
   3. ReLU
   ===================================================================== */
function benchRelu() {
  const marks = {};
  M.map(CONV, (v, i, j) => { if (v <= 0) marks[`${i},${j}`] = 'grad'; });
  const steps = [{
    say: `The filter's answers include negatives — places where the picture was the
      <em>opposite</em> of what the filter wanted. ReLU throws those away: keep the
      number if it is positive, otherwise write zero.`,
    draw: () => row([
      matrix(CONV, { label: 'filter output', cellCls: 'wide', marks }),
      op('→'),
      matrix(M.zeros(OH, OW), { label: 'after ReLU', cellCls: 'wide' }),
    ]),
  }, {
    say: `Six of the nine were negative and are now zero. That is the entire
      operation — <code>x * (x > 0)</code>, one line. It matters because without it the
      network would be a stack of multiplications, and a stack of multiplications
      collapses into <em>a single multiplication</em>: three layers would have exactly
      the power of one.`,
    draw: () => {
      const keep = {};
      M.map(RELU_OUT, (v, i, j) => { if (v > 0) keep[`${i},${j}`] = 'win'; });
      return row([
        matrix(CONV, { label: 'filter output', cellCls: 'wide', marks }),
        op('→'),
        matrix(RELU_OUT, { label: 'after ReLU', cellCls: 'wide', marks: keep }),
      ]);
    },
  }, {
    say: `Keep hold of <em>which</em> ones survived. On the way back the gradient is
      allowed through the survivors and blocked at the zeros, and the layer answers
      that question from this mask alone. You will see it block a gradient in bench 6.`,
    draw: () => {
      const keep = {};
      M.map(RELU_OUT, (v, i, j) => { if (v > 0) keep[`${i},${j}`] = 'win'; });
      return row([
        matrix(RELU_OUT, { label: 'after ReLU', cellCls: 'wide', marks: keep }),
        op('→'),
        matrix(EX.reluMask(CONV), { label: 'mask: x &gt; 0 · remembered', cellCls: 'wide', marks: keep }),
      ]);
    },
  }];

  bench('bench-relu', {
    steps,
    src: code('layers.py · ReLU', [
      '<span class="k">def</span> <span class="s">forward</span>(<span class="s">self</span>, x):',
      '    mask = x &gt; <span class="num">0</span>',
      '    <span class="s">self</span>.cache[<span class="s">"mask"</span>] = mask',
      '    <span class="k">return</span> x * mask',
    ].join('\n')),
  });
}

/* =====================================================================
   4. Max pool, forward
   ===================================================================== */
function benchPool() {
  const P = EX.POOL, IN = EX.POOL_IN;
  const oh = POOL.out.length, ow = POOL.out[0].length;
  const steps = [{
    say: `Pooling shrinks the picture by keeping only the strongest signal in each
      little square. Four pixels in, one out — so a 4×4 becomes a 2×2, and the network
      stops caring exactly <em>where</em> inside that square the signal was.`,
    draw: () => row([
      matrix(IN, { label: 'input · 4×4' }),
      op('→'),
      matrix(M.zeros(oh, ow), { label: 'pooled · 2×2' }),
    ]),
  }];

  for (let n = 0; n < oh * ow; n++) {
    const oi = Math.floor(n / ow), oj = n % ow;
    const w = EX.poolWindow(oi, oj);
    const t = POOL.idx[oi][oj];
    const inMarks = {}, outMarks = {};
    for (let a = 0; a < P; a++)
      for (let b = 0; b < P; b++) {
        const key = `${oi * P + a},${oj * P + b}`;
        inMarks[key] = (a * P + b === t) ? 'win' : 'src';
      }
    for (let m = 0; m < n; m++) outMarks[`${Math.floor(m / ow)},${m % ow}`] = 'out';
    outMarks[`${oi},${oj}`] = 'out pulse';
    const partial = M.map(POOL.out, (v, i, j) => (i * ow + j <= n ? v : 0));

    steps.push({
      say: `Square (<span class="hl">${oi}</span>,<span class="hl">${oj}</span>) holds
        ${w.join(', ')}. The biggest is <span class="num">${w[t]}</span>, so that is what
        comes out — and the layer writes down that <em>position
        ${t}</em> of the four won. It will need that on the way back.`,
      draw: () => row([
        matrix(IN, { label: 'input · 4×4', marks: inMarks }),
        op('→'),
        matrix(partial, { label: 'pooled · 2×2', marks: outMarks }),
        op('·'),
        matrix(M.map(POOL.idx, (v, i, j) => (i * ow + j <= n ? v : -1)),
          { label: 'which one won', marks: outMarks, cellCls: 'narrow' }),
      ]),
    });
  }

  steps.push({
    say: `Sixteen numbers became four, and the four winners were not all in the same
      corner of their squares — so the <em>positions</em> had to be remembered, not
      assumed. Note what pooling buys: after it, a stroke drawn one pixel higher
      produces <em>the same answer</em>.`,
    draw: () => {
      const winMarks = {}, outMarks = {};
      for (let oi = 0; oi < oh; oi++)
        for (let oj = 0; oj < ow; oj++) {
          const t = POOL.idx[oi][oj];
          winMarks[`${oi * P + Math.floor(t / P)},${oj * P + (t % P)}`] = 'win';
          outMarks[`${oi},${oj}`] = 'out';
        }
      return row([
        matrix(IN, { label: 'input · 4×4', marks: winMarks }),
        op('→'),
        matrix(POOL.out, { label: 'pooled · 2×2', marks: outMarks }),
        op('·'),
        matrix(POOL.idx, { label: 'which one won', marks: outMarks, cellCls: 'narrow' }),
      ]);
    },
  });

  bench('bench-pool', {
    steps,
    src: code('layers.py · MaxPool2D.forward', [
      'idx = xr.<span class="s">argmax</span>(axis=-<span class="num">1</span>)',
      'out = np.<span class="s">take_along_axis</span>(xr, idx[..., <span class="k">None</span>],',
      '                          axis=-<span class="num">1</span>).<span class="s">squeeze</span>(-<span class="num">1</span>)',
      '<span class="s">self</span>.cache.<span class="s">update</span>(idx=idx)  <span class="c"># needed for backward</span>',
    ].join('\n')),
  });
}

/* =====================================================================
   5. Softmax and the loss
   ===================================================================== */
function benchSoftmax() {
  const z = EX.LOGITS, t = EX.TRUE_CLASS;
  const exps = z.map((v) => Math.exp(v - Math.max(...z)));
  const sum = exps.reduce((a, b) => a + b, 0);
  const trueMark = { [t]: 'barwin' };

  const steps = [{
    say: `At the end the network has one raw score per letter — four here, 46 in the
      real thing. Bigger means "more like this letter", but the numbers are not
      probabilities: they do not sum to anything in particular, and one of them is
      negative.`,
    draw: () => row([
      bars(z, { label: 'raw scores (logits) <b>z</b>' }),
    ]),
  }, {
    say: `Make them positive by exponentiating. First subtract the largest score from
      all of them — <em>which changes none of the answers</em>, because the shared
      factor cancels top and bottom — and now the biggest exponent is
      <code>e⁰ = 1</code>, so nothing can overflow.`,
    draw: () => row([
      bars(z, { label: 'scores <b>z</b>' }),
      op('→'),
      bars(exps, { label: 'e<sup>z − max z</sup>' }),
    ]),
  }, {
    say: `Divide each by the total (<span class="num">${sum.toFixed(4)}</span>) and they
      become probabilities that sum to 1. The network's favourite is
      <span class="hl">घ</span> at <span class="num">${(CE.probs[3] * 100).toFixed(1)}%</span>.`,
    draw: () => row([
      bars(exps, { label: 'e<sup>z − max z</sup>' }),
      op('→'),
      bars(CE.probs, { label: 'probabilities <b>p</b>' }),
    ]),
  }, {
    say: `But the right answer was <span class="ok">क</span>, which got only
      <span class="num">${(CE.probs[t] * 100).toFixed(1)}%</span>. The loss is
      <em>how surprised the network should be</em> by the truth:
      <code>−log p</code> of the correct class =
      <span class="num">${CE.loss.toFixed(4)}</span>. Had it been certain and right,
      the loss would be 0; certain and wrong, it would head for infinity.`,
    draw: () => row([
      bars(CE.probs, { label: 'probabilities <b>p</b>', marks: trueMark }),
      op('→'),
      matrix([[CE.loss]], { label: 'loss = −log p(क)', dp: 4, cellCls: 'wide',
                            marks: { '0,0': 'out' } }),
    ]),
  }, {
    say: `Now the useful part. The gradient of that loss with respect to the raw
      scores is just <em>p − y</em>: subtract 1 from the true class and leave the rest.
      Softmax's full Jacobian is 46×46 and composing it with the log collapses the
      whole thing to <em>one subtraction</em> — <span class="gl">क is pushed up</span>,
      every wrong letter is pushed down, each in proportion to how much it was believed.`,
    draw: () => {
      const gm = {};
      CE.dz.forEach((v, i) => { gm[i] = v < 0 ? 'barwin' : 'bargrad'; });
      return row([
        bars(CE.probs, { label: 'probabilities <b>p</b>', marks: trueMark }),
        op('−'),
        bars([1, 0, 0, 0], { label: 'truth <b>y</b> · one-hot', marks: trueMark }),
        op('='),
        bars(CE.dz, { label: 'dL/d<b>z</b> · where to push', marks: gm }),
      ], true);
    },
  }];

  bench('bench-softmax', {
    steps,
    src: code('layers.py · SoftmaxCrossEntropy.backward', [
      '<span class="c"># dL/dz_j = p_j - delta_yj. The p_y cancels,</span>',
      '<span class="c"># the 46x46 Jacobian collapses to one subtraction.</span>',
      '<span class="k">return</span> (P - Y) / N',
    ].join('\n')),
  });
}

/* =====================================================================
   6. Backprop through a tiny network
   ===================================================================== */
function benchBackprop() {
  const N = EX.NET, R = NET;
  const two = { dp: 2 }, four = { dp: 4 };
  const lbl = { x: 'input <b>x</b> · 1×3', W1: '<b>W1</b> · 3×2', W2: '<b>W2</b> · 2×2' };
  const deadRow = { '0,0': 'dead' };

  const steps = [{
    say: `A whole network, small enough to hold: three inputs, two hidden units, two
      possible answers. Everything from here is the same arithmetic the 70,446-parameter
      CNN does — there is just less of it.`,
    draw: () => row([
      matrix(N.x, { label: lbl.x, ...two }),
      op('@'),
      matrix(N.W1, { label: lbl.W1, ...two, cellCls: 'wide' }),
      op('→'),
      matrix(N.W2, { label: lbl.W2, ...two, cellCls: 'wide' }),
    ], true),
  }, {
    say: `Forward, layer one: multiply and add the bias.
      <span class="num">${fmt(R.z1[0][0], 2)}</span> and
      <span class="num">${fmt(R.z1[0][1], 2)}</span>. Note the first one is
      <em>negative</em>.`,
    draw: () => row([
      matrix(N.x, { label: lbl.x, ...two }),
      op('@'),
      matrix(N.W1, { label: lbl.W1, ...two, cellCls: 'wide' }),
      op('+'),
      matrix([N.b1], { label: '<b>b1</b>', ...two, cellCls: 'wide' }),
      op('='),
      matrix(R.z1, { label: '<b>z1</b>', ...two, cellCls: 'wide',
                     marks: { '0,0': 'grad', '0,1': 'out' } }),
    ], true),
  }, {
    say: `ReLU zeroes the negative one. <em>Hidden unit 0 is now switched off</em> —
      it contributes nothing to the answer. Remember that; it comes back twice on the
      way down.`,
    draw: () => row([
      matrix(R.z1, { label: '<b>z1</b>', ...two, cellCls: 'wide',
                     marks: { '0,0': 'grad' } }),
      op('→'),
      matrix(R.a1, { label: '<b>a1</b> = ReLU(z1)', ...two, cellCls: 'wide',
                     marks: { '0,0': 'dead', '0,1': 'win' } }),
    ]),
  }, {
    say: `Layer two turns the two hidden values into two scores, and softmax turns
      those into probabilities. The network says
      <span class="num">${(R.probs[0][1] * 100).toFixed(1)}%</span> for the second
      answer — but the first one was correct. Loss
      <span class="num">${R.loss.toFixed(4)}</span>. <em>Now it has something to learn
      from.</em>`,
    draw: () => row([
      matrix(R.a1, { label: '<b>a1</b>', ...two, cellCls: 'wide' }),
      op('@'),
      matrix(N.W2, { label: lbl.W2, ...two, cellCls: 'wide' }),
      op('='),
      matrix(R.z2, { label: '<b>z2</b> scores', ...two, cellCls: 'wide' }),
      op('→'),
      matrix(R.probs, { label: '<b>p</b>', ...four, cellCls: 'wide',
                        marks: { '0,0': 'win', '0,1': 'grad' } }),
    ], true),
  }, {
    say: `Backward begins. <span class="gl">p − y</span>: the correct answer is pushed
      up by <span class="num">${fmt(R.dz2[0][0], 4)}</span>, the wrong one down by
      <span class="num">${fmt(R.dz2[0][1], 4)}</span>. Everything red from here is a
      <em>gradient</em> — not a value, but <em>how much the loss would change</em> if
      that number moved.`,
    draw: () => row([
      matrix(R.probs, { label: '<b>p</b>', ...four, cellCls: 'wide' }),
      op('−'),
      matrix([[1, 0]], { label: 'truth <b>y</b>', cellCls: 'wide' }),
      op('='),
      matrix(R.dz2, { label: 'd<b>z2</b>', ...four, cellCls: 'wide',
                      marks: { '0,0': 'grad', '0,1': 'grad' } }),
    ], true),
  }, {
    say: `How should <b>W2</b> change? Each weight's blame is <em>the value that came
      in</em> times <em>the error going out</em>: <code>a1ᵀ @ dz2</code>. Hidden unit 0
      sent out a zero, so <em>its whole row of blame is zero</em> — a switched-off unit
      cannot be at fault, and learns nothing this step.`,
    draw: () => row([
      matrix(M.T(R.a1), { label: '<b>a1</b>ᵀ · 2×1', ...two, cellCls: 'wide',
                          marks: deadRow }),
      op('@'),
      matrix(R.dz2, { label: 'd<b>z2</b> · 1×2', ...four, cellCls: 'wide' }),
      op('='),
      matrix(R.dW2, { label: 'd<b>W2</b> · 2×2', ...four, cellCls: 'wide',
                      marks: { '0,0': 'dead', '0,1': 'dead',
                               '1,0': 'grad', '1,1': 'grad' } }),
    ], true),
  }, {
    say: `Keep going left. How much is each hidden <em>value</em> to blame? Send the
      error back through the same weights it came forward through, transposed:
      <code>dz2 @ W2ᵀ</code>.`,
    draw: () => row([
      matrix(R.dz2, { label: 'd<b>z2</b>', ...four, cellCls: 'wide' }),
      op('@'),
      matrix(M.T(N.W2), { label: '<b>W2</b>ᵀ', ...two, cellCls: 'wide' }),
      op('='),
      matrix(R.da1, { label: 'd<b>a1</b>', ...four, cellCls: 'wide',
                      marks: { '0,0': 'grad', '0,1': 'grad' } }),
    ], true),
  }, {
    say: `And here is the ReLU gate from bench 3, doing its job in reverse. Unit 0 was
      off, so <em>its gradient is blocked</em> — the
      <span class="num">${fmt(R.da1[0][0], 4)}</span> that arrived goes no further.
      The gradient only flows back along paths that were actually used going forward.`,
    draw: () => row([
      matrix(R.da1, { label: 'd<b>a1</b>', ...four, cellCls: 'wide' }),
      op('×'),
      matrix(R.mask, { label: 'mask · was z1 &gt; 0?', cellCls: 'wide',
                       marks: { '0,0': 'dead', '0,1': 'win' } }),
      op('='),
      matrix(R.dz1, { label: 'd<b>z1</b>', ...four, cellCls: 'wide',
                      marks: { '0,0': 'dead', '0,1': 'grad' } }),
    ], true),
  }, {
    say: `Last layer: blame for <b>W1</b> is the input times the error, same rule as
      before. The dead unit's column is zero, and the input pixel that was
      <span class="num">0</span> produces a zero row — <em>a weight on a pixel that was
      not there cannot have caused the mistake</em>.`,
    draw: () => row([
      matrix(M.T(N.x), { label: '<b>x</b>ᵀ · 3×1', ...two }),
      op('@'),
      matrix(R.dz1, { label: 'd<b>z1</b> · 1×2', ...four, cellCls: 'wide' }),
      op('='),
      matrix(R.dW1, { label: 'd<b>W1</b> · 3×2', ...four, cellCls: 'wide',
                      marks: { '0,0': 'dead', '1,0': 'dead', '2,0': 'dead',
                               '0,1': 'grad', '1,1': 'grad', '2,1': 'grad' } }),
    ], true),
  }, {
    say: `Every parameter now has a number saying which way to move it, and
      <em>one forward pass plus one backward pass produced all of them</em> — that is
      the whole trick, and the reason training a 70,000-parameter network is
      affordable at all. The optimizer in bench 9 decides how big a step to take.`,
    draw: () => row([
      matrix(R.dW1, { label: 'd<b>W1</b>', ...four, cellCls: 'wide',
                      marks: { '0,1': 'grad', '1,1': 'grad', '2,1': 'grad' } }),
      op('·'),
      matrix([R.db1], { label: 'd<b>b1</b>', ...four, cellCls: 'wide' }),
      op('·'),
      matrix(R.dW2, { label: 'd<b>W2</b>', ...four, cellCls: 'wide',
                      marks: { '1,0': 'grad', '1,1': 'grad' } }),
      op('·'),
      matrix([R.db2], { label: 'd<b>b2</b>', ...four, cellCls: 'wide' }),
    ], true),
  }];

  bench('bench-backprop', {
    steps,
    delay: 1600,
    src: code('layers.py · Linear.backward', [
      '<span class="c"># dL/dW[j,k] = sum_i dout[i,k] * x[i,j]</span>',
      '<span class="s">self</span>.grads[<span class="s">"W"</span>] = x.T @ dout',
      '<span class="s">self</span>.grads[<span class="s">"b"</span>] = dout.<span class="s">sum</span>(axis=<span class="num">0</span>)',
      '<span class="k">return</span> dout @ W.T   <span class="c"># dL/dx, passed left</span>',
    ].join('\n')),
  });
}

/* =====================================================================
   7. Max pool backward: only the winner gets anything
   ===================================================================== */
function benchPoolBack() {
  const P = EX.POOL, IN = EX.POOL_IN, D = EX.POOL_DOUT;
  const oh = D.length, ow = D[0].length;
  /* Where inside the 4x4 the winner of pooled cell (oi, oj) sat. */
  const winKey = (oi, oj) => {
    const t = POOL.idx[oi][oj];
    return `${oi * P + Math.floor(t / P)},${oj * P + (t % P)}`;
  };

  const steps = [{
    say: `Pooling threw away three numbers out of every four. So when a gradient comes
      back to the pooled output, who gets it? The layer wrote down the winners on the
      way forward — now it uses that note.`,
    draw: () => row([
      matrix(D, { label: 'gradient arriving · 2×2', dp: 1,
                  marks: { '0,0': 'grad', '0,1': 'grad', '1,0': 'grad', '1,1': 'grad' } }),
      op('+', 'bwd'),
      matrix(POOL.idx, { label: 'which one won', cellCls: 'narrow' }),
      op('→', 'bwd'),
      matrix(M.zeros(IN.length, IN[0].length), { label: 'gradient out · 4×4', dp: 1 }),
    ], true),
  }];

  for (let n = 0; n < oh * ow; n++) {
    const oi = Math.floor(n / ow), oj = n % ow;
    const t = POOL.idx[oi][oj];
    const inMarks = {}, dMarks = {};
    for (let a = 0; a < P; a++)
      for (let b = 0; b < P; b++) {
        const key = `${oi * P + a},${oj * P + b}`;
        inMarks[key] = (a * P + b === t) ? 'grad pulse' : 'src dead';
      }
    dMarks[`${oi},${oj}`] = 'grad pulse';
    const partial = M.zeros(IN.length, IN[0].length);
    for (let m = 0; m <= n; m++) {
      const mi = Math.floor(m / ow), mj = m % ow, mt = POOL.idx[mi][mj];
      partial[mi * P + Math.floor(mt / P)][mj * P + (mt % P)] = D[mi][mj];
    }

    steps.push({
      say: `Square (<span class="hl">${oi}</span>,<span class="hl">${oj}</span>) sends
        back <span class="num">${D[oi][oj].toFixed(1)}</span>. It goes to the pixel that
        won — the one that was <span class="num">${EX.poolWindow(oi, oj)[t]}</span> —
        and <em>the other three get exactly nothing</em>. They did not affect the
        answer, so they cannot be blamed for it.`,
      draw: () => row([
        matrix(D, { label: 'gradient arriving · 2×2', dp: 1, marks: dMarks }),
        op('→', 'bwd'),
        matrix(partial, { label: 'gradient out · 4×4', dp: 1, marks: inMarks }),
      ], true),
    });
  }

  steps.push({
    say: `Four numbers in, four numbers out, twelve zeros. Pooling is not a smooth
      function — it is a <em>switch</em> — and that is exactly why the gradient check
      needed special handling: nudge an input enough to change which pixel wins and the
      answer jumps instead of sloping. With 65% of this dataset's pixels sitting at
      <em>identical</em> background values, those ties are everywhere.`,
    draw: () => {
      const inMarks = {};
      for (let oi = 0; oi < oh; oi++)
        for (let oj = 0; oj < ow; oj++) inMarks[winKey(oi, oj)] = 'grad';
      return row([
        matrix(IN, { label: 'the original pixels' }),
        op('·'),
        matrix(POOL_DX, { label: 'gradient out · 4×4', dp: 1, marks: inMarks }),
      ], true);
    },
  });

  bench('bench-poolback', {
    steps,
    src: code('layers.py · MaxPool2D.backward', [
      '<span class="c"># place each incoming gradient at the winner only</span>',
      'np.<span class="s">put_along_axis</span>(dxr, idx[..., <span class="k">None</span>],',
      '                   dout[..., <span class="k">None</span>], axis=-<span class="num">1</span>)',
    ].join('\n')),
  });
}

/* =====================================================================
   8. col2im: overlapping gradients pile up
   ===================================================================== */
function benchCol2im() {
  const steps = [{
    say: `One last subtlety, and it is the one most likely to be written wrong. In the
      convolution, the middle pixel of the image was used by <em>nine different
      windows</em>. Each of those windows now sends back a gradient. What should the
      pixel receive?`,
    draw: () => row([
      matrix(M.map(IMG, () => 1), { label: 'gradient from every window · all 1s here',
                                    cellCls: 'narrow' }),
      op('→', 'bwd'),
      matrix(M.zeros(5, 5), { label: 'gradient for the image · 5×5', marks: {} }),
    ], true),
  }];

  COL2IM.steps.forEach((st, n) => {
    const marks = {};
    for (let oi = 0; oi < OH; oi++)
      for (let oj = 0; oj < OW; oj++) marks[`${oi + st.u},${oj + st.v}`] = 'grad pulse';
    steps.push({
      say: `Filter offset (<span class="hl">${st.u}</span>,<span class="hl">${st.v}</span>)
        gives its gradient back to the nine pixels it touched — and crucially it
        <em>adds</em> to whatever is already there rather than overwriting it. The
        counts in the middle are climbing: ${n + 1} so far.`,
      draw: () => row([
        matrix(M.map(IMG, () => 1), { label: 'gradient from every window',
                                      cellCls: 'narrow' }),
        op('+=', 'bwd'),
        matrix(st.snapshot, { label: 'running total · 5×5', marks }),
      ], true),
    });
  });

  steps.push({
    say: `There it is: the corner pixel was used once, the centre
      <span class="num">nine</span> times, and each received exactly as many gradients
      as the windows that used it. <em>The chain rule says a value used in several
      places gets the sum of the gradients from each use</em> — so this is
      <code>+=</code>, never <code>=</code>. Writing <code>=</code> is the classic
      convolution bug: the forward pass still looks perfect, the network still trains,
      just worse. The gradient check catches it on the first run.`,
    draw: () => {
      const marks = {};
      marks['2,2'] = 'out';
      return row([
        matrix(COL2IM.dx, { label: 'how many windows used each pixel', marks }),
      ]);
    },
  });

  bench('bench-col2im', {
    steps,
    delay: 1000,
    src: code('layers.py · col2im', [
      '<span class="c"># NOT the inverse of im2col: patches overlap, so</span>',
      '<span class="c"># one pixel appears in several columns and the</span>',
      '<span class="c"># chain rule says it receives the SUM.</span>',
      'xp[:, :, u:u_hi:stride, v:v_hi:stride] += \\',
      '    cols[:, :, u, v, :, :]',
    ].join('\n')),
  });
}

/* =====================================================================
   9. Three optimizers down the same valley
   ===================================================================== */
function benchOptim() {
  const S = EX.SURFACE;
  const runs = [
    { key: 'sgd', name: 'SGD', colour: '#6ea8fe', path: PATHS.sgd.path },
    { key: 'mom', name: 'Momentum', colour: '#4ade80', path: PATHS.mom.path },
    { key: 'adam', name: 'Adam', colour: '#f0883e', path: PATHS.adam.path },
  ];

  /* The valley, drawn as nested contours of f(w) = 0.5(w0^2 + 40 w1^2). */
  function surface(upto) {
    const W = 700, H = 300, pad = 18;
    const cv = document.createElement('canvas');
    cv.width = W * 2; cv.height = H * 2;             // crisp on retina
    cv.style.width = W + 'px'; cv.style.height = H + 'px';
    cv.className = 'surface';
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label',
      `Paths of SGD, momentum and Adam descending a narrow valley, step ${upto}`);
    const g = cv.getContext('2d');
    g.scale(2, 2);

    const xr = 3.1, yr = 1.15;
    const px = (w0) => pad + ((w0 + xr) / (2 * xr)) * (W - 2 * pad);
    const py = (w1) => H / 2 - (w1 / yr) * (H / 2 - pad);

    g.fillStyle = '#0d1016';
    g.fillRect(0, 0, W, H);

    /* contours: f = c traces an ellipse with semi-axes sqrt(2c/a), sqrt(2c/b) */
    for (const c of [0.05, 0.2, 0.6, 1.5, 3.5, 7, 12, 19]) {
      g.beginPath();
      const ax = Math.sqrt(2 * c / S.a), ay = Math.sqrt(2 * c / S.b);
      for (let th = 0; th <= Math.PI * 2 + 0.01; th += 0.02) {
        const X = px(ax * Math.cos(th)), Y = py(ay * Math.sin(th));
        th === 0 ? g.moveTo(X, Y) : g.lineTo(X, Y);
      }
      g.strokeStyle = '#222838';
      g.lineWidth = 1;
      g.stroke();
    }

    /* the valley floor and the minimum */
    g.strokeStyle = '#2b3246';
    g.setLineDash([4, 4]);
    g.beginPath(); g.moveTo(px(-xr), py(0)); g.lineTo(px(xr), py(0)); g.stroke();
    g.setLineDash([]);
    g.fillStyle = '#8b93a7';
    g.beginPath(); g.arc(px(0), py(0), 3.5, 0, Math.PI * 2); g.fill();
    g.font = '11px ui-monospace, Menlo, monospace';
    g.fillText('minimum', px(0) + 8, py(0) - 7);

    for (const r of runs) {
      const pts = r.path.slice(0, upto + 1);
      g.beginPath();
      pts.forEach((w, i) => {
        const X = px(w[0]), Y = py(w[1]);
        i === 0 ? g.moveTo(X, Y) : g.lineTo(X, Y);
      });
      g.strokeStyle = r.colour;
      g.lineWidth = 1.6;
      g.stroke();
      pts.forEach((w) => {
        g.fillStyle = r.colour + '66';
        g.beginPath(); g.arc(px(w[0]), py(w[1]), 1.7, 0, Math.PI * 2); g.fill();
      });
      const last = pts[pts.length - 1];
      g.fillStyle = r.colour;
      g.beginPath(); g.arc(px(last[0]), py(last[1]), 4.2, 0, Math.PI * 2); g.fill();
    }
    return cv;
  }

  function panel(upto) {
    const box = document.createElement('div');
    box.appendChild(surface(upto));
    const legend = document.createElement('div');
    legend.className = 'legend';
    legend.innerHTML = runs.map((r) => {
      const w = r.path[Math.min(upto, r.path.length - 1)];
      return `<span><i style="background:${r.colour}"></i>${r.name}
        <span class="dim">loss ${EX.fLoss(w).toFixed(3)}</span></span>`;
    }).join('');
    box.appendChild(legend);
    return box;
  }

  const marks = [0, 1, 2, 3, 4, 6, 8, 10, 14, 18, 24, 30, 40, 50, 60];
  const commentary = {
    0: `A valley: <em>forty times steeper across than along</em>. Every layer of a real
      network produces surfaces like this, because some weights matter far more than
      others. All three optimizers start at the same place, with the same gradient
      available to them, and the only difference is what they do with it.`,
    1: `One step. All three move mostly <em>downhill across the valley</em> — that is
      where the slope is, so that is where plain gradient descent goes. Note it is
      almost at right angles to where the minimum actually is.`,
    2: `Second step and SGD has already overshot the floor and come out the other side.
      It will spend the rest of its time zig-zagging across a valley it only needs to
      walk along.`,
    4: `Adam has nearly crossed the valley floor already. It divides each step by how
      big that parameter's gradients have recently been, so a steep direction and a
      shallow one both move by roughly the same amount — <em>it is pacing, not
      sliding</em>.`,
    8: `Momentum is pulling ahead along the floor. Its velocity accumulates in the
      direction that keeps pointing the same way, and at mu = 0.9 that compounds to
      roughly <em>ten times</em> the step plain SGD would take there.`,
    14: `Watch how differently they are failing. SGD is still bouncing between the
      walls; momentum is overshooting <em>along</em> the valley because it built up
      speed and cannot stop instantly; Adam is taking small, even, deliberate steps.`,
    30: `All three are closing in. The shapes of the three routes could hardly be more
      different, and yet…`,
    60: `…they all arrive. Final losses
      <span class="num">${EX.fLoss(PATHS.sgd.path[60]).toFixed(3)}</span>,
      <span class="num">${EX.fLoss(PATHS.mom.path[60]).toFixed(3)}</span>,
      <span class="num">${EX.fLoss(PATHS.adam.path[60]).toFixed(3)}</span> — within a
      hair of each other. <em>This is the whole finding from stage 3 of the project</em>:
      on the real network, SGD, momentum and Adam all landed within one point of each
      other (93.41%, 94.36%, 94.02%). Momentum reached plain SGD's <em>final</em>
      accuracy around epoch 8. <em>The optimizer bought speed, not a better answer.</em>`,
  };

  const steps = marks.map((upto) => ({
    say: commentary[upto] ||
      `Step <span class="hl">${upto}</span>. SGD is
       <span class="num">${Math.abs(PATHS.sgd.path[upto][0]).toFixed(2)}</span> from the
       minimum along the valley, momentum
       <span class="num">${Math.abs(PATHS.mom.path[upto][0]).toFixed(2)}</span>, Adam
       <span class="num">${Math.abs(PATHS.adam.path[upto][0]).toFixed(2)}</span>.`,
    draw: () => panel(upto),
  }));

  bench('bench-optim', {
    steps,
    delay: 1200,
    src: code('optim.py · Momentum.step', [
      '<span class="c"># v carries the minus, so theta += v</span>',
      'v *= <span class="s">self</span>.mu',
      'v -= <span class="s">self</span>.lr * g',
      'p += v',
    ].join('\n')),
  });
}

window.addEventListener('DOMContentLoaded', () => {
  benchConv();
  benchIm2col();
  benchRelu();
  benchPool();
  benchSoftmax();
  benchBackprop();
  benchPoolBack();
  benchCol2im();
  benchOptim();
});

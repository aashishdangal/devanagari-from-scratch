/* Code visualizer for the from-scratch Devanagari models.
   Static: reads ../traces/index.json and ../traces/<key>.json. No backend. */

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

let TRACE = null;        // current trace blob
let STEP = 0;            // index into TRACE.steps
let LINE = 0;            // index into current step's executed-line list
let PLAYING = null;      // interval handle

/* ---------------- colour maps ---------------- */

// Diverging map for signed data (weights, gradients): blue -> near-black -> red.
// Signed data must be centred at zero or the picture lies about the sign.
function diverging(v, absmax) {
  if (!absmax) return [20, 22, 30];
  const t = Math.max(-1, Math.min(1, v / absmax));
  if (t >= 0) return [Math.round(20 + 235 * t), Math.round(22 + 40 * t), Math.round(30 + 30 * t)];
  const a = -t;
  return [Math.round(20 + 30 * a), Math.round(22 + 90 * a), Math.round(30 + 225 * a)];
}
// Grayscale for non-negative data (images, activations after ReLU, probabilities).
function gray(v, lo, hi) {
  const t = hi > lo ? (v - lo) / (hi - lo) : 0;
  const g = Math.round(255 * Math.max(0, Math.min(1, t)));
  return [g, g, g];
}

/* Draw a 2D array into a canvas, one pixel per value. */
function drawHeat(canvas, values, rows, cols, opts = {}) {
  canvas.width = cols; canvas.height = rows;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(cols, rows);
  const signed = opts.signed !== false;
  let absmax = opts.absmax, lo = opts.lo, hi = opts.hi;
  if (signed && absmax == null) {
    absmax = 0;
    for (const v of values) if (Number.isFinite(v)) absmax = Math.max(absmax, Math.abs(v));
  }
  if (!signed && (lo == null || hi == null)) {
    lo = Infinity; hi = -Infinity;
    for (const v of values) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }
  for (let i = 0; i < rows * cols; i++) {
    const v = values[i] ?? 0;
    if (!Number.isFinite(v)) {            // gutter between tiles
      img.data[i * 4] = 45; img.data[i * 4 + 1] = 49; img.data[i * 4 + 2] = 60;
      img.data[i * 4 + 3] = 255; continue;
    }
    const [r, g, b] = signed ? diverging(v, absmax) : gray(v, lo, hi);
    img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}


/* Lay a list of equal-sized 2D tiles out in a near-square grid, separated by
   a 1px gutter. Used for conv filter banks and feature maps. */
function tileGrid(tiles, H, W, note) {
  const n = tiles.length;
  const gx = Math.ceil(Math.sqrt(n));
  const gy = Math.ceil(n / gx);
  const cols = gx * (W + 1) - 1, rows = gy * (H + 1) - 1;
  // Gutters carry NaN so drawHeat paints them as background, not as zeros
  // (zero is a meaningful value in signed data and would read as a real cell).
  const out = new Float64Array(rows * cols).fill(NaN);
  tiles.forEach((tile, k) => {
    const ox = (k % gx) * (W + 1), oy = Math.floor(k / gx) * (H + 1);
    for (let r = 0; r < H; r++)
      for (let c = 0; c < W; c++)
        out[(oy + r) * cols + ox + c] = tile[r * W + c];
  });
  return { rows, cols, values: out, note };
}

/* Choose how to lay a flat array out as a picture.
   (1,1024) is really a 32x32 image; (1024,46) is a matrix; (1,46) is a row. */
function layoutFor(t) {
  const sh = t.shape, n = t.values.length;
  const img = TRACE?.meta?.img_size || 32;
  if (t.downsample) return { rows: t.downsample.shape[0], cols: t.downsample.shape[1],
                             values: t.downsample.values, note: 'block-mean downsample' };
  if (sh.length === 2 && sh[0] === 1 && sh[1] === img * img)
    return { rows: img, cols: img, values: t.values, note: 'reshaped to 32×32' };
  if (sh.length === 4 && sh[0] === 1 && sh[1] === 1 && sh[2] === img)
    return { rows: img, cols: img, values: t.values, note: null };
  if (sh.length === 1 && sh[0] === img * img)
    return { rows: img, cols: img, values: t.values, note: 'reshaped to 32×32' };
  if (sh.length === 2) {
    const r = Math.min(sh[0], Math.floor(n / sh[1])) || 1;
    return { rows: r, cols: sh[1], values: t.values.slice(0, r * sh[1]), note: null };
  }
  if (sh.length === 4) {
    // (N,C,H,W) feature maps, or (F,C,kh,kw) conv filters.
    // Tile every map/filter into one grid image with a 1px gutter, so you can
    // see all 16/32/64 channels at once instead of one representative.
    const [A, B, H, W] = sh;
    const perTile = H * W;
    // Feature maps: first sample, all C channels. Filters: all F, first
    // input channel (a 16->32 filter bank is 512 tiny images otherwise).
    const isFeatureMap = t.name && !t.name.includes('W');
    const count = isFeatureMap ? B : A;
    const stride = isFeatureMap ? perTile : B * perTile;
    const tiles = [];
    for (let i = 0; i < count; i++) {
      const off = i * stride;
      if (off + perTile > t.values.length) break;
      tiles.push(t.values.slice(off, off + perTile));
    }
    if (!tiles.length) return { rows: H, cols: W, values: t.values.slice(0, perTile), note: null };
    return tileGrid(tiles, H, W,
      `${tiles.length} ${isFeatureMap ? 'channels' : 'filters'}, tiled`);
  }
  const cols = Math.min(n, 46), rows = Math.ceil(n / cols);
  return { rows, cols, values: t.values, note: null };
}

function fmt(x) {
  if (x == null) return '—';
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return x.toExponential(2);
  return x.toFixed(4);
}

/* ---------------- tensor cards ---------------- */

function tensorCard(t, kind) {
  const el = document.createElement('div');
  el.className = 'tensor';
  const lay = layoutFor(t);
  const signed = kind === 'grad' || kind === 'param' ||
                 (t.stats && t.stats.min < -1e-9);

  el.innerHTML = `<div class="thd">
      <span class="tname">${t.name}</span>
      <span class="tshape">${t.dtype} (${t.shape.join('×')})</span>
    </div>
    <div class="tstats">min ${fmt(t.stats?.min)} · max ${fmt(t.stats?.max)} · mean ${fmt(t.stats?.mean)} · std ${fmt(t.stats?.std)}</div>`;

  const c = document.createElement('canvas');
  el.appendChild(c);
  drawHeat(c, lay.values, lay.rows, lay.cols, { signed });
  // Scale small pictures up to something readable without blurring.
  const target = Math.min(360, Math.max(120, lay.cols * 7));
  c.style.width = target + 'px';
  c.style.height = Math.max(10, Math.round(target * lay.rows / lay.cols)) + 'px';

  const notes = [];
  if (lay.note) notes.push(lay.note);
  if (t.truncated) notes.push(`showing first ${t.values.length} of ${t.size} values`);
  notes.push(signed ? 'red = positive, blue = negative' : 'white = high');
  const n = document.createElement('div');
  n.className = 'trunc'; n.textContent = notes.join(' · ');
  el.appendChild(n);
  return el;
}

/* ---------------- network diagram ---------------- */

function renderNet() {
  const box = $('#netDiagram');
  box.innerHTML = '';
  const step = TRACE.steps[STEP];
  const backward = step.phase === 'backward';
  const nodes = TRACE.network;

  const inp = document.createElement('div');
  inp.className = 'nodebox' + (step.layer === 'input' ? ' active' : '');
  inp.innerHTML = `<div class="nname">input</div><div class="nshape">${
    nodes.length ? nodes[0].in_shape.join('×') : ''}</div>`;
  box.appendChild(inp);

  nodes.forEach((nd) => {
    const a = document.createElement('span');
    a.className = 'arrow ' + (backward ? 'bwd' : 'fwd');
    a.textContent = backward ? '◀' : '▶';
    box.appendChild(a);

    const d = document.createElement('div');
    const isActive = nd.name === step.layer;
    d.className = 'nodebox' + (isActive ? ' active' : '') + (isActive && backward ? ' bwd' : '');
    const ps = nd.params.map(p => `${p.name}${p.shape.join('×')}`).join(' ');
    d.innerHTML = `<div class="nname">${nd.name}</div>
      <div class="nshape">${nd.in_shape.join('×')} → ${nd.out_shape.join('×')}</div>
      ${ps ? `<div class="nshape">${ps}</div>` : ''}`;
    box.appendChild(d);
  });
}

/* ---------------- code pane ---------------- */

function executedLines(step) {
  // De-duplicate consecutive repeats so stepping doesn't stutter on loops.
  const out = [];
  for (const [f, ln] of (step.lines || [])) {
    const last = out[out.length - 1];
    if (!last || last[0] !== f || last[1] !== ln) out.push([f, ln]);
  }
  return out;
}

function renderCode() {
  const step = TRACE.steps[STEP];
  const exec = executedLines(step);
  const cur = exec[LINE] || null;
  const file = cur ? cur[0] : step.file;
  const src = TRACE.source_files[file];
  $('#codeFile').textContent = file || '—';

  const box = $('#codeBox');
  if (!src) { box.innerHTML = `<div class="cl dim"><span class="ln"></span>source not captured</div>`; return; }

  const execSet = new Set(exec.filter(e => e[0] === file).map(e => e[1]));
  const lines = src.split('\n');
  const lo = step.line_start || 1, hi = step.line_end || lines.length;

  box.innerHTML = lines.map((text, i) => {
    const n = i + 1;
    let cls = 'cl';
    if (n >= lo && n <= hi) cls += ' inrange';
    if (execSet.has(n)) cls += ' executed';
    if (cur && cur[0] === file && cur[1] === n) cls += ' current';
    return `<div class="${cls}" data-n="${n}"><span class="ln">${n}</span>${
      text.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c])) || ' '}</div>`;
  }).join('');

  const target = box.querySelector('.cl.current') || box.querySelector('.cl.inrange');
  if (target) box.scrollTop = target.offsetTop - box.clientHeight / 2;

  $('#lineInfo').textContent = exec.length
    ? `executed line ${LINE + 1}/${exec.length}  ·  line ${cur[1]}`
    : `lines ${lo}–${hi}`;
}

/* ---------------- probabilities ---------------- */

function renderProbs() {
  const box = $('#probsBox');
  box.innerHTML = '';
  // Find the most recent probs tensor at or before the current step.
  let probs = null;
  for (let i = STEP; i >= 0; i--) {
    const t = (TRACE.steps[i].outputs || []).find(o => o.name === 'probs');
    if (t) { probs = t; break; }
  }
  if (!probs) { box.innerHTML = '<div class="dim" style="font-size:12px">probabilities appear once the loss step runs</div>'; return; }

  const vals = probs.values;
  const glyphs = TRACE.meta.glyphs || [], names = TRACE.meta.class_names || [];
  const top = vals.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  const truth = TRACE.sample ? TRACE.sample.label : -1;
  for (const [v, i] of top) {
    const row = document.createElement('div');
    row.className = 'prow' + (i === truth ? ' true' : '');
    row.innerHTML = `<span class="pg">${glyphs[i] || '?'}</span>
      <span class="dim" style="width:92px;overflow:hidden;text-overflow:ellipsis">${(names[i] || i)}</span>
      <span class="pbar"><span class="pfill" style="width:${(v * 100).toFixed(1)}%"></span></span>
      <span class="pv">${(v * 100).toFixed(1)}%</span>`;
    box.appendChild(row);
  }
}

/* ---------------- step rendering ---------------- */

function renderStep() {
  const step = TRACE.steps[STEP];
  $('#stepTitle').textContent = `${step.op}`;
  const badge = $('#phaseBadge');
  badge.textContent = step.phase;
  badge.className = 'badge ' + (step.phase === 'backward' ? 'bwd' : 'fwd');
  $('#stepNote').textContent = step.note || '';
  $('#stepLabel').textContent = `step ${STEP + 1}/${TRACE.steps.length} — ${step.layer}`;
  $('#stepRange').value = STEP;

  const box = $('#tensors');
  box.innerHTML = '';
  const sections = [
    ['inputs', step.inputs, 'act'],
    ['outputs', step.outputs, 'act'],
    ['parameters', step.params, 'param'],
    ['gradients', step.grads, 'grad'],
  ];
  for (const [title, arr, kind] of sections) {
    if (!arr || !arr.length) continue;
    const h = document.createElement('div');
    h.className = 'dim'; h.style.fontSize = '11px';
    h.style.textTransform = 'uppercase'; h.style.letterSpacing = '.6px';
    h.textContent = title;
    box.appendChild(h);
    arr.forEach(t => box.appendChild(tensorCard(t, kind)));
  }

  renderNet(); renderCode(); renderProbs();
}

function setStep(i) {
  STEP = Math.max(0, Math.min(TRACE.steps.length - 1, i));
  LINE = 0;
  renderStep();
}
function setLine(i) {
  const exec = executedLines(TRACE.steps[STEP]);
  if (!exec.length) return;
  LINE = Math.max(0, Math.min(exec.length - 1, i));
  renderCode();
}

/* ---------------- sample image ---------------- */

function renderSample() {
  const s = TRACE.sample;
  const c = $('#sampleCanvas');
  if (!s) { c.getContext('2d').clearRect(0, 0, 32, 32); $('#sampleLabel').textContent = ''; return; }
  const img = TRACE.meta.img_size || 32;
  drawHeat(c, s.pixels, img, img, { signed: false, lo: 0, hi: 1 });
  $('#sampleLabel').textContent = `${s.glyph} (class ${s.label})`;
}

/* ---------------- weights view ---------------- */

function renderWeightsView() {
  const snapSel = $('#snapSelect'), parSel = $('#paramSelect');
  const snap = TRACE.snapshots[+snapSel.value];
  if (!snap) return;
  const p = snap.params[+parSel.value];
  const grid = $('#weightGrid');
  grid.innerHTML = '';
  $('#snapStats').textContent =
    `epoch ${snap.epoch} · ${p.shape.join('×')} · min ${fmt(p.stats?.min)} max ${fmt(p.stats?.max)} std ${fmt(p.stats?.std)}`;

  const img = TRACE.meta.img_size || 32, pix = img * img;
  const glyphs = TRACE.meta.glyphs || [];

  // (pix, K): each COLUMN is a template/receptive field over the input image.
  // K == n_classes for the softmax layer (one template per character);
  // K == hidden for the MLP's first layer (one receptive field per unit).
  if (p.shape.length === 2 && p.shape[0] === pix && !p.truncated) {
    const [rows, cols] = p.shape;
    const perClass = cols === (TRACE.meta.n_classes || 46);
    let absmax = 0; for (const v of p.values) absmax = Math.max(absmax, Math.abs(v));
    for (let k = 0; k < cols; k++) {
      const col = new Float64Array(pix);
      for (let j = 0; j < rows; j++) col[j] = p.values[j * cols + k];
      const cell = document.createElement('div');
      cell.className = 'wcell';
      const cv = document.createElement('canvas');
      cell.appendChild(cv);
      drawHeat(cv, col, img, img, { signed: true, absmax });
      if (perClass) {
        const lab = document.createElement('div');
        lab.className = 'wg'; lab.textContent = glyphs[k] || k;
        cell.appendChild(lab);
      }
      const idx = document.createElement('div');
      idx.className = 'wi';
      idx.textContent = perClass ? k : `unit ${k}`;
      cell.appendChild(idx);
      grid.appendChild(cell);
    }
    return;
  }

  // Conv filter bank (F, C, kh, kw): one cell per output filter, each cell
  // showing that filter tiled across its C input channels.
  if (p.shape.length === 4 && !p.truncated) {
    const [F, C, kh, kw] = p.shape, per = kh * kw;
    let absmax = 0; for (const v of p.values) absmax = Math.max(absmax, Math.abs(v));
    for (let f = 0; f < F; f++) {
      const tiles = [];
      for (let c = 0; c < C; c++) {
        const off = (f * C + c) * per;
        tiles.push(p.values.slice(off, off + per));
      }
      const lay = tileGrid(tiles, kh, kw, null);
      const cell = document.createElement('div');
      cell.className = 'wcell';
      const cv = document.createElement('canvas');
      cell.appendChild(cv);
      drawHeat(cv, lay.values, lay.rows, lay.cols, { signed: true, absmax });
      const idx = document.createElement('div');
      idx.className = 'wi'; idx.textContent = `filter ${f}`;
      cell.appendChild(idx);
      grid.appendChild(cell);
    }
    return;
  }

  // Anything else: one heatmap of the whole thing.
  const cell = document.createElement('div');
  cell.className = 'wcell'; cell.style.gridColumn = '1 / -1';
  const cv = document.createElement('canvas');
  cell.appendChild(cv);
  const lay = layoutFor(p);
  drawHeat(cv, lay.values, lay.rows, lay.cols, { signed: true });
  cv.style.maxWidth = '100%';
  grid.appendChild(cell);
}

/* ---------------- curves ---------------- */

function plot(canvas, series, yLabel, opts = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 54, padR = 14, padT = 14, padB = 34;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#161922'; ctx.fillRect(0, 0, W, H);

  const xs = TRACE.history.epoch;
  if (!xs.length) return;
  let ymin = opts.ymin, ymax = opts.ymax;
  if (ymin == null) { ymin = Infinity; ymax = -Infinity;
    for (const s of series) for (const v of s.data) { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); } }
  if (ymax === ymin) ymax = ymin + 1;
  const pad = (ymax - ymin) * 0.08; ymin -= pad; ymax += pad;

  const X = (i) => padL + (W - padL - padR) * (xs.length > 1 ? i / (xs.length - 1) : 0.5);
  const Y = (v) => padT + (H - padT - padB) * (1 - (v - ymin) / (ymax - ymin));

  ctx.strokeStyle = '#262b38'; ctx.fillStyle = '#8b93a7';
  ctx.font = '11px ui-monospace,Menlo,monospace'; ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const v = ymin + (ymax - ymin) * g / 4, y = Y(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(v.toFixed(opts.decimals ?? 2), padL - 8, y + 4);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i < xs.length; i += Math.max(1, Math.ceil(xs.length / 10)))
    ctx.fillText(xs[i], X(i), H - 12);
  ctx.fillText('epoch', W / 2, H - 1);

  series.forEach((s) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
    s.data.forEach((v, i) => i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)));
    ctx.stroke();
    ctx.fillStyle = s.color;
    s.data.forEach((v, i) => { ctx.beginPath(); ctx.arc(X(i), Y(v), 2.4, 0, 7); ctx.fill(); });
  });

  let lx = padL + 10;
  series.forEach((s) => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, padT + 4, 14, 3);
    ctx.fillStyle = '#e6e9f0'; ctx.textAlign = 'left';
    ctx.fillText(s.label, lx + 20, padT + 9);
    lx += 26 + ctx.measureText(s.label).width;
  });
}

function renderCurves() {
  const h = TRACE.history;
  plot($('#lossCanvas'), [{ label: 'train loss', data: h.train_loss, color: '#6ea8fe' }],
       'loss', { decimals: 2 });
  plot($('#accCanvas'), [
    { label: 'train acc', data: h.train_acc, color: '#4ade80' },
    { label: 'test acc', data: h.test_acc, color: '#f0883e' },
  ], 'acc', { ymin: 0, ymax: 1, decimals: 2 });

  const hp = TRACE.meta.hyperparams || {};
  $('#hyper').innerHTML = Object.entries(hp)
    .map(([k, v]) => `<span>${k} = ${v}</span>`).join('') +
    (TRACE.final ? `<span>final test acc = ${(TRACE.final.test_acc * 100).toFixed(2)}%</span>` : '');
}

/* ---------------- loading / wiring ---------------- */

async function loadTrace(key) {
  $('#status').textContent = `loading ${key}…`;
  const r = await fetch(`../traces/${key}.json`, { cache: 'no-store' });
  if (!r.ok) throw new Error(`${r.status} fetching ${key}.json`);
  TRACE = await r.json();
  STEP = 0; LINE = 0;

  $('#stepRange').max = Math.max(0, TRACE.steps.length - 1);
  $('#accBadge').textContent = TRACE.final
    ? `test ${(TRACE.final.test_acc * 100).toFixed(2)}%` : '—';

  const snapSel = $('#snapSelect');
  snapSel.innerHTML = TRACE.snapshots
    .map((s, i) => `<option value="${i}">epoch ${s.epoch}</option>`).join('');
  snapSel.value = Math.max(0, TRACE.snapshots.length - 1);
  const parSel = $('#paramSelect');
  parSel.innerHTML = (TRACE.snapshots[0]?.params || [])
    .map((p, i) => `<option value="${i}">${p.name}</option>`).join('');

  renderSample(); renderStep(); renderWeightsView(); renderCurves();
  CONF_SEL = null;
  if ($('#view-confusion').classList.contains('active'))
    await loadEval().then(renderConfusion);
  $('#status').textContent =
    `${TRACE.title} · traced ${TRACE.created} · ${TRACE.steps.length} steps · ` +
    `${TRACE.history.epoch.length} epochs logged`;
}

async function init() {
  let index;
  try {
    const r = await fetch('../traces/index.json', { cache: 'no-store' });
    index = await r.json();
  } catch (e) {
    $('#status').textContent =
      'Could not read ../traces/index.json — serve the PROJECT ROOT ' +
      '(python -m http.server 8000) and open /viz/, not the viz folder itself.';
    return;
  }
  const sel = $('#modelSelect');
  sel.innerHTML = index.traces.map(t =>
    `<option value="${t.key}">${t.title}${t.test_acc != null
      ? ` — ${(t.test_acc * 100).toFixed(1)}%` : ''}</option>`).join('');
  sel.onchange = () => loadTrace(sel.value).catch(e => $('#status').textContent = e.message);
  // Arriving from the Test page via "Trace this".
  const params = new URLSearchParams(location.search);
  if (params.get('drawn') === '1' && sessionStorage.getItem('drawnSample')) {
    const key = params.get('model') || index.traces[0]?.key;
    const opt = document.createElement('option');
    opt.value = '__drawn__';
    opt.textContent = `\u270e your drawing (${key})`;
    sel.insertBefore(opt, sel.firstChild);
    sel.value = '__drawn__';
    sel.onchange = () => (sel.value === '__drawn__'
      ? loadDrawn(key) : loadTrace(sel.value))
      .catch(e => $('#status').textContent = e.message);
    try { await loadDrawn(key); return; }
    catch (e) { $('#status').textContent = e.message; }
  }
  if (index.traces.length) await loadTrace(index.traces[0].key);
}

$('#btnFirst').onclick = () => setStep(0);
$('#btnPrev').onclick = () => setStep(STEP - 1);
$('#btnNext').onclick = () => setStep(STEP + 1);
$('#btnLast').onclick = () => setStep(TRACE.steps.length - 1);
$('#stepRange').oninput = (e) => setStep(+e.target.value);
$('#btnLinePrev').onclick = () => setLine(LINE - 1);
$('#btnLineNext').onclick = () => setLine(LINE + 1);

$('#btnPlay').onclick = function () {
  if (PLAYING) { clearInterval(PLAYING); PLAYING = null; this.textContent = '▶ play'; return; }
  this.textContent = '❚❚ pause';
  PLAYING = setInterval(() => {
    const exec = executedLines(TRACE.steps[STEP]);
    if (LINE < exec.length - 1) setLine(LINE + 1);
    else if (STEP < TRACE.steps.length - 1) setStep(STEP + 1);
    else { clearInterval(PLAYING); PLAYING = null; $('#btnPlay').textContent = '▶ play'; }
  }, 240);
};

document.addEventListener('keydown', (e) => {
  if (!TRACE || e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowRight') { setStep(STEP + 1); e.preventDefault(); }
  if (e.key === 'ArrowLeft') { setStep(STEP - 1); e.preventDefault(); }
  if (e.key === 'ArrowDown') { setLine(LINE + 1); e.preventDefault(); }
  if (e.key === 'ArrowUp') { setLine(LINE - 1); e.preventDefault(); }
});

$$('.tab').forEach(t => t.onclick = () => {
  $$('.tab').forEach(x => x.classList.remove('active'));
  $$('.view').forEach(x => x.classList.remove('active'));
  t.classList.add('active');
  $('#view-' + t.dataset.view).classList.add('active');
  if (t.dataset.view === 'curves') renderCurves();
  if (t.dataset.view === 'weights') renderWeightsView();
  if (t.dataset.view === 'confusion') loadEval().then(renderConfusion);
});
$('#snapSelect').onchange = renderWeightsView;
$('#paramSelect').onchange = renderWeightsView;

init().catch(e => { $('#status').textContent = e.message; });

/* ======================= confusion matrix view ======================= */

let EVAL = null;        // traces/eval.json, loaded once
let CONF_SEL = null;    // [i, j] cell highlighted from the pair list

async function loadEval() {
  if (EVAL !== null) return EVAL;
  try {
    const r = await fetch('../traces/eval.json', { cache: 'no-store' });
    EVAL = r.ok ? await r.json() : false;
  } catch (e) { EVAL = false; }
  return EVAL;
}

/* Magma-ish ramp: dark -> purple -> orange -> pale. Perceptually ordered,
   so "bigger" always reads as "brighter" rather than just "different". */
function magma(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [[0,[8,8,20]], [0.25,[70,20,90]], [0.5,[160,45,85]],
                 [0.75,[232,110,55]], [1,[252,232,190]]];
  for (let k = 1; k < stops.length; k++) {
    if (t <= stops[k][0]) {
      const [t0, c0] = stops[k - 1], [t1, c1] = stops[k];
      const f = (t - t0) / (t1 - t0);
      return c0.map((v, i) => Math.round(v + f * (c1[i] - v)));
    }
  }
  return stops[stops.length - 1][1];
}

function renderConfusion() {
  const box = $('#confCanvas');
  if (!EVAL || !EVAL.models || !TRACE) return;
  const m = EVAL.models[TRACE.model_key];
  const info = $('#confInfo');
  if (!m) {
    info.textContent = `no evaluation data for "${TRACE.model_key}" — run evaluate.py`;
    box.getContext('2d').clearRect(0, 0, box.width, box.height);
    $('#pairList').innerHTML = ''; $('#hardList').innerHTML = '';
    return;
  }

  const K = EVAL.meta.n_classes, glyphs = EVAL.meta.glyphs, names = EVAL.meta.class_names;
  const C = m.confusion;
  const mode = $('#confScale').value;
  const hideDiag = $('#hideDiag').checked;

  // Build the value we actually colour by.
  const vals = [];
  let vmax = 0;
  for (let i = 0; i < K; i++) {
    const rowSum = C[i].reduce((a, b) => a + b, 0) || 1;
    const row = [];
    for (let j = 0; j < K; j++) {
      let v = C[i][j];
      if (hideDiag && i === j) v = 0;
      if (mode === 'log') v = Math.log10(v + 1);
      else if (mode === 'rownorm') v = v / rowSum;
      row.push(v);
      vmax = Math.max(vmax, v);
    }
    vals.push(row);
  }
  if (vmax === 0) vmax = 1;

  // Draw with a margin for the glyph axis labels.
  const pad = 30, cell = Math.floor((box.width - pad) / K), size = pad + cell * K;
  box.width = size; box.height = size;
  const ctx = box.getContext('2d');
  ctx.fillStyle = '#161922'; ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < K; i++) {
    for (let j = 0; j < K; j++) {
      const [r, g, b] = magma(vals[i][j] / vmax);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(pad + j * cell, pad + i * cell, cell - 1, cell - 1);
    }
  }
  // Axis glyphs.
  ctx.font = `${Math.min(13, cell)}px system-ui, sans-serif`;
  ctx.fillStyle = '#8b93a7'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (let k = 0; k < K; k++) {
    ctx.fillText(glyphs[k], pad + k * cell + cell / 2, pad / 2);       // predicted, top
    ctx.fillText(glyphs[k], pad / 2, pad + k * cell + cell / 2);       // true, left
  }
  if (CONF_SEL) {
    ctx.strokeStyle = '#6ea8fe'; ctx.lineWidth = 2;
    for (const [i, j] of [CONF_SEL, [CONF_SEL[1], CONF_SEL[0]]])
      ctx.strokeRect(pad + j * cell - 1, pad + i * cell - 1, cell + 1, cell + 1);
  }

  info.textContent = `${m.n_test} test images · accuracy ${(m.accuracy * 100).toFixed(2)}%` +
    ` · ${hideDiag ? 'diagonal hidden, so colour is error only' : 'diagonal shown'}`;

  // Hover readout: which cell, and what it means in words.
  box.onmousemove = (ev) => {
    const r = box.getBoundingClientRect();
    const x = (ev.clientX - r.left) * (box.width / r.width);
    const y = (ev.clientY - r.top) * (box.height / r.height);
    const j = Math.floor((x - pad) / cell), i = Math.floor((y - pad) / cell);
    if (i < 0 || j < 0 || i >= K || j >= K) { $('#confHover').textContent = 'hover a cell'; return; }
    $('#confHover').textContent = i === j
      ? `${glyphs[i]} correct ${C[i][i]}/300 (recall ${(m.recall[i] * 100).toFixed(1)}%)`
      : `true ${glyphs[i]} ${names[i]} → called ${glyphs[j]} ${names[j]} : ${C[i][j]}`;
  };
  box.onmouseleave = () => { $('#confHover').textContent = 'hover a cell'; };

  // Pair list.
  const pl = $('#pairList');
  pl.innerHTML = '';
  m.pairs.slice(0, 12).forEach((p) => {
    const row = document.createElement('div');
    row.className = 'pairrow';
    row.innerHTML = `<span class="pg">${p.a_glyph}</span><span class="dim">↔</span>
      <span class="pg">${p.b_glyph}</span>
      <span class="pn">${p.a_name} / ${p.b_name}</span>
      <span class="pc">${p.total}</span>`;
    row.onclick = () => {
      CONF_SEL = (CONF_SEL && CONF_SEL[0] === p.a && CONF_SEL[1] === p.b)
        ? null : [p.a, p.b];
      renderConfusion();
    };
    if (CONF_SEL && CONF_SEL[0] === p.a && CONF_SEL[1] === p.b) row.classList.add('sel');
    pl.appendChild(row);
  });

  // Hardest classes by recall.
  const hl = $('#hardList');
  hl.innerHTML = '';
  m.recall.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).slice(0, 10)
    .forEach(([v, i]) => {
      const row = C[i].map((c, j) => [j === i ? -1 : c, j]).sort((a, b) => b[0] - a[0])[0];
      const d = document.createElement('div');
      d.className = 'pairrow';
      d.innerHTML = `<span class="pg">${glyphs[i]}</span>
        <span class="pn">${names[i]} · mostly called ${glyphs[row[1]]}</span>
        <span class="pc">${(v * 100).toFixed(1)}%</span>`;
      hl.appendChild(d);
    });
}

$('#confScale').onchange = renderConfusion;
$('#hideDiag').onchange = renderConfusion;

/* ================= "Trace this": a drawing from the Test page =================

   The recorded traces come from Python. A drawing has no Python run behind it,
   so we build its trace in the browser: run predict.js forward, then splice the
   resulting activations into the RECORDED trace for the same model, keeping its
   source files, line ranges and executed-line sequences.

   That reuse is legitimate rather than a shortcut: predict.js executes the same
   architecture with the same weights, and check.html verifies the two agree to
   ~1e-6 on real test images. The code being highlighted really is the code that
   computed these numbers -- just its NumPy twin.

   Backward is NOT included. A drawing has no true label, so there is no loss to
   differentiate; the forward activations are what "step through my own
   handwriting" actually means.                                               */

function jsTensor(name, arr, shape) {
  const vals = Array.from(arr, v => Math.round(v * 1e5) / 1e5);
  let min = Infinity, max = -Infinity, sum = 0;
  for (const v of arr) { if (v < min) min = v; if (v > max) max = v; sum += v; }
  const mean = arr.length ? sum / arr.length : 0;
  let sq = 0;
  for (const v of arr) sq += (v - mean) * (v - mean);
  const r5 = (x) => Math.round(x * 1e5) / 1e5;
  return {
    name, shape, size: arr.length, dtype: 'float32',
    stats: { min: r5(min), max: r5(max), mean: r5(mean),
             std: r5(Math.sqrt(arr.length ? sq / arr.length : 0)),
             absmax: r5(Math.max(Math.abs(min), Math.abs(max))) },
    values: vals, truncated: false,
  };
}

async function buildDrawnTrace(modelKey) {
  const raw = sessionStorage.getItem('drawnSample');
  if (!raw) throw new Error('no drawing handed over — draw one on the Test page');
  const drawn = JSON.parse(raw);

  // Template: the recorded trace supplies source code and line numbers.
  const tmpl = await fetch(`../traces/${modelKey}.json`, { cache: 'no-store' })
    .then(r => { if (!r.ok) throw new Error(`no recorded trace for ${modelKey}`); return r.json(); });

  const model = await Net.load(modelKey);
  model.key = modelKey;
  const norm = Float32Array.from(drawn.norm);
  const { acts, probs } = Net.forward(model, norm, true);

  const fwd = tmpl.steps.filter(s => s.phase === 'forward');
  if (fwd.length !== acts.length)
    throw new Error(`trace template has ${fwd.length} forward steps but the JS ` +
                    `forward produced ${acts.length} activations`);

  const S = tmpl.meta.img_size || 32;
  const steps = fwd.map((st, i) => {
    const a = acts[i];
    const shape = (a.H > 1 || a.C > 1 && a.W > 1) ? [1, a.C, a.H, a.W] : [1, a.data.length];
    const out = jsTensor(i === 0 ? 'x' : (st.outputs?.[0]?.name || 'out'), a.data, shape);
    const step = Object.assign({}, st, {
      i,
      inputs: i === 0 ? [] : [Object.assign({}, steps_prev_out(i))],
      outputs: [out],
      grads: [],
      note: i === 0
        ? 'your drawing, preprocessed exactly as the training data was'
        : (a.type === 'Softmax'
            ? `predicted class ${drawn.pred} (${tmpl.meta.glyphs[drawn.pred]})`
            : st.note),
    });
    return step;
    function steps_prev_out() {
      const prev = acts[i - 1];
      const ps = (prev.H > 1 || prev.C > 1 && prev.W > 1)
        ? [1, prev.C, prev.H, prev.W] : [1, prev.data.length];
      return jsTensor('x', prev.data, ps);
    }
  });

  // Keep the parameter tensors from the recorded trace: same weights, and
  // re-sending them from JS would only add megabytes.
  steps.forEach((st, i) => { st.params = fwd[i].params || []; });

  const probsStep = steps[steps.length - 1];
  probsStep.outputs = [jsTensor('probs', probs, [1, probs.length])];

  return {
    model_key: `${modelKey}__drawn`,
    title: `✎ your drawing — ${tmpl.title}`,
    created: new Date(drawn.created).toLocaleString(),
    meta: tmpl.meta,
    sample: {
      pixels: drawn.gray,
      normalized: drawn.norm,
      label: drawn.pred,
      class_name: tmpl.meta.class_names[drawn.pred] + ' (predicted)',
      glyph: tmpl.meta.glyphs[drawn.pred],
    },
    network: tmpl.network,
    steps,
    history: { epoch: [], train_loss: [], train_acc: [], test_acc: [], lr: [], seconds: [] },
    snapshots: tmpl.snapshots,
    notes: ['forward pass computed in the browser by predict.js'],
    source_files: tmpl.source_files,
    final: tmpl.final,
    drawn: true,
  };
}

async function loadDrawn(modelKey) {
  $('#status').textContent = 'running your drawing through the network…';
  TRACE = await buildDrawnTrace(modelKey);
  STEP = 0; LINE = 0;
  $('#stepRange').max = Math.max(0, TRACE.steps.length - 1);
  $('#accBadge').textContent = 'your drawing';
  const snapSel = $('#snapSelect');
  snapSel.innerHTML = TRACE.snapshots
    .map((s, i) => `<option value="${i}">epoch ${s.epoch}</option>`).join('');
  snapSel.value = Math.max(0, TRACE.snapshots.length - 1);
  $('#paramSelect').innerHTML = (TRACE.snapshots[0]?.params || [])
    .map((p, i) => `<option value="${i}">${p.name}</option>`).join('');
  CONF_SEL = null;
  renderSample(); renderStep(); renderWeightsView(); renderCurves();
  $('#status').textContent =
    `your drawing · ${TRACE.steps.length} forward steps computed in the browser · ` +
    `backward is omitted (a drawing has no true label, so there is no loss)`;
}

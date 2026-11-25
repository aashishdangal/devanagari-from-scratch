/* Draw-a-character page.

   The whole point is step 2: preprocessing the drawing into EXACTLY the form
   the training images took. Measured over 4,000 training images, every glyph
   is stretched to fill the central 28x28 with a uniform 2px margin -- median
   bounding box rows 2..29 and cols 2..29, median glyph size 28x28, and 0% of
   images touch the outer border. Aspect ratio is NOT preserved.

   Getting that wrong is the difference between 98% and nonsense, and it fails
   silently: the model always returns *a* prediction.                        */

const $ = (s) => document.querySelector(s);

let MODEL = null;
let STROKES = [];          // [[{x,y}...], ...] in canvas coordinates
let DRAWING = false;
let LAST = null;           // last processed result, for "Trace this"

const PAD_SIZE = 320;
const IMG = 32, INNER = 28, MARGIN = 2;   // (32 - 28) / 2 = 2 px each side
const INK_THRESHOLD = 40 / 255;           // same cut used to measure the dataset

/* ---------------- drawing ---------------- */

function redraw() {
  const c = $('#pad'), ctx = c.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = '#000';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = +$('#brush').value;
  for (const stroke of STROKES) {
    if (stroke.length === 1) {              // a dot: draw it as a filled disc
      ctx.beginPath();
      ctx.arc(stroke[0].x, stroke[0].y, ctx.lineWidth / 2, 0, 7);
      ctx.fillStyle = '#000'; ctx.fill();
      continue;
    }
    ctx.beginPath();
    stroke.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.stroke();
  }
}

function padPoint(ev) {
  const c = $('#pad'), r = c.getBoundingClientRect();
  const t = ev.touches ? ev.touches[0] : ev;
  return { x: (t.clientX - r.left) * (c.width / r.width),
           y: (t.clientY - r.top) * (c.height / r.height) };
}

function startStroke(ev) { ev.preventDefault(); DRAWING = true; STROKES.push([padPoint(ev)]); redraw(); }
function moveStroke(ev) {
  if (!DRAWING) return;
  ev.preventDefault();
  STROKES[STROKES.length - 1].push(padPoint(ev));
  redraw();
}
function endStroke() { if (DRAWING) { DRAWING = false; predict(); } }

/* ---------------- preprocessing ---------------- */

/* Canvas -> Float32Array(1024), normalized exactly as data.py does.
   Returns null when the canvas is blank. */
function preprocess() {
  const pad = $('#pad');
  const src = pad.getContext('2d').getImageData(0, 0, pad.width, pad.height);

  // 1. INVERT. The canvas is black ink on white; the dataset is white ink on
  //    black (background 0, stroke ~255). Feeding the canvas straight in would
  //    hand the model a photographic negative of what it was trained on.
  const N = pad.width, ink = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    const lum = (src.data[i * 4] + src.data[i * 4 + 1] + src.data[i * 4 + 2]) / 3;
    ink[i] = (255 - lum) / 255;
  }

  // 2. CROP to the ink bounding box, using the same threshold the dataset was
  //    measured with. This is what makes position and size irrelevant.
  let top = N, bot = -1, left = N, right = -1;
  for (let y = 0; y < N; y++)
    for (let x = 0; x < N; x++)
      if (ink[y * N + x] > INK_THRESHOLD) {
        if (y < top) top = y;
        if (y > bot) bot = y;
        if (x < left) left = x;
        if (x > right) right = x;
      }
  if (bot < 0) return null;                       // nothing drawn

  const bw = right - left + 1, bh = bot - top + 1;

  // 3. STRETCH the crop to 28x28 and pad 2px to 32x32.
  //    Stretch, not fit-with-aspect: measured over the training set, glyph
  //    width and height are both 28 px at the median, so the dataset itself
  //    does not preserve aspect ratio. Letting the browser resample gives the
  //    soft stroke edges the scanned originals have.
  const crop = document.createElement('canvas');
  crop.width = bw; crop.height = bh;
  const cctx = crop.getContext('2d');
  const cimg = cctx.createImageData(bw, bh);
  for (let y = 0; y < bh; y++)
    for (let x = 0; x < bw; x++) {
      const v = Math.round(ink[(top + y) * N + (left + x)] * 255);
      const o = (y * bw + x) * 4;
      cimg.data[o] = cimg.data[o + 1] = cimg.data[o + 2] = v;
      cimg.data[o + 3] = 255;
    }
  cctx.putImageData(cimg, 0, 0);

  const out = document.createElement('canvas');
  out.width = IMG; out.height = IMG;
  const octx = out.getContext('2d');
  octx.fillStyle = '#000';
  octx.fillRect(0, 0, IMG, IMG);
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = 'high';
  octx.drawImage(crop, MARGIN, MARGIN, INNER, INNER);

  const fin = octx.getImageData(0, 0, IMG, IMG);
  const gray = new Float32Array(IMG * IMG);
  for (let i = 0; i < IMG * IMG; i++) gray[i] = fin.data[i * 4] / 255;

  // 4. NORMALIZE: x/255 - pixel_mean, the contract recorded in meta.json.
  //    gray is already /255, so only the scalar mean is left to subtract.
  const mean = MODEL.pixel_mean;
  const norm = new Float32Array(IMG * IMG);
  for (let i = 0; i < gray.length; i++) norm[i] = gray[i] - mean;

  return { ink, N, top, left, bw, bh, gray, norm };
}

/* ---------------- display ---------------- */

function showGray(canvas, values, w, h) {
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const g = Math.max(0, Math.min(255, Math.round(values[i] * 255)));
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = g;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function renderTop5(probs) {
  const box = $('#top5');
  box.innerHTML = '';
  for (const { index, prob } of Net.topK(probs, 5)) {
    const row = document.createElement('div');
    row.className = 'prow';
    row.innerHTML = `<span class="pg" style="font-size:22px">${MODEL.glyphs[index]}</span>
      <span class="dim" style="width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${MODEL.class_names[index]}</span>
      <span class="pbar"><span class="pfill" style="width:${(prob * 100).toFixed(1)}%"></span></span>
      <span class="pv">${(prob * 100).toFixed(1)}%</span>`;
    box.appendChild(row);
  }
}

function predict() {
  if (!MODEL) return;
  const p = preprocess();
  if (!p) {
    $('#top5').innerHTML = '<span class="dim" style="font-size:12px">draw something first</span>';
    $('#procInfo').textContent = 'canvas is blank';
    [$('#sInvert'), $('#sCrop'), $('#sFinal')].forEach(c =>
      c.getContext('2d').clearRect(0, 0, c.width, c.height));
    LAST = null;
    return;
  }

  showGray($('#sInvert'), p.ink, p.N, p.N);
  const cropVals = new Float32Array(p.bw * p.bh);
  for (let y = 0; y < p.bh; y++)
    for (let x = 0; x < p.bw; x++)
      cropVals[y * p.bw + x] = p.ink[(p.top + y) * p.N + (p.left + x)];
  showGray($('#sCrop'), cropVals, p.bw, p.bh);
  showGray($('#sFinal'), p.gray, IMG, IMG);

  const inkFrac = p.gray.reduce((a, v) => a + (v > INK_THRESHOLD ? 1 : 0), 0) / p.gray.length;
  $('#procInfo').textContent =
    `bbox ${p.bw}×${p.bh} → 28×28 · ink ${(inkFrac * 100).toFixed(0)}% ` +
    `(training median 27%)`;

  const t0 = performance.now();
  const r = Net.forward(MODEL, p.norm, true);
  const ms = performance.now() - t0;
  renderTop5(r.probs);
  const best = Net.topK(r.probs, 1)[0];
  $('#predInfo').textContent =
    `${MODEL.key} · ${ms.toFixed(1)} ms · class ${best.index}`;
  LAST = { norm: p.norm, gray: p.gray, acts: r.acts, probs: r.probs,
           pred: best.index, modelKey: MODEL.key };
}

/* ---------------- wiring ---------------- */

async function selectModel(key) {
  $('#status').textContent = `loading ${key}…`;
  MODEL = await Net.load(key);
  MODEL.key = key;
  $('#status').textContent =
    `${MODEL.title} · ${MODEL.n_params.toLocaleString()} parameters · ` +
    `input ${MODEL.input} · preprocessing x/255 − ${MODEL.pixel_mean.toFixed(6)}`;
  predict();
}

async function init() {
  redraw();
  const pad = $('#pad');
  pad.addEventListener('mousedown', startStroke);
  pad.addEventListener('mousemove', moveStroke);
  window.addEventListener('mouseup', endStroke);
  pad.addEventListener('touchstart', startStroke, { passive: false });
  pad.addEventListener('touchmove', moveStroke, { passive: false });
  window.addEventListener('touchend', endStroke);

  $('#btnClear').onclick = () => { STROKES = []; redraw(); predict(); };
  $('#btnPredict').onclick = predict;
  $('#brush').oninput = (e) => { $('#brushVal').textContent = e.target.value; redraw(); };

  $('#btnTrace').onclick = () => {
    if (!LAST) { $('#status').textContent = 'draw something first'; return; }
    // Hand the drawing to the visualizer. sessionStorage is per-tab and
    // survives the navigation, which is all we need; nothing leaves the page.
    try {
      sessionStorage.setItem('drawnSample', JSON.stringify({
        norm: Array.from(LAST.norm),
        gray: Array.from(LAST.gray),
        modelKey: LAST.modelKey,
        pred: LAST.pred,
        created: Date.now(),
      }));
      location.href = `index.html?drawn=1&model=${encodeURIComponent(LAST.modelKey)}`;
    } catch (e) {
      $('#status').textContent = 'could not hand the drawing over: ' + e.message;
    }
  };

  const idx = await fetch('models/index.json', { cache: 'no-store' })
    .then(r => r.json())
    .catch(() => null);
  if (!idx) {
    $('#status').textContent =
      'No models/index.json — run: .venv/bin/python export_weights.py';
    return;
  }
  const sel = $('#modelSelect');
  sel.innerHTML = idx.models.map(m => `<option value="${m.key}">${m.title}</option>`).join('');
  sel.value = idx.models.some(m => m.key === 'cnn') ? 'cnn' : idx.models[0].key;
  sel.onchange = () => selectModel(sel.value);
  await selectModel(sel.value);
}

init().catch(e => { $('#status').textContent = e.message; });

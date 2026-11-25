/* The forward pass, written again in plain JavaScript.

   This is a deliberate re-implementation, not a port of anything: it reads
   the same weights NumPy trained and must produce the same logits. If the two
   ever disagree, one of them is wrong, and check.html says which.

   Layout conventions match layers.py exactly:
     Linear  W is (d_in, d_out) row-major, so W[j*d_out + k]
     Conv2D  W is (F, C, kh, kw) row-major
     images  are (C, H, W) row-major, one sample at a time

   Everything is Float32Array in, Float32Array out. JS arithmetic is double
   internally, so results differ from NumPy's float32 accumulation in the last
   couple of digits -- far below anything that could change an argmax.        */

const Net = (() => {

  /* ---------------- layer primitives ---------------- */

  function linear(x, W, b, dIn, dOut) {
    const out = new Float32Array(dOut);
    for (let k = 0; k < dOut; k++) out[k] = b[k];
    // Loop order j-then-k walks W contiguously, which matters: the
    // transposed order is ~5x slower here purely from cache misses.
    for (let j = 0; j < dIn; j++) {
      const xj = x[j];
      if (xj === 0) continue;                 // backgrounds are mostly zero
      const base = j * dOut;
      for (let k = 0; k < dOut; k++) out[k] += xj * W[base + k];
    }
    return out;
  }

  function relu(x) {
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] > 0 ? x[i] : 0;
    return out;
  }

  /* Direct convolution rather than im2col.

     NumPy needed im2col to hand one big matmul to BLAS, because a Python
     loop over positions would be unusable. JS has no BLAS to reach, and we
     run exactly one 32x32 image, so the direct loop is both simpler and
     faster than materializing a 9x-larger column matrix. Same arithmetic,
     same result -- im2col was always a performance device, never maths. */
  function conv2d(x, C, H, W_, W, b, F, k, stride, pad) {
    const OH = ((H + 2 * pad - k) / stride | 0) + 1;
    const OW = ((W_ + 2 * pad - k) / stride | 0) + 1;
    const out = new Float32Array(F * OH * OW);
    for (let f = 0; f < F; f++) {
      const bias = b[f];
      for (let oy = 0; oy < OH; oy++) {
        for (let ox = 0; ox < OW; ox++) {
          let acc = bias;
          for (let c = 0; c < C; c++) {
            const wBase = ((f * C + c) * k) * k;
            const xBase = c * H * W_;
            for (let u = 0; u < k; u++) {
              const iy = oy * stride + u - pad;
              if (iy < 0 || iy >= H) continue;
              const rowBase = xBase + iy * W_;
              const wRow = wBase + u * k;
              for (let v = 0; v < k; v++) {
                const ix = ox * stride + v - pad;
                if (ix < 0 || ix >= W_) continue;
                acc += x[rowBase + ix] * W[wRow + v];
              }
            }
          }
          out[(f * OH + oy) * OW + ox] = acc;
        }
      }
    }
    return { data: out, C: F, H: OH, W: OW };
  }

  function maxpool(x, C, H, W_, p) {
    const OH = (H / p) | 0, OW = (W_ / p) | 0;
    const out = new Float32Array(C * OH * OW);
    for (let c = 0; c < C; c++) {
      for (let oy = 0; oy < OH; oy++) {
        for (let ox = 0; ox < OW; ox++) {
          let best = -Infinity;
          for (let u = 0; u < p; u++) {
            const row = c * H * W_ + (oy * p + u) * W_;
            for (let v = 0; v < p; v++) {
              const val = x[row + ox * p + v];
              if (val > best) best = val;      // first argmax wins ties,
            }                                   // same as np.argmax
          }
          out[(c * OH + oy) * OW + ox] = best;
        }
      }
    }
    return { data: out, C, H: OH, W: OW };
  }

  /* Numerically stable softmax: subtract the max first, exactly as
     layers.py does. Without it exp() overflows to Infinity and the
     normalization returns NaN. */
  function softmax(z) {
    let m = -Infinity;
    for (let i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
    const out = new Float32Array(z.length);
    let s = 0;
    for (let i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] - m); s += out[i]; }
    for (let i = 0; i < z.length; i++) out[i] /= s;
    return out;
  }

  /* ---------------- model loading ---------------- */

  async function load(key) {
    const [manifest, buf] = await Promise.all([
      fetch(`models/${key}.json`, { cache: 'no-store' }).then(r => {
        if (!r.ok) throw new Error(`models/${key}.json: ${r.status}`);
        return r.json();
      }),
      fetch(`models/${key}.bin`, { cache: 'no-store' }).then(r => {
        if (!r.ok) throw new Error(`models/${key}.bin: ${r.status}`);
        return r.arrayBuffer();
      }),
    ]);
    const all = new Float32Array(buf);
    for (const layer of manifest.layers) {
      layer.w = {};
      for (const [name, t] of Object.entries(layer.tensors || {}))
        layer.w[name] = all.subarray(t.offset, t.offset + t.count);
    }
    return manifest;
  }

  /* ---------------- forward ---------------- */

  /* img: Float32Array(1024), ALREADY normalized (pixel/255 - pixel_mean).
     Returns {logits, probs, acts} where acts records every intermediate so
     the Test page can show them and "Trace this" can step through them. */
  function forward(model, img, recordActs = true) {
    const S = model.img_size;
    let data = img, C = 1, H = S, W_ = S;
    const acts = [];
    if (recordActs)
      acts.push({ name: 'input', type: 'input', C, H, W: W_,
                  data: Float32Array.from(data) });

    for (const L of model.layers) {
      switch (L.type) {
        case 'Conv2D': {
          const r = conv2d(data, C, H, W_, L.w.W, L.w.b, L.c_out, L.k, L.stride, L.pad);
          data = r.data; C = r.C; H = r.H; W_ = r.W;
          break;
        }
        case 'ReLU':
          data = relu(data);
          break;
        case 'MaxPool2D': {
          const r = maxpool(data, C, H, W_, L.pool);
          data = r.data; C = r.C; H = r.H; W_ = r.W;
          break;
        }
        case 'Flatten':
          C = data.length; H = 1; W_ = 1;
          break;
        case 'Linear':
          data = linear(data, L.w.W, L.w.b, L.d_in, L.d_out);
          C = data.length; H = 1; W_ = 1;
          break;
        default:
          throw new Error(`unknown layer type ${L.type}`);
      }
      if (recordActs)
        acts.push({ name: L.name, type: L.type, C, H, W: W_,
                    data: Float32Array.from(data) });
    }

    const probs = softmax(data);
    if (recordActs)
      acts.push({ name: 'SoftmaxCrossEntropy', type: 'Softmax',
                  C: probs.length, H: 1, W: 1, data: Float32Array.from(probs) });
    return { logits: data, probs, acts };
  }

  function topK(probs, k = 5) {
    return Array.from(probs, (p, i) => [p, i])
      .sort((a, b) => b[0] - a[0]).slice(0, k)
      .map(([p, i]) => ({ index: i, prob: p }));
  }

  return { load, forward, topK, softmax };
})();

if (typeof window !== 'undefined') window.Net = Net;

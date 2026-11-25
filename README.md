# Devanagari handwritten character recognition — from scratch in NumPy

Relearning ML by building every layer, gradient and optimizer by hand, and a
browser-based visualizer that steps through the forward and backward pass
line by line.

**No PyTorch / TensorFlow / scikit-learn models.** NumPy only for the ML;
PIL and matplotlib are used for loading images and drawing plots.

## Results by stage

| Stage | Model | Params | Test accuracy | Notes |
|-------|-------|--------|---------------|-------|
| 1 | data loading | — | — | 78,200 train / 13,800 test, 46 classes, exactly 1700/300 per class |
| 2 | softmax regression | 47,150 | **74.75%** | 20 epochs, SGD lr 0.15 (decay 0.95), batch 128, zero init. ~0.1 s/epoch |
| 3 | MLP 1024-256-46, ReLU, He init, SGD | 273,198 | **93.41%** | 25 epochs, lr 0.15 (decay 0.95) |
| 3b | same MLP + momentum (mu 0.9) | 273,198 | **94.36%** | lr 0.05 (decay 0.92). Best MLP, fastest to converge |
| 3b | same MLP + Adam | 273,198 | **94.02%** | lr 1e-3 (decay 0.92), the paper's untuned default |
| 4 | CNN 3×[conv-ReLU-pool] + FC, Adam | **70,446** | **98.33%** | 15 epochs, lr 1.5e-3 (decay 0.85). ~45 s/epoch |
| 5 | evaluation | — | — | hand-built confusion matrix, per-class recall/precision, most-confused pairs |
| 6 | browser letter tester | — | — | draw a character, forward pass re-written in JS, verified against NumPy |

Chance is 1/46 = **2.17%**.

### What each stage actually taught

- **Softmax underfits.** 77.4% train vs 74.75% test. A linear model scores a
  fixed per-pixel template, so a stroke shifted a few pixels lands on the wrong
  weights. Almost all of its learning happened in epoch 1 — the signature of a
  convex problem converging, not of a model still finding structure.
- **The MLP overfits.** 98.1% train vs 92.9% test by epoch 5, a gap that keeps
  widening. No regularization was added on purpose, so the divergence stays
  visible in the curves.
- **The optimizer bought speed, not a better optimum.** Momentum reached plain
  SGD's *final* accuracy around epoch 8, and all three optimizers converge to
  within one point of each other.
- **Weight sharing is the real win.** The CNN beats the best MLP by 4 points
  using **a quarter of the parameters**, and its train/test gap is 1.67 points
  against the MLP's ~5.6. Capacity was never the MLP's problem; position
  sensitivity was.

## Stage 5: what the models actually confuse

```bash
.venv/bin/python evaluate.py          # all models
.venv/bin/python evaluate.py cnn      # just one
```

The confusion matrix is built in one pass, no loop over classes: flatten the
pair `(true, pred)` into the single integer `K*i + j`, `bincount` it, reshape
to `K×K`. Three identities are asserted every run — the matrix sums to N, its
diagonal equals the number correct, and row *i* equals the number of true *i*'s.

The CNN's remaining errors are **linguistically real**, not noise. Its worst
pairs differ by a single stroke:

| pair | errors | what differs |
|------|--------|--------------|
| ढ ↔ द | 9 | ढ is द with an extra loop |
| थ ↔ ध | 8 | the inner stroke |
| ध ↔ घ | 7 | left-side curve |
| ब ↔ व | 7 | one inner stroke |
| ड ↔ ङ | 6 | the dot/tail |
| थ ↔ य | 5 | the inner stroke again |

Hardest class is **घ** at 95.3% recall; **०, ण, प** are at 100%. These are the
pairs the drawing tester will get wrong too, so they're worth knowing before
blaming the preprocessing.

Head-to-head on the same 13,800 test images, MLP (momentum) vs CNN:

```
CNN fixed      619  images the MLP got wrong
CNN broke       71  images the MLP got right
both wrong     159  (1.15% of the test set)
net gain       548  = 3.97 points
```

The CNN is not just "better on average" — it fixes nearly 9 images for every
one it breaks. The 159 both-wrong images are the genuinely ambiguous ones.

Per-class recall and precision are reported separately on purpose: recall
divides by a **row** ("of the true ढ's, how many did we find?"), precision by a
**column** ("of everything we called ढ, how much really was ढ?"). They answer
different questions. Because this test set is exactly balanced, overall
accuracy happens to equal mean recall — which is not true in general.

## Stage 6: draw a character in the browser

Open **http://localhost:8000/viz/test.html** (or the "draw a character" link in
the visualizer). Draw with the mouse or a finger, pick a model, get the top 5.

```bash
.venv/bin/python export_weights.py   # -> viz/models/*.json + *.bin
.venv/bin/python export_check.py     # -> viz/models/check.json
```

Weights are exported as a JSON manifest plus a little-endian **float32 binary**.
Numbers in JSON either lose precision when rounded or cost ~17 characters each
when not; a `Float32Array` view over an `ArrayBuffer` is exact and 4 bytes per
weight. The CNN is 275 KB.

`viz/predict.js` re-implements the forward pass in plain JavaScript. It uses
**direct convolution, not im2col** — im2col existed to hand one big matmul to
BLAS because a Python loop over positions would be unusable, and the browser
has no BLAS to reach and runs exactly one 32×32 image. Same arithmetic, same
result; im2col was always a performance device, never maths.

### Preprocessing: the part that silently decides everything

Measured over 4,000 training images (`ink = pixel > 40`):

```
bbox rows 2..29 (median)    bbox cols 2..29 (median)
glyph size 28 x 28 (median, 10th pct 26-28, 90th pct 28)
0.0% of images touch the outer 2px border
median ink coverage 27%
```

So every glyph is **stretched to fill the central 28×28** with a uniform 2 px
margin, and **aspect ratio is not preserved**. The canvas pipeline reproduces
that exactly — invert (canvas is black-on-white, the dataset is white-on-black),
crop to the ink bounding box, stretch to 28×28, pad 2 px, then `x/255 − 0.240005`.
The Test page shows all three stages, because this fails *silently*: a model
always returns some prediction.

### Does the JS agree with NumPy?

**http://localhost:8000/viz/check.html** re-runs `predict.js` on 24 real test
images and compares against the logits NumPy produced from the same weights:

| model | predicted class agrees | max \|p_js − p_numpy\| |
|-------|------------------------|-----------------------|
| softmax | 24/24 | 1.07e-6 |
| MLP (SGD) | 24/24 | 7.15e-7 |
| MLP (momentum) | 24/24 | 1.31e-6 |
| MLP (Adam) | 24/24 | 4.50e-7 |
| CNN | 24/24 | 1.26e-6 |

Not bit-identical, and it should not be: NumPy accumulates in float32 while JS
arithmetic is double internally. The bar is that every predicted class matches
and the drift is orders of magnitude below anything that could flip an argmax.

### Trace this

The **Trace this** button sends your drawing to the visualizer, which runs the
JS forward pass and splices the activations into the *recorded* trace for the
same model — keeping its source files, line ranges and executed-line sequences.
So you step through your own handwriting against the real `layers.py`.

Backward is deliberately omitted there: a drawing has no true label, so there
is no loss to differentiate.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install numpy pillow matplotlib
```

The dataset is the UCI Devanagari Handwritten Character Dataset. It is **not**
committed (527 MB). Download and extract it so the layout is:

```
data/raw/DevanagariHandwrittenCharacterDataset/{Train,Test}/<class>/*.png
```

```bash
curl -L -o data/dhcd.zip \
  "https://archive.ics.uci.edu/static/public/389/devanagari+handwritten+character+dataset.zip"
unzip -q data/dhcd.zip -d data/raw

.venv/bin/python data.py          # decode 92k PNGs once -> data/cache/*.npy
.venv/bin/python show_samples.py  # sanity plots -> figures/
```

## Running the models

```bash
.venv/bin/python train.py --model softmax      --epochs 20
.venv/bin/python train.py --model mlp          --epochs 25
.venv/bin/python train.py --model mlp_momentum --epochs 25
.venv/bin/python train.py --model mlp_adam     --epochs 25
.venv/bin/python train.py --model cnn          --epochs 15
.venv/bin/python gradcheck.py                  # the checks on their own
```

Flags: `--lr`, `--lr-decay`, `--optimizer {sgd,momentum,adam}`, `--hidden`,
`--batch-size`, `--limit N` (train on a subset), `--skip-gradcheck`, `--no-trace`.

## Visualizer

```bash
.venv/bin/python -m http.server 8000
```

Open **http://localhost:8000/viz/** — serve the *project root*, not `viz/`,
because the page reads `../traces/*.json`.

- **Forward / backward trace** — source on the left with the live line
  highlighted; network boxes on top, arrows reversing and turning red during
  backprop; every input, output, parameter and gradient as a heatmap. `←/→`
  steps between layer ops, `↑/↓` steps between *executed source lines* within
  one op, `play` auto-advances.
- **Weights & snapshots** — pick an epoch and a parameter. Softmax `W` columns
  are per-character templates; the MLP's first layer is 256 per-unit receptive
  fields; conv filter banks and feature maps are tiled into grid images.
- **Training curves** — loss and train/test accuracy per epoch.
- **Confusion matrix** — true × predicted, log / linear / row-normalized, with
  the diagonal hideable so colour shows error only. Hover any cell for the
  plain-English reading; click a pair to highlight both its cells.

The line highlighting is real: `tracer.py` installs `sys.settrace` during a
traced step and records the actual sequence of lines executed inside project
files, returning a line tracer only for frames belonging to this project so
numpy internals are skipped. It is slow, which is fine — exactly one sample is
traced, once.

## Gradient checking

Every gradient is verified against central finite differences **before**
training. `train.py` runs the check automatically; `--skip-gradcheck` opts out.

```
Conv(1->16).W   err=7.9e-10  PASS
Conv(16->32).W  err=5.1e-10  PASS
Conv(32->64).W  err=5.5e-10  PASS
Linear.W        err=3.4e-10  PASS
dL/dx           PASS* 3/150 kink outliers, rest agree to 1.3e-09
```

Four things that decide whether the check means anything, each learned the hard
way in this repo:

1. **float64.** In float32, `L(θ+ε) − L(θ−ε)` is catastrophic cancellation and
   correct code fails.
2. **The right error metric.** `max|analytic − numeric| / max|analytic|`, not
   per-entry relative error — per-entry ratios raise false alarms on gradients
   around 1e-12 (saturated softmax probabilities) that finite differences
   cannot resolve at all.
3. **Kinks.** ReLU and max-pool are only piecewise linear, so a nudge of ε that
   flips a unit, or changes which element wins a pooling window, makes the
   difference quotient measure a *jump* rather than a slope. Two things make
   this common here: ~65% of pixels sit at **exactly** the same background
   value, so pooling windows over background are exact ties; and some
   pre-activation is nearly always closer to zero than ε (measured
   min|z| = 8.5e-6 against ε = 1e-5). So a kinked model is judged by **outlier
   count**, not by the maximum, and the check batch is jittered by 1e-3 to
   break the exact ties. Training is untouched.
4. **Don't destroy the init you are checking.** Overwriting He-initialized
   weights with an arbitrary std wrecks the layer-to-layer variance the init
   exists to preserve, parks pre-activations near zero and manufactures kinks.
   Only parameters that are exactly zero get randomized.

To verify the smooth parts in isolation, check a model with the ReLU and
pooling layers removed — that one must pass on the maximum, and it does
(~1e-10, including `stride=2` where `col2im` accumulation overlaps).

## Dataset facts worth remembering

- 32×32 grayscale, **white ink on a black background** (background 0, stroke
  ~255). A mouse-drawn browser canvas is the opposite and must be inverted.
- Classes are `sorted()` folder names, so **class 0 is `character_10_yna` (ञ)**,
  not `character_1_ka` (which is class 10). Digits ०–९ are classes 36–45. This
  ordering is the label contract shared by training, evaluation and the JSON
  exported for the browser.
- Preprocessing contract (in `data/cache/meta.json`): `x = pixel/255 − 0.240005`,
  the mean being a single scalar fitted on **training** pixels only. A scalar
  rather than a per-pixel mean specifically so the browser can reproduce it
  exactly.

## Files

| File | What it is |
|------|------------|
| `data.py` | loading, normalization, one-hot, minibatch iterator |
| `show_samples.py` | sample-grid sanity plots into `figures/` |
| `layers.py` | `Linear`, `ReLU`, `Conv2D` (im2col), `MaxPool2D`, `Flatten`, `SoftmaxCrossEntropy`, model containers |
| `optim.py` | `SGD`, `Momentum`, `Adam`, all hand-written |
| `gradcheck.py` | central-difference gradient checking, kink-aware |
| `train.py` | training loop, evaluation, trace + weight export |
| `tracer.py` | records one sample's forward/backward pass to `traces/*.json` |
| `evaluate.py` | confusion matrix, per-class recall/precision, confused pairs |
| `retrace.py` | regenerate a trace from saved weights without retraining |
| `export_weights.py` | models → `viz/models/*.json` + float32 `.bin` |
| `export_check.py` | reference images + NumPy logits for the agreement check |
| `viz/` | the static site: visualizer, drawing tester, agreement check |
| `viz/predict.js` | the forward pass re-written in plain JavaScript |

Every layer obeys one contract — `forward(x)` caches what `backward(dout)`
needs, `backward` returns `dL/dx` and fills `grads[name]` — which is why
`train.py`, `gradcheck.py` and `tracer.py` all work on models that did not
exist when they were written.

## History

The repo is committed one stage at a time, so `git log` reads in the order the
project was actually built, with the derivations in the commit messages.

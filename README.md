# Devanagari handwritten character recognition — from scratch in NumPy

Relearning ML by building every layer, gradient and optimizer by hand.
**No PyTorch / TensorFlow / scikit-learn models.** NumPy only for the ML;
PIL and matplotlib are used for loading images and drawing plots.

## Setup

```bash
cd ~/devanagari-ml
.venv/bin/python data.py          # builds the .npy cache (once, ~1 min)
.venv/bin/python show_samples.py  # writes figures/
```

The dataset (UCI Devanagari Handwritten Character Dataset) lives in
`data/raw/DevanagariHandwrittenCharacterDataset/{Train,Test}/<class>/*.png`
and is cached as flat `.npy` arrays in `data/cache/`.

## Results by stage

| Stage | Model | Test accuracy | Notes |
|-------|-------|---------------|-------|
| 1 | data loading | — | 78,200 train / 13,800 test, 46 classes, perfectly balanced (1700 train / 300 test per class) |

## Dataset facts worth remembering

- Images are **32×32 grayscale, white ink on a black background** (background 0,
  stroke ~255). A mouse-drawn canvas in a browser is the opposite and must be
  inverted before it is fed to the model.
- Classes are `sorted()` folder names, so **class 0 is `character_10_yna` (ञ)**,
  not `character_1_ka` (which is class 10). Digits ०–९ are classes 36–45.
  This ordering is the label contract — training, evaluation and the JSON
  exported for the browser all depend on it being identical.
- Preprocessing contract (recorded in `data/cache/meta.json`, and the browser
  must reproduce it exactly): `x = pixel/255 − 0.240005`, where the mean is a
  single scalar computed over the **training** pixels only.

## Files

| File | What it is |
|------|------------|
| `data.py` | loading, normalization, one-hot, minibatch iterator |
| `show_samples.py` | sample-grid sanity plots into `figures/` |

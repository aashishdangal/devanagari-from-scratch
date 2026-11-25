"""
Step 1: load the Devanagari Handwritten Character Dataset into NumPy arrays.

Nothing is learned here. We only:
  - walk the Train/ and Test/ class folders and read PNGs into a uint8 array
  - normalize to roughly zero-centered floats
  - one-hot the integer labels
  - cache everything as .npy so we never pay the 92k-PNG decode cost twice

Shapes produced:
  X_train (78200, 1024) float32   flattened, for softmax / MLP
  X_train.reshape(-1,1,32,32)     same memory, for the CNN
  Y_train (78200, 46)    float32  one-hot
  y_train (78200,)       int64    integer labels
"""

import json
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw", "DevanagariHandwrittenCharacterDataset")
CACHE = os.path.join(HERE, "data", "cache")

IMG_SIZE = 32
N_PIXELS = IMG_SIZE * IMG_SIZE
N_CLASSES = 46

# Devanagari glyph for each class folder, so plots and the web UI can show the
# real letter instead of "character_12_thaa". Order here is irrelevant; the
# mapping is keyed by folder name and sorted into class ids in class_names().
GLYPHS = {
    "character_1_ka": "क", "character_2_kha": "ख", "character_3_ga": "ग",
    "character_4_gha": "घ", "character_5_kna": "ङ", "character_6_cha": "च",
    "character_7_chha": "छ", "character_8_ja": "ज", "character_9_jha": "झ",
    "character_10_yna": "ञ", "character_11_taamatar": "ट", "character_12_thaa": "ठ",
    "character_13_daa": "ड", "character_14_dhaa": "ढ", "character_15_adna": "ण",
    "character_16_tabala": "त", "character_17_tha": "थ", "character_18_da": "द",
    "character_19_dha": "ध", "character_20_na": "न", "character_21_pa": "प",
    "character_22_pha": "फ", "character_23_ba": "ब", "character_24_bha": "भ",
    "character_25_ma": "म", "character_26_yaw": "य", "character_27_ra": "र",
    "character_28_la": "ल", "character_29_waw": "व", "character_30_motosaw": "श",
    "character_31_petchiryakha": "ष", "character_32_patalosaw": "स",
    "character_33_ha": "ह", "character_34_chhya": "क्ष", "character_35_tra": "त्र",
    "character_36_gya": "ज्ञ",
    "digit_0": "०", "digit_1": "१", "digit_2": "२", "digit_3": "३", "digit_4": "४",
    "digit_5": "५", "digit_6": "६", "digit_7": "७", "digit_8": "८", "digit_9": "९",
}


def class_names(split="Train"):
    """Sorted class folder names. Index in this list == integer class id.

    sorted() is what fixes the label<->id contract, so it must be used
    identically everywhere (training, eval, the exported JSON for the browser).
    """
    d = os.path.join(RAW, split)
    return sorted(n for n in os.listdir(d) if not n.startswith("."))


def _load_split(split):
    """Read every PNG under RAW/<split>/<class>/ into (uint8 images, int labels)."""
    names = class_names(split)
    name_to_id = {n: i for i, n in enumerate(names)}

    imgs, labels = [], []
    for name in names:
        cdir = os.path.join(RAW, split, name)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(".png"))
        for f in files:
            with Image.open(os.path.join(cdir, f)) as im:
                a = np.asarray(im.convert("L"), dtype=np.uint8)
            if a.shape != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"unexpected size {a.shape} in {cdir}/{f}")
            imgs.append(a)
            labels.append(name_to_id[name])
        print(f"  {split}/{name:<28} {len(files):>5} images")

    X = np.stack(imgs).reshape(len(imgs), N_PIXELS)      # (N, 1024) uint8
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def one_hot(y, n_classes=N_CLASSES):
    """y (N,) int -> Y (N, n_classes) float32, Y[i, y[i]] = 1.

    This is the `y` in L = -sum_k y_k log p_k. Because it is one-hot the sum
    collapses to -log p_{y[i]}, and dL/dz comes out as simply (p - Y)/N.
    """
    Y = np.zeros((y.shape[0], n_classes), dtype=np.float32)
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


def build_cache(force=False):
    """Decode all PNGs once, compute train mean, save .npy + meta.json."""
    os.makedirs(CACHE, exist_ok=True)
    done = os.path.join(CACHE, "meta.json")
    if os.path.exists(done) and not force:
        print(f"cache already built at {CACHE} (pass force=True to rebuild)")
        return

    print("decoding train split...")
    Xtr_u8, ytr = _load_split("Train")
    print("decoding test split...")
    Xte_u8, yte = _load_split("Test")

    # The ONLY statistic we fit on data: a scalar mean over all train pixels,
    # measured after scaling to [0,1]. Fit on train only -- using test here
    # would leak test information into every model we train.
    pixel_mean = float((Xtr_u8.astype(np.float32) / 255.0).mean())

    np.save(os.path.join(CACHE, "X_train_u8.npy"), Xtr_u8)
    np.save(os.path.join(CACHE, "y_train.npy"), ytr)
    np.save(os.path.join(CACHE, "X_test_u8.npy"), Xte_u8)
    np.save(os.path.join(CACHE, "y_test.npy"), yte)

    meta = {
        "img_size": IMG_SIZE,
        "n_pixels": N_PIXELS,
        "n_classes": N_CLASSES,
        "n_train": int(Xtr_u8.shape[0]),
        "n_test": int(Xte_u8.shape[0]),
        # preprocessing contract -- the browser must reproduce this exactly
        "scale": 255.0,
        "pixel_mean": pixel_mean,
        "ink_is_white": True,
        "class_names": class_names("Train"),
        "glyphs": [GLYPHS.get(n, "?") for n in class_names("Train")],
    }
    with open(done, "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"\ncached to {CACHE}; train pixel mean = {pixel_mean:.6f}")


def load_meta():
    with open(os.path.join(CACHE, "meta.json")) as fh:
        return json.load(fh)


def normalize(X_u8, pixel_mean):
    """uint8 [0,255] -> float32 centered near 0.

    x = x_raw/255 - mean. Two reasons this matters:
      1. dL/dW = x.T @ delta scales linearly with x, so 0..255 inputs give a
         first step ~255x too big and softmax saturates on step one.
      2. Centering removes the large common bias direction from the inputs,
         which makes the loss surface better conditioned for plain SGD.
    """
    return (X_u8.astype(np.float32) / 255.0) - np.float32(pixel_mean)


def load(split="train", flat=True, limit=None, seed=0, shuffle=False):
    """Load a cached split, normalized, with one-hot labels.

    Returns X, Y (one-hot), y (ints), meta.
      flat=True  -> X is (N, 1024)          for softmax / MLP
      flat=False -> X is (N, 1, 32, 32)     for the CNN
      limit=k    -> a class-balanced-ish random subset of k samples
    """
    meta = load_meta()
    X_u8 = np.load(os.path.join(CACHE, f"X_{split}_u8.npy"))
    y = np.load(os.path.join(CACHE, f"y_{split}.npy"))

    if shuffle or limit is not None:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(X_u8.shape[0])
        if limit is not None:
            idx = idx[:limit]
        X_u8, y = X_u8[idx], y[idx]

    X = normalize(X_u8, meta["pixel_mean"])
    if not flat:
        X = X.reshape(-1, 1, IMG_SIZE, IMG_SIZE)
    return X, one_hot(y, meta["n_classes"]), y, meta


def iterate_minibatches(X, Y, batch_size, rng, shuffle=True):
    """Yield (xb, yb) slices. Used by every trainer from step 2 onward.

    The final partial batch is kept; our loss averages over the batch, so a
    short batch is handled correctly without a special case.
    """
    n = X.shape[0]
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        sel = order[start:start + batch_size]
        yield X[sel], Y[sel]


if __name__ == "__main__":
    build_cache()
    X, Y, y, meta = load("train")
    print(f"\nX_train {X.shape} {X.dtype}  range [{X.min():.3f}, {X.max():.3f}]  mean {X.mean():+.6f}")
    print(f"Y_train {Y.shape} {Y.dtype}  row sums all 1: {np.allclose(Y.sum(1), 1)}")
    print(f"y_train {y.shape} {y.dtype}  classes {y.min()}..{y.max()}")
    print(f"counts per class: min {np.bincount(y).min()}, max {np.bincount(y).max()}")

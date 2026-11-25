"""Step 1 sanity check: draw a grid of samples, one random image per class.

If the labels or the normalization were wrong, it shows up here instantly --
this plot is the cheapest bug detector in the whole project.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import data

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")


def devanagari_font():
    """Find a system font that can actually render Devanagari glyphs."""
    for cand in ("Kohinoor Devanagari", "Devanagari Sangam MN", "ITF Devanagari",
                 "Noto Sans Devanagari", "Arial Unicode MS"):
        try:
            path = font_manager.findfont(font_manager.FontProperties(family=cand),
                                         fallback_to_default=False)
            if path:
                return font_manager.FontProperties(fname=path, size=13)
        except Exception:
            continue
    return None


def main(split="train", seed=0):
    os.makedirs(OUT, exist_ok=True)
    X, Y, y, meta = data.load(split, flat=True)
    rng = np.random.default_rng(seed)
    font = devanagari_font()

    # Undo the normalization only for display, so we view true pixel values.
    def as_img(row):
        return (row + meta["pixel_mean"]).reshape(32, 32)

    n_classes = meta["n_classes"]
    cols, rows = 10, int(np.ceil(n_classes / 10))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.55))
    fig.patch.set_facecolor("white")

    for c in range(n_classes):
        ax = axes.flat[c]
        pick = rng.choice(np.flatnonzero(y == c))
        ax.imshow(as_img(X[pick]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        title = meta["glyphs"][c]
        if font is not None:
            ax.set_title(f"{title}\n{c}", fontproperties=font, pad=3)
        else:
            ax.set_title(f"{meta['class_names'][c].split('_')[-1]}\n{c}", fontsize=7, pad=3)
        ax.set_xticks([]); ax.set_yticks([])

    for k in range(n_classes, rows * cols):
        axes.flat[k].axis("off")

    fig.suptitle(f"Devanagari HCD -- one random {split} sample per class "
                 f"({meta['n_train']} train / {meta['n_test']} test)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(OUT, f"samples_{split}.png")
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")

    # Second figure: many samples of ONE class, to see the handwriting variance
    # that the model has to cope with.
    c = 0
    picks = rng.choice(np.flatnonzero(y == c), size=40, replace=False)
    fig2, ax2 = plt.subplots(4, 10, figsize=(10, 4.4))
    fig2.patch.set_facecolor("white")
    for ax, p in zip(ax2.flat, picks):
        ax.imshow(as_img(X[p]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
    ttl = f"40 writers, class {c} = {meta['class_names'][c]} ({meta['glyphs'][c]})"
    fig2.suptitle(ttl, fontproperties=font) if font else fig2.suptitle(ttl)
    fig2.tight_layout(rect=(0, 0, 1, 0.95))
    path2 = os.path.join(OUT, f"variance_class{c}_{split}.png")
    fig2.savefig(path2, dpi=130)
    print(f"wrote {path2}")


if __name__ == "__main__":
    main()

"""
Stage 5: evaluation. Confusion matrix, per-class recall/precision, and the
character pairs the models actually mix up.

Everything is built from the raw prediction arrays with NumPy -- no
scikit-learn. train.py already saved traces/<model>_preds.npy for each model,
so this never needs to re-run a model.

Run:
    .venv/bin/python evaluate.py              # every model that has predictions
    .venv/bin/python evaluate.py cnn          # just one
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data
from show_samples import devanagari_font

HERE = os.path.dirname(os.path.abspath(__file__))
TRACES = os.path.join(HERE, "traces")
FIGURES = os.path.join(HERE, "figures")

ORDER = ["softmax", "mlp", "mlp_momentum", "mlp_adam", "cnn"]


def confusion_matrix(y_true, y_pred, n_classes):
    """C[i, j] = how many samples of true class i were predicted as class j.

    One pass, no Python loop over classes: flatten the pair (i, j) into the
    single integer i*K + j, count those with bincount, and fold the result
    back into a K x K matrix. bincount is a counting sort, so this is O(N).

    Properties worth checking (asserted below): C sums to N, the diagonal
    sums to the number correct, and row i sums to the number of true i's.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    flat = y_true * n_classes + y_pred
    C = np.bincount(flat, minlength=n_classes * n_classes)
    return C.reshape(n_classes, n_classes)


def per_class_stats(C):
    """Recall and precision per class, straight from the matrix.

        recall_i    = C[i,i] / sum_j C[i,j]     <- divides by a ROW
        precision_i = C[i,i] / sum_n C[n,i]     <- divides by a COLUMN

    Recall asks "of the true i's, how many did we find?"; precision asks "of
    everything we called i, how much really was i?". They are different
    questions and a model can be excellent at one and poor at the other.

    Our test set is exactly balanced (300 per class), so overall accuracy
    equals mean recall here -- which is NOT true in general.
    """
    diag = np.diag(C).astype(np.float64)
    row = C.sum(axis=1).astype(np.float64)      # true count per class
    col = C.sum(axis=0).astype(np.float64)      # predicted count per class
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(row > 0, diag / row, np.nan)
        precision = np.where(col > 0, diag / col, np.nan)
    return recall, precision


def confused_pairs(C, names, glyphs, top=15):
    """The most-confused UNORDERED pairs.

    S[i,j] = C[i,j] + C[j,i] for i != j: a->b and b->a are the same visual
    ambiguity seen from either side, and summing them stops one pair from
    occupying two rows of the report.
    """
    K = C.shape[0]
    S = C + C.T
    np.fill_diagonal(S, 0)
    iu = np.triu_indices(K, k=1)                # each unordered pair once
    counts = S[iu]
    order = np.argsort(-counts)[:top]
    out = []
    for o in order:
        i, j = int(iu[0][o]), int(iu[1][o])
        if counts[o] == 0:
            break
        out.append({
            "a": i, "b": j,
            "a_name": names[i], "b_name": names[j],
            "a_glyph": glyphs[i], "b_glyph": glyphs[j],
            "total": int(counts[o]),
            "a_as_b": int(C[i, j]),             # true a, called b
            "b_as_a": int(C[j, i]),
        })
    return out


def plot_confusion(C, meta, key, acc):
    """Log-scaled confusion heatmap. Linear scaling would show the diagonal
    and nothing else, since correct counts are ~300 and errors are ~1-20."""
    font = devanagari_font()
    glyphs = meta["glyphs"]
    fig, ax = plt.subplots(figsize=(11.5, 10))
    fig.patch.set_facecolor("white")

    im = ax.imshow(np.log10(C + 1), cmap="magma", interpolation="nearest")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{key}: confusion matrix, test set "
                 f"(accuracy {acc*100:.2f}%)  —  log10(count + 1)")
    ax.set_xticks(range(len(glyphs))); ax.set_yticks(range(len(glyphs)))
    if font is not None:
        ax.set_xticklabels(glyphs, fontproperties=font, fontsize=8)
        ax.set_yticklabels(glyphs, fontproperties=font, fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.045)
    cb.set_label("log10(count + 1)")
    fig.tight_layout()
    path = os.path.join(FIGURES, f"confusion_{key}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def evaluate_model(key, y_true, meta, verbose=True):
    ppath = os.path.join(TRACES, f"{key}_preds.npy")
    if not os.path.exists(ppath):
        return None
    y_pred = np.load(ppath)
    K = meta["n_classes"]
    names, glyphs = meta["class_names"], meta["glyphs"]

    C = confusion_matrix(y_true, y_pred, K)

    # Identities that must hold if the matrix was built correctly.
    assert C.sum() == y_true.size, "confusion matrix lost samples"
    assert np.diag(C).sum() == int((y_pred == y_true).sum()), "diagonal != correct"
    assert np.array_equal(C.sum(axis=1), np.bincount(y_true, minlength=K)), \
        "row sums != true class counts"

    acc = float(np.diag(C).sum() / C.sum())
    recall, precision = per_class_stats(C)
    pairs = confused_pairs(C, names, glyphs, top=15)

    if verbose:
        print(f"\n{'='*74}\n{key}   test accuracy {acc*100:.2f}%   "
              f"({int(np.diag(C).sum())}/{C.sum()} correct)\n{'='*74}")

        worst = np.argsort(recall)[:8]
        print("\n  hardest classes (lowest recall)")
        print(f"    {'glyph':<6} {'class':<26} {'recall':>7} {'precision':>10} {'top confusion'}")
        for c in worst:
            row = C[c].copy(); row[c] = 0
            j = int(row.argmax())
            print(f"    {glyphs[c]:<6} {names[c]:<26} {recall[c]*100:>6.1f}% "
                  f"{precision[c]*100:>9.1f}%  -> {glyphs[j]} {names[j]} ({row[j]})")

        best = np.argsort(-recall)[:4]
        print("\n  easiest classes")
        for c in best:
            print(f"    {glyphs[c]:<6} {names[c]:<26} {recall[c]*100:>6.1f}%")

        print("\n  most-confused pairs (symmetric: a->b plus b->a)")
        for p in pairs[:10]:
            print(f"    {p['a_glyph']} <-> {p['b_glyph']}   {p['total']:>3} "
                  f"({p['a_glyph']}->{p['b_glyph']} {p['a_as_b']}, "
                  f"{p['b_glyph']}->{p['a_glyph']} {p['b_as_a']})   "
                  f"{p['a_name']} / {p['b_name']}")

    path = plot_confusion(C, meta, key, acc)
    if verbose:
        print(f"\n  figure -> {os.path.relpath(path, HERE)}")

    return {
        "key": key,
        "accuracy": round(acc, 6),
        "n_test": int(C.sum()),
        "confusion": C.astype(int).tolist(),
        "recall": [round(float(v), 6) for v in recall],
        "precision": [round(float(v), 6) for v in precision],
        "pairs": pairs,
    }


def discover_keys():
    """Baselines in ORDER, each tagged variant (cnn_aug) right after its base."""
    saved = {f[:-len("_preds.npy")] for f in os.listdir(TRACES)
             if f.endswith("_preds.npy")}
    keys = []
    for base in ORDER:
        if base in saved:
            keys.append(base)
        keys += sorted(k for k in saved if k.startswith(base + "_")
                       and k not in ORDER
                       and not any(k.startswith(o + "_") for o in ORDER
                                   if len(o) > len(base)))
    return keys


def head_to_head(a_key, b_key, y_true, results):
    """Image-level diff between two models' predictions.

    Accuracy alone cannot tell "fixed 600, broke 50" from "fixed 60, broke a
    net 0" -- the same delta can hide very different behaviour, so count the
    four cells directly.
    """
    if a_key not in results or b_key not in results:
        return None
    a = np.load(os.path.join(TRACES, f"{a_key}_preds.npy"))
    b = np.load(os.path.join(TRACES, f"{b_key}_preds.npy"))
    both_wrong = int(((a != y_true) & (b != y_true)).sum())
    fixed = int(((a != y_true) & (b == y_true)).sum())
    broken = int(((a == y_true) & (b != y_true)).sum())
    print(f"\n{'='*74}\n{a_key} vs {b_key}, same {len(y_true):,} test images\n{'='*74}")
    print(f"  {b_key} fixed   {fixed:>5}  images {a_key} got wrong")
    print(f"  {b_key} broke   {broken:>5}  images {a_key} got right")
    print(f"  both wrong     {both_wrong:>5}  ({both_wrong/len(y_true)*100:.2f}% of the test set)")
    print(f"  net gain       {fixed-broken:>5}  = {(fixed-broken)/len(y_true)*100:.2f} points")
    return {"a": a_key, "b": b_key, "fixed": fixed, "broken": broken,
            "both_wrong": both_wrong}


def main():
    meta = data.load_meta()
    y_true = np.load(os.path.join(HERE, "data", "cache", "y_test.npy"))
    os.makedirs(FIGURES, exist_ok=True)

    keys = sys.argv[1:] or discover_keys()
    results = {}
    for k in keys:
        r = evaluate_model(k, y_true, meta)
        if r:
            results[k] = r

    # Cross-model summaries: architecture (MLP -> CNN), then augmentation
    # (CNN -> CNN+aug). Both answer "what changed, image by image".
    cmp_mlp = head_to_head("mlp_momentum", "cnn", y_true, results)
    if cmp_mlp:
        results["_comparison"] = {"fixed": cmp_mlp["fixed"],
                                  "broken": cmp_mlp["broken"],
                                  "both_wrong": cmp_mlp["both_wrong"]}
    cmp_aug = head_to_head("cnn", "cnn_aug", y_true, results)
    if cmp_aug:
        results["_comparison_aug"] = {"fixed": cmp_aug["fixed"],
                                      "broken": cmp_aug["broken"],
                                      "both_wrong": cmp_aug["both_wrong"]}

    out = os.path.join(TRACES, "eval.json")
    with open(out, "w") as fh:
        json.dump({"meta": {"class_names": meta["class_names"],
                            "glyphs": meta["glyphs"],
                            "n_classes": meta["n_classes"]},
                   "models": results}, fh, ensure_ascii=False)
    print(f"\neval data -> {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()

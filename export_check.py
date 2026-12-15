"""
Export a handful of real test images, together with NumPy's logits and
probabilities, so the browser can prove its forward pass agrees.

Two implementations of the same maths will always drift a little -- NumPy
accumulates in float32 while JS arithmetic is double internally -- so the
check is not "identical bits". It is:

  * every predicted class matches, on every image, for every model
  * max |p_js - p_numpy| is far below anything that could flip an argmax

Writes viz/models/check.json, read by viz/check.html.
"""
import json, os, numpy as np
import data, train as train_module
from export_weights import discover, resolve
from train import set_dtype

HERE = os.path.dirname(os.path.abspath(__file__))
N_IMAGES = 24

def main():
    meta = data.load_meta()
    X_u8 = np.load(os.path.join(HERE, "data", "cache", "X_test_u8.npy"))
    y = np.load(os.path.join(HERE, "data", "cache", "y_test.npy"))
    rng = np.random.default_rng(0)
    idx = rng.choice(X_u8.shape[0], size=N_IMAGES, replace=False)

    out = {"pixel_mean": meta["pixel_mean"], "img_size": meta["img_size"],
           "images": [], "models": {}}
    for i in idx:
        out["images"].append({"pixels_u8": X_u8[i].astype(int).tolist(),
                              "label": int(y[i]),
                              "glyph": meta["glyphs"][int(y[i])]})

    Xn = data.normalize(X_u8[idx], meta["pixel_mean"])

    # discover() also finds tagged runs (cnn_aug), which share a base
    # architecture but need checking in their own right -- they are different
    # weights, so a browser/NumPy disagreement could hide in any one of them.
    for key in discover():
        wpath = os.path.join(HERE, "weights", f"{key}.npz")
        base, title = resolve(key)
        _, builder, _, flat = train_module.MODELS[base]
        model = (builder(meta, seed=0, hidden=256)
                 if builder is train_module.build_mlp else builder(meta, seed=0))
        saved = np.load(wpath)
        for layer, pname, _ in model.param_items():
            layer.params[pname] = saved[f"{layer.name}.{pname}"]
        # float32 everywhere: the same precision the browser gets.
        set_dtype(model, np.float32)

        xb = Xn if flat else Xn.reshape(-1, 1, meta["img_size"], meta["img_size"])
        logits = model.forward(xb)
        probs = model.criterion.softmax(logits)
        out["models"][key] = {
            "title": title,
            "logits": np.asarray(logits, dtype=np.float64).round(6).tolist(),
            "probs": np.asarray(probs, dtype=np.float64).round(8).tolist(),
            "pred": probs.argmax(axis=1).astype(int).tolist(),
        }
        print(f"  {key}: {int((probs.argmax(1) == y[idx]).sum())}/{N_IMAGES} correct on this sample")

    p = os.path.join(HERE, "viz", "models", "check.json")
    with open(p, "w") as fh:
        json.dump(out, fh)
    print(f"\n-> viz/models/check.json  ({N_IMAGES} images, {len(out['models'])} models)")

if __name__ == "__main__":
    main()

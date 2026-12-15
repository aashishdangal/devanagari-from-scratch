"""
Export trained models for the browser.

Format: one .json manifest describing the architecture, plus one .bin holding
every parameter concatenated as little-endian float32.

Why binary rather than numbers in JSON: float32 written as JSON text either
loses precision (if rounded) or costs ~17 characters per value (if not), and
we want the browser's forward pass to be comparable against NumPy's to the
last bit the format allows. A Float32Array view over an ArrayBuffer is exact
and about 4 bytes per weight.

    .venv/bin/python export_weights.py
    .venv/bin/python export_weights.py cnn
"""

import json
import os
import sys
import numpy as np

import data
import train as train_module
from layers import Conv2D, Flatten, Linear, MaxPool2D, ReLU

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "viz", "models")


def describe_layer(layer):
    """Architecture-only description; parameters are appended separately."""
    t = type(layer).__name__
    if isinstance(layer, Linear):
        return {"type": "Linear", "name": layer.name,
                "d_in": layer.d_in, "d_out": layer.d_out,
                "params": ["W", "b"]}
    if isinstance(layer, Conv2D):
        return {"type": "Conv2D", "name": layer.name,
                "c_in": layer.c_in, "c_out": layer.c_out,
                "k": layer.k, "stride": layer.stride, "pad": layer.pad,
                "params": ["W", "b"]}
    if isinstance(layer, MaxPool2D):
        return {"type": "MaxPool2D", "name": layer.name, "pool": layer.pool,
                "params": []}
    if isinstance(layer, (ReLU, Flatten)):
        return {"type": t, "name": layer.name, "params": []}
    raise TypeError(f"no browser export defined for layer type {t}")


def resolve(key):
    """Map a weights key to (builder key, display title).

    A tagged run -- `train.py --model cnn --augment --tag aug` -> cnn_aug --
    has exactly the architecture of its base model; only the learned values
    differ. So resolve the LONGEST registry key that prefixes it, which keeps
    mlp_momentum_aug pointing at mlp_momentum rather than at mlp. The title
    comes from the run's own trace when there is one, because train.py already
    recorded the variant there ("... + augment").
    """
    if key in train_module.MODELS:
        return key, train_module.MODELS[key][0]
    bases = [k for k in train_module.MODELS if key.startswith(k + "_")]
    if not bases:
        raise KeyError(f"{key}: no model in train.MODELS matches it")
    base = max(bases, key=len)
    title = f"{train_module.MODELS[base][0]} + {key[len(base) + 1:]}"
    tpath = os.path.join(HERE, "traces", f"{key}.json")
    if os.path.exists(tpath):
        with open(tpath) as fh:
            title = json.load(fh).get("title", title)
    return base, title


def export(key, meta):
    wpath = os.path.join(HERE, "weights", f"{key}.npz")
    if not os.path.exists(wpath):
        print(f"  {key}: no weights/{key}.npz, skipping")
        return False

    base, title = resolve(key)
    _, builder, _, flat = train_module.MODELS[base]
    model = (builder(meta, seed=0, hidden=256)
             if builder is train_module.build_mlp else builder(meta, seed=0))
    saved = np.load(wpath)
    for layer, pname, _ in model.param_items():
        layer.params[pname] = saved[f"{layer.name}.{pname}"]

    blobs, specs, offset = [], [], 0
    for layer in model.layers:
        spec = describe_layer(layer)
        spec["tensors"] = {}
        for pname in spec["params"]:
            a = np.ascontiguousarray(layer.params[pname], dtype=np.float32)
            spec["tensors"][pname] = {"offset": offset, "shape": list(a.shape),
                                      "count": int(a.size)}
            blobs.append(a.ravel())
            offset += a.size
        specs.append(spec)

    os.makedirs(OUT, exist_ok=True)
    buf = np.concatenate(blobs).astype("<f4") if blobs else np.zeros(0, "<f4")
    buf.tofile(os.path.join(OUT, f"{key}.bin"))

    manifest = {
        "key": key,
        "title": title,
        # "flat" models take (1, 1024); "image" models take (1, 1, 32, 32).
        "input": "flat" if flat else "image",
        "img_size": meta["img_size"],
        "n_classes": meta["n_classes"],
        # The preprocessing contract the browser must reproduce exactly.
        "pixel_mean": meta["pixel_mean"],
        "scale": 255.0,
        "class_names": meta["class_names"],
        "glyphs": meta["glyphs"],
        "n_params": int(offset),
        "layers": specs,
    }
    with open(os.path.join(OUT, f"{key}.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False)

    kb = (offset * 4) / 1024
    print(f"  {key}: {offset:,} params, {kb:,.0f} KB -> viz/models/{key}.bin")
    return True


def discover():
    """Every checkpoint in weights/, baselines in registry order, each tagged
    variant right after the model it came from."""
    saved = {f[:-4] for f in os.listdir(os.path.join(HERE, "weights"))
             if f.endswith(".npz")}
    keys = []
    for base in train_module.MODELS:
        if base in saved:
            keys.append(base)
        keys += sorted(k for k in saved
                       if k != base and k.startswith(base + "_")
                       and resolve(k)[0] == base)
    return keys


def main():
    meta = data.load_meta()
    keys = sys.argv[1:] or discover()
    print("exporting:", ", ".join(keys))
    exported = [k for k in keys if export(k, meta)]

    # An index so the Test page can populate its model picker with no backend.
    with open(os.path.join(OUT, "index.json"), "w") as fh:
        json.dump({"models": [
            {"key": k, "title": resolve(k)[1]} for k in exported
        ]}, fh, ensure_ascii=False, indent=1)
    print(f"\nindex -> viz/models/index.json ({len(exported)} models)")


if __name__ == "__main__":
    main()

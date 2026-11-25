"""Regenerate a model's forward/backward trace from saved weights.

Training a CNN takes ~12 minutes; changing how the tracer previews values
should not. This rebuilds the architecture, loads weights/<key>.npz, retraces
the same sample, and splices the new steps into the existing trace JSON,
keeping the training history and weight snapshots that only a real run can
produce.

    .venv/bin/python retrace.py cnn
    .venv/bin/python retrace.py            # all traces that have weights
"""

import json
import os
import sys
import numpy as np

import data
import layers as layers_module
import tracer as tracer_module
import train as train_module

HERE = os.path.dirname(os.path.abspath(__file__))


def retrace(key):
    tpath = os.path.join(HERE, "traces", f"{key}.json")
    wpath = os.path.join(HERE, "weights", f"{key}.npz")
    if not (os.path.exists(tpath) and os.path.exists(wpath)):
        print(f"  {key}: missing trace or weights, skipping")
        return False

    with open(tpath) as fh:
        blob = json.load(fh)
    title, builder, _, flat = train_module.MODELS[key]
    meta = data.load_meta()

    class Args:                      # build() only reads these two
        model, hidden = key, 256
    model = builder(meta, seed=0) if builder is not train_module.build_mlp \
        else builder(meta, seed=0, hidden=256)

    # Load the trained parameters back in, matched by "<layer>.<param>".
    saved = np.load(wpath)
    for layer, pname, _ in model.param_items():
        layer.params[pname] = saved[f"{layer.name}.{pname}"].astype(np.float64)

    # Same sample the original trace used, so the two are comparable.
    x = np.asarray(blob["sample"]["normalized"], dtype=np.float64)
    x = x.reshape(1, -1) if flat else x.reshape(1, 1, meta["img_size"], meta["img_size"])
    label = int(blob["sample"]["label"])
    Y = np.eye(meta["n_classes"])[[label]]

    tr = tracer_module.Tracer(key, title)
    tr.set_sample(x.reshape(-1), label, meta)
    loss, probs = tracer_module.trace_one_sample(model, x, Y, tr, layers_module)

    # Keep everything only a real training run can produce.
    blob["steps"] = tr.steps
    blob["network"] = tr.network
    blob["source_files"] = {}
    wanted = set(tr._watched) | {os.path.abspath(os.path.join(HERE, st["file"]))
                                 for st in tr.steps if st.get("file")}
    for f in sorted(wanted):
        try:
            blob["source_files"][os.path.relpath(f, HERE)] = open(f).read()
        except OSError:
            pass

    with open(tpath, "w") as fh:
        json.dump(blob, fh, ensure_ascii=False, separators=(",", ":"))
    mb = os.path.getsize(tpath) / 1e6
    print(f"  {key}: {len(tr.steps)} steps, loss {loss:.4f}, "
          f"pred {int(probs.argmax())} (true {label}), {mb:.1f} MB")
    return True


if __name__ == "__main__":
    keys = sys.argv[1:] or [k for k in train_module.MODELS
                            if os.path.exists(os.path.join(HERE, "weights", f"{k}.npz"))]
    print("retracing:", ", ".join(keys))
    for k in keys:
        retrace(k)

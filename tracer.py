"""
Execution tracer: records one sample's full journey through a model so the
web visualizer can replay it step by step.

What makes this more than a print statement: while a traced step runs we
install `sys.settrace` and record the ACTUAL sequence of source lines
executed inside our own files. So the visualizer can highlight the real
current line as you step, rather than vaguely pointing at a function.

sys.settrace fires a 'call' event for every new frame; we return a local
line-tracer only for frames belonging to this project, so numpy internals
(thousands of lines, irrelevant) are skipped. It is very slow -- which is
fine, because we trace exactly one sample, once.

Recorded per step:
    phase        forward | backward
    layer/op     which layer, which method
    file + lines source location AND the executed line sequence
    inputs/outputs/params/grads, each with shape, stats and a value preview

Also recorded, outside the step list:
    network      box diagram: layer names and shapes
    history      loss/accuracy per epoch
    snapshots    weight snapshots every few epochs

Everything lands in traces/<model>.json for the static site in viz/.
"""

import inspect
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRACES = os.path.join(HERE, "traces")

# How many raw values to embed per array preview. Sized to hold a full conv
# feature map (16 channels x 32 x 32 = 16,384) so every channel can be drawn,
# not just the first few. Only ONE sample is ever traced, so this costs a few
# MB of JSON once rather than scaling with the dataset.
MAX_PREVIEW = 16_384
ROUND = 5


def _rel(path):
    try:
        return os.path.relpath(path, HERE)
    except ValueError:
        return path


def describe(arr, name, full=False):
    """Summarize an ndarray for the browser: shape, stats, and some values.

    We always send stats (cheap, exact) and either the full array (small) or
    a head slice plus a downsampled 2D view (large). The visualizer draws
    heatmaps from whatever it gets and labels anything truncated.
    """
    a = np.asarray(arr)
    out = {
        "name": name,
        "shape": list(a.shape),
        "size": int(a.size),
        "dtype": str(a.dtype),
    }
    if a.size == 0:
        out["stats"] = None
        out["values"] = []
        return out

    af = a.astype(np.float64)
    out["stats"] = {
        "min": round(float(af.min()), ROUND),
        "max": round(float(af.max()), ROUND),
        "mean": round(float(af.mean()), ROUND),
        "std": round(float(af.std()), ROUND),
        "absmax": round(float(np.abs(af).max()), ROUND),
    }

    if full or a.size <= MAX_PREVIEW:
        out["values"] = np.round(af, ROUND).ravel().tolist()
        out["truncated"] = False
    else:
        out["values"] = np.round(af.ravel()[:MAX_PREVIEW], ROUND).tolist()
        out["truncated"] = True
        # A 2D array that is too big to send whole still deserves a picture,
        # so send a block-mean downsample that keeps its spatial structure.
        if a.ndim == 2:
            r, c = a.shape
            tr, tc = min(r, 64), min(c, 64)
            rs, cs = r // tr, c // tc
            if rs >= 1 and cs >= 1:
                small = af[:tr * rs, :tc * cs].reshape(tr, rs, tc, cs).mean(axis=(1, 3))
                out["downsample"] = {
                    "shape": [tr, tc],
                    "values": np.round(small, ROUND).ravel().tolist(),
                }
    return out


class Tracer:
    """Collects a trace. Off by default; models never pay for it when idle."""

    def __init__(self, model_key, title, enabled=True):
        self.model_key = model_key
        self.title = title
        self.enabled = enabled
        self.steps = []
        self.network = []
        self.history = {"epoch": [], "train_loss": [], "train_acc": [],
                        "test_acc": [], "lr": [], "seconds": []}
        self.snapshots = []
        self.sample = None
        self.meta = {}
        self.notes = []
        self._lines = []
        self._watched = set()
        self._depth = 0

    # ---- source capture ------------------------------------------------
    def watch(self, *modules):
        """Record executed lines only for these modules' files."""
        for m in modules:
            f = inspect.getsourcefile(m)
            if f:
                self._watched.add(os.path.abspath(f))

    def _global_trace(self, frame, event, arg):
        if event == "call" and os.path.abspath(frame.f_code.co_filename) in self._watched:
            return self._line_trace
        return None

    def _line_trace(self, frame, event, arg):
        if event == "line":
            self._lines.append([_rel(frame.f_code.co_filename), frame.f_lineno])
        return self._line_trace

    class _Capture:
        def __init__(self, tracer):
            self.t = tracer

        def __enter__(self):
            self.t._lines = []
            sys.settrace(self.t._global_trace)
            return self

        def __exit__(self, *exc):
            sys.settrace(None)
            return False

    def capture(self):
        return Tracer._Capture(self)

    @staticmethod
    def source_span(fn):
        """File and line range of a bound method, for the code pane."""
        try:
            src_file = inspect.getsourcefile(fn)
            _, start = inspect.getsourcelines(fn)
            nlines = len(inspect.getsourcelines(fn)[0])
            return {"file": _rel(src_file), "line_start": start,
                    "line_end": start + nlines - 1}
        except (OSError, TypeError):
            return {"file": None, "line_start": None, "line_end": None}

    # ---- recording -----------------------------------------------------
    def step(self, phase, layer_name, op, fn, inputs=None, outputs=None,
             params=None, grads=None, note=None):
        if not self.enabled:
            return
        rec = {
            "i": len(self.steps),
            "phase": phase,
            "layer": layer_name,
            "op": op,
            "note": note,
            "lines": self._lines,
            "inputs": inputs or [],
            "outputs": outputs or [],
            "params": params or [],
            "grads": grads or [],
        }
        rec.update(self.source_span(fn))
        self.steps.append(rec)

    def log_epoch(self, epoch, train_loss, train_acc, test_acc, lr, seconds):
        self.history["epoch"].append(int(epoch))
        self.history["train_loss"].append(round(float(train_loss), 6))
        self.history["train_acc"].append(round(float(train_acc), 6))
        self.history["test_acc"].append(round(float(test_acc), 6))
        self.history["lr"].append(float(lr))
        self.history["seconds"].append(round(float(seconds), 2))

    def snapshot(self, epoch, model, max_entries=120_000, full=False):
        """Store the parameters at this epoch so the UI can scrub weights.

        full=True keeps every value regardless of size. We pass it for the
        FINAL epoch only: that is the snapshot worth inspecting in detail
        (the MLP's 1024x256 first layer becomes 256 per-hidden-unit receptive
        fields), while storing all 6 snapshots in full would add ~12 MB of
        JSON for pictures nobody looks at.
        """
        entry = {"epoch": int(epoch), "params": []}
        for layer, pname, arr in model.param_items():
            a = np.asarray(arr)
            entry["params"].append(
                describe(a, f"{layer.name}.{pname}",
                         full=(full or a.size <= max_entries)))
        self.snapshots.append(entry)

    def set_sample(self, x_img, label, meta):
        """The one image whose forward/backward pass we are tracing."""
        img = np.asarray(x_img).reshape(-1)
        self.sample = {
            "pixels": np.round(img + meta["pixel_mean"], ROUND).tolist(),  # displayable 0..1
            "normalized": np.round(img, ROUND).tolist(),
            "label": int(label),
            "class_name": meta["class_names"][int(label)],
            "glyph": meta["glyphs"][int(label)],
        }

    # ---- output --------------------------------------------------------
    def save(self, extra=None):
        os.makedirs(TRACES, exist_ok=True)
        # Collect the watched modules PLUS any file a step points at (the
        # tracer's own file shows up as the source of the synthetic "input"
        # step), so the code pane never comes up empty.
        wanted = set(self._watched)
        for st in self.steps:
            if st.get("file"):
                wanted.add(os.path.abspath(os.path.join(HERE, st["file"])))
        files = {}
        for f in sorted(wanted):
            try:
                with open(f) as fh:
                    files[_rel(f)] = fh.read()
            except OSError:
                pass

        blob = {
            "model_key": self.model_key,
            "title": self.title,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "meta": self.meta,
            "sample": self.sample,
            "network": self.network,
            "steps": self.steps,
            "history": self.history,
            "snapshots": self.snapshots,
            "notes": self.notes,
            "source_files": files,
        }
        if extra:
            blob.update(extra)

        path = os.path.join(TRACES, f"{self.model_key}.json")
        with open(path, "w") as fh:
            json.dump(blob, fh, ensure_ascii=False, separators=(",", ":"))
        size = os.path.getsize(path) / 1e6
        print(f"  trace -> {_rel(path)}  ({size:.1f} MB, {len(self.steps)} steps)")

        # Keep an index of available traces so the site can populate its
        # model switcher without a backend.
        self._update_index()
        return path

    def _update_index(self):
        idx_path = os.path.join(TRACES, "index.json")
        idx = {}
        if os.path.exists(idx_path):
            try:
                with open(idx_path) as fh:
                    idx = {e["key"]: e for e in json.load(fh).get("traces", [])}
            except (OSError, ValueError, KeyError):
                idx = {}
        final_acc = self.history["test_acc"][-1] if self.history["test_acc"] else None
        idx[self.model_key] = {
            "key": self.model_key,
            "title": self.title,
            "file": f"{self.model_key}.json",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_acc": final_acc,
            "n_steps": len(self.steps),
        }
        order = ["softmax", "mlp", "mlp_momentum", "mlp_adam", "cnn"]
        items = sorted(idx.values(),
                       key=lambda e: (order.index(e["key"]) if e["key"] in order else 99,
                                      e["key"]))
        with open(idx_path, "w") as fh:
            json.dump({"traces": items}, fh, ensure_ascii=False, indent=1)


def trace_one_sample(model, x1, Y1, tracer, layers_module):
    """Run ONE sample forward and backward, recording every step.

    Deliberately re-implements the forward/backward loop instead of calling
    model.loss(): we need to stop between layers to record intermediates.
    Because every layer obeys the same forward/backward contract, this works
    unchanged for the MLP and the CNN later.
    """
    tracer.watch(layers_module)
    x = np.asarray(x1, dtype=np.float64)
    Y = np.asarray(Y1, dtype=np.float64)

    tracer.network = []
    shape = list(x.shape)

    # ---------- forward ----------
    a = x
    tracer.step("forward", "input", "input", trace_one_sample,
                outputs=[describe(a, "x", full=True)],
                note="the normalized 32x32 image, flattened")
    for layer in model.layers:
        with tracer.capture():
            out = layer.forward(a)
        tracer.network.append({
            "name": layer.name,
            "type": type(layer).__name__,
            "in_shape": list(np.shape(a)),
            "out_shape": list(np.shape(out)),
            "params": [{"name": k, "shape": list(np.shape(v))}
                       for k, v in layer.params.items()],
        })
        tracer.step("forward", layer.name, f"{type(layer).__name__}.forward",
                    layer.forward,
                    inputs=[describe(a, "x")],
                    outputs=[describe(out, "out", full=True)],
                    params=[describe(v, k) for k, v in layer.params.items()])
        a = out

    with tracer.capture():
        loss, probs = model.criterion.forward(a, Y)
    tracer.network.append({
        "name": "SoftmaxCrossEntropy", "type": "SoftmaxCrossEntropy",
        "in_shape": list(np.shape(a)), "out_shape": [1], "params": [],
    })
    tracer.step("forward", "SoftmaxCrossEntropy", "SoftmaxCrossEntropy.forward",
                model.criterion.forward,
                inputs=[describe(a, "z", full=True), describe(Y, "Y", full=True)],
                outputs=[describe(np.array([loss]), "loss", full=True),
                         describe(probs, "probs", full=True)],
                note=f"loss = {loss:.4f}; predicted class "
                     f"{int(probs.argmax())}, true {int(Y.argmax())}")

    # ---------- backward ----------
    with tracer.capture():
        dout = model.criterion.backward()
    tracer.step("backward", "SoftmaxCrossEntropy", "SoftmaxCrossEntropy.backward",
                model.criterion.backward,
                outputs=[describe(dout, "dL/dz", full=True)],
                note="(P - Y)/N -- the softmax Jacobian collapses to one subtraction")

    for layer in reversed(model.layers):
        with tracer.capture():
            din = layer.backward(dout)
        tracer.step("backward", layer.name, f"{type(layer).__name__}.backward",
                    layer.backward,
                    inputs=[describe(dout, "dL/dout", full=True)],
                    outputs=[describe(din, "dL/dx")],
                    grads=[describe(v, f"dL/d{k}") for k, v in layer.grads.items()])
        dout = din

    tracer.notes.append(
        f"traced one sample: loss={loss:.4f}, "
        f"pred={int(probs.argmax())}, true={int(Y.argmax())}")
    return loss, probs

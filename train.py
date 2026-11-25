"""
Training loop. Model-agnostic: anything with .loss/.backward/.param_items
can be trained here, so stages 3 and 4 reuse it unchanged.

Run:
    .venv/bin/python train.py --model softmax --epochs 20 --lr 0.15
"""

import argparse
import os
import time
import numpy as np

import augment as augment_module
import data
import layers as layers_module
import gradcheck
import tracer as tracer_module
from layers import SoftmaxRegression, MLP, CNN
from optim import SGD, Momentum, Adam

HERE = os.path.dirname(os.path.abspath(__file__))


def set_dtype(model, dtype):
    """Cast all parameters. We train in float32 (2x the throughput and half
    the memory) but gradient-check in float64, where finite differences have
    enough significant digits to be meaningful."""
    for layer, pname, p in model.param_items():
        layer.params[pname] = p.astype(dtype)
    return model


def evaluate(model, X, Y, y, batch_size=500):
    """Mean loss and accuracy over a whole split, in batches.

    Batched because a single 13800x1024 @ 1024x46 matmul is fine but the CNN's
    im2col version in stage 4 would allocate gigabytes. Same code path for all
    models keeps the numbers comparable.
    """
    if hasattr(model, "set_mode"):
        model.set_mode(False)      # dropout is a TRAIN-time device only
    n = X.shape[0]
    total_loss, correct = 0.0, 0
    preds = np.empty(n, dtype=np.int64)
    for s in range(0, n, batch_size):
        xb, yb_oh, yb = X[s:s + batch_size], Y[s:s + batch_size], y[s:s + batch_size]
        loss, probs = model.loss(xb, yb_oh)
        p = probs.argmax(axis=1)
        preds[s:s + batch_size] = p
        correct += int((p == yb).sum())
        total_loss += float(loss) * xb.shape[0]   # un-average, then re-average
    if hasattr(model, "set_mode"):
        model.set_mode(True)
    return total_loss / n, correct / n, preds


def train(model, opt, Xtr, Ytr, ytr, Xte, Yte, yte, *, epochs, batch_size,
          seed=0, tracer=None, snapshot_every=5, eval_train_subset=10000,
          label="model", augmenter=None):
    rng = np.random.default_rng(seed)
    n = Xtr.shape[0]
    steps_per_epoch = int(np.ceil(n / batch_size))
    print(f"\ntraining {label}: {n} samples, batch {batch_size}, "
          f"{steps_per_epoch} steps/epoch, {epochs} epochs")
    print(f"  {'epoch':>5}  {'train loss':>10}  {'train acc':>9}  "
          f"{'test acc':>8}  {'lr':>7}  {'sec':>6}")

    # Epoch 0: the model before any update. Useful as a sanity line --
    # accuracy should be ~1/46 = 2.17% and loss ~ln(46) = 3.829.
    t0 = time.time()
    _, tr_acc0, _ = evaluate(model, Xtr[:eval_train_subset], Ytr[:eval_train_subset],
                             ytr[:eval_train_subset])
    te_loss0, te_acc0, _ = evaluate(model, Xte, Yte, yte)
    print(f"  {0:>5}  {te_loss0:>10.4f}  {tr_acc0:>9.4f}  {te_acc0:>8.4f}  "
          f"{opt.lr:>7.4f}  {time.time()-t0:>6.1f}   <- before training")
    if tracer:
        tracer.log_epoch(0, te_loss0, tr_acc0, te_acc0, opt.lr, time.time() - t0)
        tracer.snapshot(0, model)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        running, seen = 0.0, 0
        for xb, yb in data.iterate_minibatches(Xtr, Ytr, batch_size, rng):
            if augmenter is not None:
                # A fresh warp every epoch, so the model never sees the same
                # image twice. Applied per batch, not once up front -- a fixed
                # augmented copy would just be a bigger set to memorize.
                xb = augmenter(xb, rng)
            loss, _ = model.loss(xb, yb)
            model.backward()
            opt.step(model)
            running += float(loss) * xb.shape[0]
            seen += xb.shape[0]
        if hasattr(opt, "end_epoch"):
            opt.end_epoch()

        train_loss = running / seen          # average over the epoch's batches
        _, tr_acc, _ = evaluate(model, Xtr[:eval_train_subset],
                                Ytr[:eval_train_subset], ytr[:eval_train_subset])
        _, te_acc, _ = evaluate(model, Xte, Yte, yte)
        secs = time.time() - t0
        print(f"  {ep:>5}  {train_loss:>10.4f}  {tr_acc:>9.4f}  {te_acc:>8.4f}  "
              f"{opt.lr:>7.4f}  {secs:>6.1f}")

        if tracer:
            tracer.log_epoch(ep, train_loss, tr_acc, te_acc, opt.lr, secs)
            if ep % snapshot_every == 0 or ep == epochs:
                tracer.snapshot(ep, model, full=(ep == epochs))

    return model


def build_softmax(meta, seed=0):
    return SoftmaxRegression(d_in=meta["n_pixels"], n_classes=meta["n_classes"],
                             weight_scale=0.0, seed=seed)


def build_mlp(meta, seed=0, hidden=256, dropout=0.0):
    return MLP(d_in=meta["n_pixels"], hidden=hidden,
               n_classes=meta["n_classes"], seed=seed, dropout=dropout)


def build_cnn(meta, seed=0, dropout=0.0):
    return CNN(n_classes=meta["n_classes"], channels=(16, 32, 64), seed=seed,
               dropout=dropout)


# key -> (display title, builder, (optimizer, kwargs), needs_flat_input)
MODELS = {
    "softmax":      ("Softmax regression (1 linear layer)", build_softmax,
                     ("sgd", {"lr": 0.15, "lr_decay": 0.95}), True),
    "mlp":          ("MLP 1024-256-46, ReLU, plain SGD", build_mlp,
                     ("sgd", {"lr": 0.15, "lr_decay": 0.95}), True),
    "mlp_momentum": ("MLP 1024-256-46, ReLU, momentum 0.9", build_mlp,
                     ("momentum", {"lr": 0.05, "mu": 0.9, "lr_decay": 0.92}), True),
    "mlp_adam":     ("MLP 1024-256-46, ReLU, Adam", build_mlp,
                     ("adam", {"lr": 1e-3, "lr_decay": 0.92}), True),
    "cnn":          ("CNN 3x[conv-ReLU-pool] + FC, Adam", build_cnn,
                     ("adam", {"lr": 1.5e-3, "lr_decay": 0.85}), False),
}

OPTIMS = {"sgd": SGD, "momentum": Momentum, "adam": Adam}


def build(args, meta, seed=0):
    _, builder, _, _ = MODELS[args.model]
    drop = getattr(args, "dropout", 0.0)
    m = (builder(meta, seed=seed, hidden=args.hidden, dropout=drop)
         if builder is build_mlp else builder(meta, seed=seed, dropout=drop))
    m.l2 = getattr(args, "l2", 0.0)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="softmax", choices=sorted(MODELS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=None,
                    help="overrides the model's default learning rate")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-decay", type=float, default=None)
    ap.add_argument("--optimizer", default=None, choices=sorted(OPTIMS))
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--l2", type=float, default=0.0,
                    help="L2 coefficient, added to the loss (checkable)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--augment", action="store_true",
                    help="random affine + occasional elastic warp per batch")
    ap.add_argument("--wd", type=float, default=0.0,
                    help="DECOUPLED weight decay (AdamW style), applied by the "
                         "optimizer rather than through the gradient")
    ap.add_argument("--tag", default=None,
                    help="suffix for the saved trace/weights, so variants do "
                         "not overwrite the baseline")
    ap.add_argument("--limit", type=int, default=None,
                    help="train on a subset (useful for the CNN in stage 4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--skip-gradcheck", action="store_true")
    args = ap.parse_args()

    title, builder, (def_opt, def_kw), flat = MODELS[args.model]
    out_key = args.model + (f"_{args.tag}" if args.tag else "")
    bits = []
    if args.l2: bits.append(f"L2 {args.l2:g}")
    if args.wd: bits.append(f"wd {args.wd:g}")
    if args.dropout: bits.append(f"dropout {args.dropout:g}")
    if args.augment: bits.append("augment")
    if bits:
        title = f"{title} + {', '.join(bits)}"
    Xtr, Ytr, ytr, meta = data.load("train", flat=flat, limit=args.limit,
                                    seed=args.seed, shuffle=True)
    Xte, Yte, yte, _ = data.load("test", flat=flat)
    print(f"train {Xtr.shape}  test {Xte.shape}  classes {meta['n_classes']}")
    print(f"chance accuracy = {1/meta['n_classes']:.4f}, "
          f"chance loss = ln({meta['n_classes']}) = {np.log(meta['n_classes']):.4f}")

    # ---- gradient check BEFORE training, every time ----
    # Cheap (a few hundred forward passes on 8 samples) and it means we can
    # never accidentally train on a gradient we have not verified.
    if not args.skip_gradcheck:
        # Models containing ReLU or max-pool are only piecewise linear, so a
        # few entries legitimately fail (see the kink note in gradcheck.py).
        kinked = any(type(l).__name__ in ("ReLU", "MaxPool2D")
                     for l in build(args, meta).layers)
        pooled = any(type(l).__name__ == "MaxPool2D"
                     for l in build(args, meta).layers)
        gmodel = build(args, meta, seed=123)
        grng = np.random.default_rng(7)
        for layer, pname, p in gmodel.param_items():
            # Randomize ONLY the parameters that are exactly zero (softmax's
            # zero-init W, and every bias), so a gradient bug cannot hide
            # behind a multiplication by zero.
            #
            # Crucially we do NOT overwrite He-initialized weights. Replacing
            # them with an arbitrary std wrecks the layer-to-layer variance
            # the init was chosen to preserve, which parks pre-activations
            # near zero and manufactures ReLU kinks -- turning a correct
            # gradient into a wall of false failures.
            if np.all(p == 0):
                layer.params[pname] = (grng.standard_normal(p.shape)
                                       * 0.05).astype(np.float64)
            else:
                layer.params[pname] = p.astype(np.float64)
        gx = Xtr[:8].astype(np.float64)
        if pooled:
            # ~65% of pixels sit at EXACTLY the background value, so 2x2 pool
            # windows over background are exact ties and argmax flips under any
            # perturbation -- which makes dL/dx untestable by finite
            # differences on raw images. A tiny jitter breaks the ties while
            # keeping the real image distribution. This changes only the batch
            # the CHECK runs on; training is untouched.
            gx = gx + np.random.default_rng(13).standard_normal(gx.shape) * 1e-3
        ok = gradcheck.check_model(gmodel, gx, Ytr[:8].astype(np.float64),
                                   max_checks=150,
                                   allow_kinks=(0.18 if args.dropout
                                                else 0.10) if kinked else 0.0)
        if not ok:
            raise SystemExit("refusing to train on unverified gradients")

    augmenter = None
    if args.augment:
        augmenter = augment_module.make_augmenter(meta["pixel_mean"])
        print("augmentation: random affine (+elastic 30% of batches)")

    model = set_dtype(build(args, meta, seed=args.seed), np.float32)
    if hasattr(model, "set_mode"):
        model.set_mode(True)
    kw = dict(def_kw)
    if args.lr is not None:
        kw["lr"] = args.lr
    if args.lr_decay is not None:
        kw["lr_decay"] = args.lr_decay
    if args.wd:
        kw["weight_decay"] = args.wd
    opt = OPTIMS[args.optimizer or def_opt](**kw)
    print(f"optimizer: {opt.describe()}")

    tr = None
    if not args.no_trace:
        tr = tracer_module.Tracer(out_key, title)
        tr.meta = {
            "n_classes": meta["n_classes"], "img_size": meta["img_size"],
            "class_names": meta["class_names"], "glyphs": meta["glyphs"],
            "pixel_mean": meta["pixel_mean"],
            "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size,
                            "seed": args.seed, **opt.describe()},
            "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]),
        }

    train(model, opt, Xtr, Ytr, ytr, Xte, Yte, yte, epochs=args.epochs,
          batch_size=args.batch_size, seed=args.seed, tracer=tr, label=title,
          augmenter=augmenter)

    te_loss, te_acc, preds = evaluate(model, Xte, Yte, yte)
    print(f"\nFINAL  test loss {te_loss:.4f}   test accuracy {te_acc:.4f} "
          f"({te_acc*100:.2f}%)")

    if tr is not None:
        # Trace one real test image end to end, in float64 so the recorded
        # numbers are the clean ones.
        f64 = set_dtype(model, np.float64)
        pick = int(np.flatnonzero(yte == 10)[0])     # class 10 = ka
        x1 = Xte[pick:pick + 1].astype(np.float64)
        Y1 = Yte[pick:pick + 1].astype(np.float64)
        tr.set_sample(x1[0], yte[pick], meta)
        tracer_module.trace_one_sample(f64, x1, Y1, tr, layers_module)
        tr.save(extra={"final": {"test_loss": round(float(te_loss), 6),
                                 "test_acc": round(float(te_acc), 6)}})
        set_dtype(model, np.float32)

    np.save(os.path.join(HERE, "traces", f"{out_key}_preds.npy"), preds)
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    np.savez(os.path.join(HERE, "weights", f"{out_key}.npz"),
             **{f"{l.name}.{k}": v for l, k, v in model.param_items()})
    print(f"weights -> weights/{out_key}.npz")


if __name__ == "__main__":
    main()

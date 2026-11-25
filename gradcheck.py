"""
Numerical gradient checking by finite differences.

The idea: a derivative is defined as a limit of a difference quotient, so we
can approximate dL/dtheta WITHOUT any calculus by just nudging theta and
re-running the forward pass. If analytic backprop and that approximation
disagree, backprop is wrong. This catches transposes, missing sums, wrong
broadcast axes and sign errors -- the entire genre of backprop bug.

We use the CENTRAL difference:

    dL/dtheta  ~=  ( L(theta + eps) - L(theta - eps) ) / (2 * eps)

and not the forward difference (L(theta+eps) - L(theta))/eps, because Taylor
expanding both shows the forward version has error O(eps) while the central
version's O(eps) terms cancel, leaving error O(eps^2). That is the difference
between agreeing to ~4 digits and agreeing to ~10.


A NOTE ON KINKS (ReLU, max pooling)
-----------------------------------
Finite differences assume the function is differentiable between theta-eps
and theta+eps. ReLU and max-pool are only PIECEWISE linear, so if a nudge of
eps flips a unit from off to on, or changes which element wins a pooling
window, the difference quotient measures a JUMP rather than a slope and the
check reports a large error on completely correct code.

This is not hypothetical here. Two things make it common in this project:

  * the dataset background is EXACTLY constant (every background pixel
    normalizes to the same -0.240005, and ~65% of pixels are background), so
    2x2 pooling windows over background contain exact ties and argmax flips
    under any perturbation whatsoever;
  * with 70k parameters, some pre-activation is nearly always closer to zero
    than eps -- measured: min|z| = 8.5e-6 against eps = 1e-5.

So a kinked model is checked by OUTLIER COUNT, not by the maximum: correct
code gives a handful of wild entries and a clean ~1e-9 for everything else,
while a real bug moves most entries at once. check_model reports both, and
`allow_kinks` sets how large a fraction may be written off this way.
To verify the smooth parts in isolation, check a model with the ReLU and
pooling layers removed -- that one must pass on the maximum.

Two practical requirements:
  * float64 everywhere. In float32, L has only ~7 significant digits, so
    L(t+eps) - L(t-eps) is catastrophic cancellation and the check fails even
    on correct code. This is the single most common reason gradcheck
    "mysteriously" fails.
  * no randomness between the two evaluations (no dropout, fixed batch),
    or you are differencing noise.

Comparison metric: max absolute disagreement, normalized by the size of the
largest gradient entry. See grad_error() for why that beats per-entry
relative error.

Rules of thumb in float64 with eps=1e-5, using the normalized error defined
in grad_error() below:
    < 1e-9   perfect
    < 1e-7   correct
    > 1e-4   almost certainly a bug
"""

import numpy as np

EPS = 1e-5
TINY = 1e-12


def grad_error(analytic, numeric, tol=1e-7):
    """How badly do two gradients disagree?

    Returns (worst_err, scale, n_bad, n_total, robust_err) where errors are
    normalized by max|analytic| and n_bad counts entries above `tol`.

        normalized_err = max|analytic - numeric| / max|analytic|

    Why not per-entry relative error (|a-b|/|a| for each entry, take the max)?
    Because it produces false alarms. A saturated softmax has probabilities
    around 1e-11, so some gradient entries are ~1e-12. A central difference
    can only resolve a change in L of roughly |L| * 2.2e-16 / eps, about 1e-10
    here -- a hundred times larger than the entry itself. For those entries we
    would be dividing noise by noise and reading off "relative error ~ 1" on
    completely correct code.

    Normalizing by the LARGEST gradient instead gives one stable number that
    means "the worst disagreement, as a fraction of the biggest gradient
    present". Any bug worth catching -- a transpose, a missing sum, a sign --
    moves a large entry, so it lands far above tolerance. Genuine
    finite-difference noise lands around 1e-9.
    """
    a = np.asarray(analytic, dtype=np.float64).ravel()
    b = np.asarray(numeric, dtype=np.float64).ravel()
    scale = float(np.abs(a).max())
    if scale == 0.0:
        scale = float(np.abs(b).max())
        if scale == 0.0:
            return 0.0, 0.0, 0, a.size, 0.0      # both identically zero
    d = np.abs(a - b) / scale
    n_bad = int((d > tol).sum())
    # Robust statistic: the worst error among the entries that are NOT
    # outliers. For a smooth model this equals the max. For a model with
    # ReLU/max-pool it separates "a few entries sit on a kink" from
    # "the gradient is systematically wrong".
    robust = float(np.sort(d)[max(0, d.size - n_bad - 1)]) if n_bad < d.size else float(d.min())
    return float(d.max()), scale, n_bad, int(d.size), robust


def numeric_grad(loss_fn, theta, eps=EPS, max_checks=None, rng=None):
    """Finite-difference dL/dtheta, computed IN PLACE on theta.

    loss_fn() must re-run the forward pass and return a scalar loss that
    depends on the current contents of `theta`.

    For speed we can sample a random subset of entries instead of all of them
    (a 1024x46 W would otherwise need 94,208 forward passes). Checking a few
    hundred random entries catches essentially every real bug.
    """
    grad = np.zeros_like(theta, dtype=np.float64)
    idx_all = np.arange(theta.size)
    if max_checks is not None and theta.size > max_checks:
        rng = rng or np.random.default_rng(0)
        idx_all = rng.choice(theta.size, size=max_checks, replace=False)
        checked_mask = np.zeros(theta.size, dtype=bool)
        checked_mask[idx_all] = True
    else:
        checked_mask = np.ones(theta.size, dtype=bool)

    flat = theta.reshape(-1)
    gflat = grad.reshape(-1)
    for i in idx_all:
        orig = flat[i]
        flat[i] = orig + eps
        lp = loss_fn()
        flat[i] = orig - eps
        lm = loss_fn()
        flat[i] = orig                      # restore exactly
        gflat[i] = (lp - lm) / (2 * eps)

    return grad, checked_mask.reshape(theta.shape)



def _verdict(err, n_bad, n_tot, robust, tol, allow_kinks, scale):
    """PASS, PASS* (kink outliers within budget), or FAIL."""
    if err < tol:
        return True, f"PASS   ({n_tot} entries, |grad|max={scale:.3e})"
    frac = n_bad / max(1, n_tot)
    if allow_kinks and frac <= allow_kinks and robust < tol:
        return True, (f"PASS*  {n_bad}/{n_tot} kink outliers, "
                      f"rest agree to {robust:.1e}")
    return False, (f"FAIL   {n_bad}/{n_tot} entries off "
                   f"(rest agree to {robust:.1e})")


def check_model(model, x, Y, max_checks=200, eps=EPS, verbose=True, tol=1e-7,
                allow_kinks=0.0):
    """Check every parameter gradient of a model, plus dL/dx.

    allow_kinks: fraction of entries permitted to exceed tol while the result
    still counts as a pass, PROVIDED everything else agrees to within tol.
    Use 0.0 for smooth models (plain Linear + softmax) and ~0.10 for anything
    containing ReLU or max pooling -- see the note on kinks above. Such a
    result prints as "PASS*" with the outlier count, never as a silent pass.
    """
    x = np.asarray(x, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    for layer, pname, p in model.param_items():
        layer.params[pname] = p.astype(np.float64)

    # Dropout is random, so L(theta+eps) and L(theta-eps) would otherwise use
    # DIFFERENT masks and we would be differencing noise instead of measuring
    # a slope. Run one forward pass to draw a mask, then freeze it for the
    # whole check. The gradient being verified is the one for that mask, which
    # is exactly the gradient backprop computes on any given step.
    frozen = [l for l in getattr(model, "layers", [])
              if type(l).__name__ == "Dropout" and l.train and l.p > 0]
    if frozen:
        model.loss(x, Y)
        for l in frozen:
            l.fixed = True

    # Analytic pass first.
    loss, _ = model.loss(x, Y)
    dx_analytic = model.backward()

    results = []
    ok = True

    for layer, pname, _ in list(model.param_items()):
        analytic = layer.grads.get(pname, NotImplemented)
        if analytic is NotImplemented or analytic is None:
            results.append((f"{layer.name}.{pname}", None,
                            "NOT IMPLEMENTED -- still a TODO"))
            ok = False
            continue

        theta = layer.params[pname]
        num, mask = numeric_grad(lambda: model.loss(x, Y)[0], theta,
                                 eps=eps, max_checks=max_checks)
        analytic = np.asarray(analytic, dtype=np.float64)
        if analytic.shape != theta.shape:
            results.append((f"{layer.name}.{pname}", None,
                            f"SHAPE MISMATCH: grad {analytic.shape} vs param {theta.shape}"))
            ok = False
            continue
        err, scale, n_bad, n_tot, robust = grad_error(analytic[mask], num[mask], tol)
        good, note = _verdict(err, n_bad, n_tot, robust, tol, allow_kinks, scale)
        ok = ok and good
        results.append((f"{layer.name}.{pname}", err, note))

    # dL/dx: nudge the input itself. Confirms the layer passes gradient
    # backward correctly, which only matters once there is a layer behind it
    # (step 3), but it is free to verify now.
    x_work = x.copy()

    def loss_of_x():
        return model.loss(x_work, Y)[0]

    num_dx, mask_dx = numeric_grad(loss_of_x, x_work, eps=eps, max_checks=max_checks)
    err_dx, scale_dx, nb, nt, rb = grad_error(
        np.asarray(dx_analytic, dtype=np.float64)[mask_dx], num_dx[mask_dx], tol)
    good, note = _verdict(err_dx, nb, nt, rb, tol, allow_kinks, scale_dx)
    ok = ok and good
    results.append(("dL/dx (input)", err_dx, note))

    if verbose:
        print(f"\ngradient check  (central differences, eps={eps}, float64, "
              f"tol={tol})")
        print(f"  batch: x {x.shape}, Y {Y.shape}, loss = {loss:.6f}")
        print("  " + "-" * 62)
        for name, err, note in results:
            errs = "      --     " if err is None else f"{err:.3e}"
            print(f"  {name:<28} err={errs}  {note}")
        print("  " + "-" * 62)
        print(f"  {'ALL GRADIENTS OK' if ok else 'SOME GRADIENTS ARE WRONG'}\n")

    return ok


def check_criterion(crit, z, Y, eps=EPS, tol=1e-7, verbose=True):
    """Check dL/dz of the fused softmax+cross-entropy on its own.

    Worth isolating: if this is wrong, EVERY layer's check fails and the
    output tells you nothing about where the bug is.
    """
    z = np.asarray(z, dtype=np.float64).copy()
    Y = np.asarray(Y, dtype=np.float64)
    crit.forward(z, Y)
    analytic = crit.backward()
    num, mask = numeric_grad(lambda: crit.forward(z, Y)[0], z, eps=eps)
    err, scale, _nb, _nt, _rb = grad_error(analytic[mask], num[mask], tol)
    good = err < tol
    if verbose:
        print(f"  {'SoftmaxCrossEntropy.dz':<28} err={err:.3e}  "
              f"{'PASS' if good else 'FAIL'}  "
              f"({z.size} entries, |grad|max={scale:.3e})")
    return good


if __name__ == "__main__":
    import data
    from layers import SoftmaxRegression, SoftmaxCrossEntropy

    rng = np.random.default_rng(0)

    # A small, fixed batch. Gradcheck does not need real data -- but using
    # real data means a bug that only shows on real input statistics (e.g.
    # all-zero background pixels) still gets caught.
    X, Y, y, meta = data.load("train", flat=True, limit=8, seed=1)
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)

    print("=" * 66)
    print("part 1: the loss on its own (no parameters involved)")
    print("=" * 66)
    z = rng.standard_normal((8, 46)) * 3.0     # big logits: also tests stability
    check_criterion(SoftmaxCrossEntropy(), z, Y)

    print("\nstability check: logits of magnitude 1e4 must not produce nan")
    z_huge = rng.standard_normal((4, 46)) * 1e4
    Yh = np.eye(46)[rng.integers(0, 46, 4)]
    crit = SoftmaxCrossEntropy()
    lh, ph = crit.forward(z_huge, Yh)
    print(f"  loss={lh:.4f}  finite={np.isfinite(lh)}  "
          f"probs sum to 1: {np.allclose(ph.sum(1), 1)}  any nan: {np.isnan(ph).any()}")

    print("\n" + "=" * 66)
    print("part 2: the full softmax regression model")
    print("=" * 66)
    # Random (not zero) init, so a dW bug cannot hide behind W == 0.
    model = SoftmaxRegression(d_in=meta["n_pixels"], n_classes=meta["n_classes"],
                              weight_scale=0.05, seed=3)
    ok = check_model(model, X, Y, max_checks=200)
    raise SystemExit(0 if ok else 1)

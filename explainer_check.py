"""
Verify that the explainer page teaches what the repo actually does.

viz/explainer_math.js recomputes every number shown on the explainer, in the
browser, from a handful of toy inputs. That is only worth anything if it agrees
with layers.py. So: push the identical inputs through the real layers and
assert the two sets of numbers match.

Same bar as export_check.py -- not bit-identical (JSON round-trips through
doubles), but agreeing far below anything that could change what the page says.

    .venv/bin/python explainer_check.py

Needs node to evaluate the JS. If node is missing the check is skipped loudly
rather than silently passing.
"""

import json
import os
import shutil
import subprocess
import sys

import numpy as np

from layers import (Conv2D, MaxPool2D, ReLU, SoftmaxCrossEntropy, Linear,
                    im2col, col2im)

HERE = os.path.dirname(os.path.abspath(__file__))
MATH_JS = os.path.join(HERE, "viz", "explainer_math.js")
TOL = 1e-9


def from_js():
    """Evaluate explainer_math.js under node and return its numbers as JSON."""
    node = shutil.which("node")
    if node is None:
        print("node not found -- cannot check the explainer's JS. "
              "Install node or run this check elsewhere.")
        raise SystemExit(2)
    script = f"""
    const EX = require({json.dumps(MATH_JS)});
    const net = EX.netForwardBackward();
    const pool = EX.maxPool();
    const ce = EX.crossEntropy(EX.LOGITS, EX.TRUE_CLASS);
    const paths = EX.optimPaths();
    console.log(JSON.stringify({{
      conv: EX.convDirect(),
      cols: EX.im2col(),
      ker_row: EX.kerRow(),
      relu: EX.relu(EX.convDirect()),
      pool_out: pool.out, pool_idx: pool.idx,
      pool_dx: EX.maxPoolBackward(),
      probs: ce.probs, loss: ce.loss, dz: ce.dz,
      net: net,
      col2im: EX.col2im().dx,
      sgd: paths.sgd.path, mom: paths.mom.path, adam: paths.adam.path,
    }}));
    """
    out = subprocess.run([node, "-e", script], capture_output=True, text=True,
                         cwd=HERE)
    if out.returncode != 0:
        print(out.stderr.strip())
        raise SystemExit("explainer_math.js failed to run under node")
    return json.loads(out.stdout)


RESULTS = []


def agree(name, numpy_val, js_val, tol=TOL):
    a = np.asarray(numpy_val, dtype=np.float64)
    b = np.asarray(js_val, dtype=np.float64)
    if a.shape != b.shape:
        RESULTS.append((name, False, f"shape {a.shape} vs {b.shape}"))
        return
    err = float(np.abs(a - b).max()) if a.size else 0.0
    RESULTS.append((name, err <= tol, f"max|Δ| = {err:.2e}"))


def main():
    js = from_js()

    # The toy inputs, mirrored from explainer_math.js. Kept here rather than
    # parsed out of the JS so a silent edit to either side shows up as a
    # disagreement instead of being copied into both.
    img = np.array([[0, 0, 3, 0, 0],
                    [0, 2, 8, 1, 0],
                    [1, 7, 9, 6, 0],
                    [0, 3, 8, 2, 0],
                    [0, 0, 4, 0, 0]], dtype=np.float64)
    ker = np.array([[-1, 2, -1],
                    [-1, 2, -1],
                    [-1, 2, -1]], dtype=np.float64)
    x = img[None, None]                      # (1, 1, 5, 5)

    # ---- 1 & 2. convolution, and im2col underneath it ----
    conv = Conv2D(c_in=1, c_out=1, k=3, stride=1, pad=0)
    conv.params["W"] = ker[None, None]       # (F=1, C=1, 3, 3)
    conv.params["b"] = np.zeros(1)
    out = conv.forward(x)
    agree("Conv2D.forward -> output 3x3", out[0, 0], js["conv"])

    cols, (oh, ow) = im2col(x, 3, 3, 1, 0)
    agree("im2col -> 9 offsets x 9 positions", cols[0], js["cols"])
    agree("filter flattened to one row", ker.reshape(1, 9), js["ker_row"])

    # The page's claim: the matmul reproduces the sliding window exactly.
    by_matmul = (np.asarray(js["ker_row"]) @ np.asarray(js["cols"])).reshape(oh, ow)
    agree("one matmul == sliding window", out[0, 0], by_matmul)

    # ---- 3. ReLU ----
    agree("ReLU(conv output)", ReLU().forward(out[0, 0]), js["relu"])

    # ---- 4 & 7. max pool, forward and backward ----
    pool_in = np.array([[1, 7, 2, 0],
                        [4, 3, 6, 5],
                        [0, 2, 9, 1],
                        [8, 3, 4, 2]], dtype=np.float64)[None, None]
    mp = MaxPool2D(pool=2)
    pout = mp.forward(pool_in)
    agree("MaxPool2D.forward -> 2x2", pout[0, 0], js["pool_out"])
    agree("MaxPool2D winning index per window", mp.cache["idx"][0, 0], js["pool_idx"])

    dout = np.array([[1.0, 2.0], [3.0, 4.0]])[None, None]
    agree("MaxPool2D.backward -> gradient routed to winners",
          mp.backward(dout)[0, 0], js["pool_dx"])

    # ---- 5. softmax + cross-entropy ----
    logits = np.array([[2.0, 0.5, -1.0, 2.6]])
    Y = np.zeros((1, 4)); Y[0, 0] = 1.0
    ce = SoftmaxCrossEntropy()
    loss, probs = ce.forward(logits, Y)
    agree("softmax probabilities", probs[0], js["probs"])
    agree("cross-entropy loss", [loss], [js["loss"]])
    agree("dL/dz = p - y", ce.backward()[0], js["dz"])

    # ---- 6. backprop through the tiny 3 -> 2 -> 2 net ----
    nx = np.array([[1.0, 0.0, 2.0]])
    W1 = np.array([[0.5, -0.4], [1.0, 0.3], [-0.5, 0.6]])
    b1 = np.array([0.2, -0.1])
    W2 = np.array([[0.8, -0.6], [-0.3, 0.9]])
    b2 = np.array([0.05, 0.0])

    lin1, rl, lin2 = Linear(3, 2), ReLU(), Linear(2, 2)
    lin1.params["W"], lin1.params["b"] = W1, b1
    lin2.params["W"], lin2.params["b"] = W2, b2
    ce2 = SoftmaxCrossEntropy()

    z1 = lin1.forward(nx)
    a1 = rl.forward(z1)
    z2 = lin2.forward(a1)
    Y2 = np.zeros((1, 2)); Y2[0, 0] = 1.0
    nloss, nprobs = ce2.forward(z2, Y2)

    net = js["net"]
    agree("tiny net: z1 = xW1 + b1", z1, net["z1"])
    agree("tiny net: a1 = ReLU(z1)", a1, net["a1"])
    agree("tiny net: z2 = a1W2 + b2", z2, net["z2"])
    agree("tiny net: probabilities", nprobs, net["probs"])
    agree("tiny net: loss", [nloss], [net["loss"]])

    dz2 = ce2.backward()
    da1 = lin2.backward(dz2)
    dz1 = rl.backward(da1)
    dx = lin1.backward(dz1)
    agree("tiny net: dL/dz2 = p - y", dz2, net["dz2"])
    agree("tiny net: dW2 = a1.T @ dz2", lin2.grads["W"], net["dW2"])
    agree("tiny net: db2", lin2.grads["b"], net["db2"])
    agree("tiny net: dL/da1 = dz2 @ W2.T", da1, net["da1"])
    agree("tiny net: dz1 (ReLU gate applied)", dz1, net["dz1"])
    agree("tiny net: dW1 = x.T @ dz1", lin1.grads["W"], net["dW1"])
    agree("tiny net: db1", lin1.grads["b"], net["db1"])
    agree("tiny net: dL/dx", dx, net["dx"])

    # ---- 8. col2im accumulation ----
    dcols = np.ones((1, 9, 9))
    agree("col2im -> overlapping gradients summed",
          col2im(dcols, (1, 1, 5, 5), 3, 3, 1, 0)[0, 0], js["col2im"])

    # ---- 9. the three optimizers on the same quadratic ----
    # Run the real optimizers from optim.py against a one-parameter "model",
    # so the page's paths are the repo's update rules and not a paraphrase.
    import optim

    class Quad:
        """Minimal duck-typed model: one parameter vector, analytic gradient."""
        def __init__(self, w0):
            self.params = {"w": np.array(w0, dtype=np.float64)}
            self.grads = {}

        def param_items(self):
            return [(self, "w", self.params["w"])]

        def grad_here(self):
            w = self.params["w"]
            self.grads["w"] = np.array([1.0 * w[0], 40.0 * w[1]])

    def run(opt, n=60):
        q = Quad([-2.6, 0.9])
        path = [q.params["w"].copy()]
        for _ in range(n):
            q.grad_here()
            opt.step(q)
            path.append(q.params["w"].copy())
        return np.array(path)

    agree("SGD path", run(optim.SGD(lr=0.04)), js["sgd"], tol=1e-8)
    agree("Momentum path", run(optim.Momentum(lr=0.04, mu=0.9)), js["mom"], tol=1e-8)
    agree("Adam path", run(optim.Adam(lr=0.4)), js["adam"], tol=1e-8)

    # ---- report ----
    width = max(len(n) for n, _, _ in RESULTS)
    print(f"\n{'explainer_math.js  vs  layers.py / optim.py':<{width + 24}}")
    print("-" * (width + 24))
    for name, ok, detail in RESULTS:
        print(f"  {name:<{width}}  {detail:>14}  {'PASS' if ok else 'FAIL'}")
    bad = [n for n, ok, _ in RESULTS if not ok]
    print("-" * (width + 24))
    if bad:
        print(f"{len(bad)} of {len(RESULTS)} disagree: {', '.join(bad)}")
        return 1
    print(f"all {len(RESULTS)} quantities agree to {TOL:g} or better")
    return 0


if __name__ == "__main__":
    sys.exit(main())

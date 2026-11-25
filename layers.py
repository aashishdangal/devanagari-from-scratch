"""
Layers, written so every one of them obeys the same contract:

    out  = layer.forward(x)        caches whatever backward() will need
    dx   = layer.backward(dout)    dout = dL/d(out); returns dL/dx
                                   and fills layer.grads[name] for each param

Sticking to that contract is what lets train.py loop over a list of layers
without knowing what any of them are, and lets gradcheck.py test them all
with one generic routine.

Convention: dout arriving at a layer ALREADY includes the 1/N batch averaging
(it is introduced once, in SoftmaxCrossEntropy). So no layer divides by N.
"""

import numpy as np


class Layer:
    """Base class. params/grads are parallel dicts keyed by parameter name."""

    def __init__(self):
        self.params = {}
        self.grads = {}
        self.cache = {}
        self.name = type(self).__name__

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def out_shape(self, in_shape):
        """For drawing the network diagram in the visualizer."""
        return in_shape


class Linear(Layer):
    """Fully connected layer: z = x @ W + b

    forward:   x (N, d_in)  ->  z (N, d_out)
    backward:  dout (N, d_out) -> dx (N, d_in), plus grads for W and b
    """

    def __init__(self, d_in, d_out, weight_scale=None, rng=None, name=None,
                 init="he"):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        # init="he"      -> std = sqrt(2 / d_in)   (for layers feeding a ReLU)
        # weight_scale=k -> std = k                (explicit; k=0 means zeros)
        #
        # Where the 2 comes from: for z = sum_i w_i x_i with independent
        # zero-mean terms, Var(z) = d_in * Var(w) * Var(x). Keeping activation
        # variance constant across layers would want Var(w) = 1/d_in -- but
        # ReLU then deletes half the distribution, and for z symmetric about 0,
        # E[max(0,z)^2] = Var(z)/2. The factor 2 restores exactly that loss.
        #
        # Zero init is correct for single-layer softmax (convex, one optimum)
        # and FATAL for an MLP: identical hidden units get identical gradients
        # and stay identical forever, so 256 units would behave as 1.
        if weight_scale is None:
            weight_scale = np.sqrt(2.0 / d_in) if init == "he" else 0.01
        self.params["W"] = (rng.standard_normal((d_in, d_out)) * weight_scale).astype(np.float64)
        self.params["b"] = np.zeros(d_out, dtype=np.float64)
        self.d_in, self.d_out = d_in, d_out
        if name:
            self.name = name

    def forward(self, x):
        self.cache["x"] = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        """dout is dL/dz with shape (N, d_out)."""
        x = self.cache["x"]
        W = self.params["W"]

        # dL/dW[j,k] = sum_i dout[i,k] * x[i,j]
        #
        # The sum runs over the BATCH index i, so i must be the index that is
        # contracted away by the matrix product. x is (N, d_in) and dout is
        # (N, d_out); both carry i on axis 0. Transposing x puts i on its
        # second axis so it meets dout's first axis:
        #
        #     x.T  (d_in, N)  @  dout (N, d_out)  ->  (d_in, d_out)
        #
        # Note the asymmetry with dL/db, which also sums over the batch but
        # has no second index to keep, so it degenerates to a plain .sum(0).
        # A parameter gradient always has the parameter's own shape.
        self.grads["W"] = x.T @ dout

        # dL/db[k] = sum_i dout[i,k] * dz[i,k]/db[k], and dz[i,k]/db[k] = 1,
        # so b just collects the column sums. b is broadcast across the batch
        # in forward, and the gradient of a broadcast is a sum over the
        # broadcast axis -- that rule shows up again and again.
        self.grads["b"] = dout.sum(axis=0)

        # dL/dx[i,j] = sum_k dout[i,k] * W[j,k]  ->  dout @ W.T
        return dout @ W.T

    def out_shape(self, in_shape):
        return (in_shape[0], self.d_out)


class ReLU(Layer):
    """a = max(0, z), applied elementwise.

    forward:   z (N, d) -> a (N, d)
    backward:  dout (N, d) -> dz (N, d), which is dout masked by (z > 0)

    No parameters, so nothing lands in self.grads. Backward is a MASK, not a
    matrix product: gradient passes through units that were active in the
    forward pass and is deleted everywhere else. A unit that was off
    contributed nothing to the loss, so it receives nothing back.

    The kink at exactly z = 0: the derivative does not exist there. The
    subdifferential is the whole interval [0, 1] and any element is a valid
    subgradient; we pick 0 by using a strict `> 0`. Numerically irrelevant
    (z is a float sum of hundreds of terms, so exact 0.0 essentially never
    happens), but it is exactly the point where finite differences break --
    see the note in gradcheck about pre-activations near zero.

    We cache the MASK rather than z itself: same information for backward,
    one byte per entry instead of eight.
    """

    def forward(self, x):
        mask = x > 0
        self.cache["mask"] = mask
        return x * mask

    def backward(self, dout):
        return dout * self.cache["mask"]


class Dropout(Layer):
    """Inverted dropout.

    train: m ~ Bernoulli(1-p),  a = x * m / (1-p)
    eval : a = x                (nothing happens at all)

    Why divide by (1-p) during TRAINING rather than scaling at test time:
    E[m] = 1-p, so dividing makes E[a] = x. The expected activation is
    unchanged, which means inference is a plain forward pass with nothing to
    remember. (The original 2012 formulation scaled at test time instead;
    inverted dropout is strictly more convenient and is what everyone uses.)

    Backward reuses the same mask, because the forward pass was a plain
    elementwise multiply by m/(1-p) and the derivative of that is m/(1-p).

    NOTE FOR GRADIENT CHECKING: this layer is random, so L(theta+eps) and
    L(theta-eps) would use different masks and the difference quotient would
    be differencing noise rather than measuring a slope. Set .fixed = True to
    freeze the current mask; gradcheck does this automatically.
    """

    def __init__(self, p=0.5, rng=None, name=None):
        super().__init__()
        self.p = p
        self.train = True
        self.fixed = False
        self.rng = rng or np.random.default_rng(0)
        self.name = name or f"Dropout(p={p})"

    def forward(self, x):
        if not self.train or self.p <= 0:
            self.cache["mask"] = None
            return x
        if not (self.fixed and self.cache.get("mask") is not None):
            keep = 1.0 - self.p
            self.cache["mask"] = (
                (self.rng.random(x.shape) < keep) / keep).astype(x.dtype)
        return x * self.cache["mask"]

    def backward(self, dout):
        mask = self.cache.get("mask")
        return dout if mask is None else dout * mask


class SoftmaxCrossEntropy:
    """Softmax + cross-entropy fused into one object.

    Fusing them is not just convenience: computed separately you would form P,
    then divide by p_y in the backward pass, which is numerically awful when
    p_y is tiny. Fused, the whole thing is (P - Y)/N and never divides by a
    small number.

    Usage:
        loss, probs = crit.forward(z, Y)   # Y one-hot (N, C)
        dz          = crit.backward()      # (N, C), already averaged by N
    """

    def __init__(self):
        self.cache = {}
        self.name = "SoftmaxCrossEntropy"
        self.params = {}
        self.grads = {}

    @staticmethod
    def log_softmax(z):
        """Numerically stable log(softmax(z)), row-wise.

        softmax(z) == softmax(z - c) for ANY per-row constant c, exactly --
        the e^{-c} factors cancel between numerator and denominator. Choosing
        c = rowmax makes the biggest exponent e^0 = 1, so np.exp can never
        overflow; the rest underflow to 0, which is harmless inside a sum.

        We return log-probabilities rather than probabilities because the loss
        needs log p, and going z -> p -> log p would round a confident-but-
        wrong p down to 0.0 and hand us -inf.
        """
        c = z.max(axis=1, keepdims=True)
        shifted = z - c
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    @staticmethod
    def softmax(z):
        return np.exp(SoftmaxCrossEntropy.log_softmax(z))

    def forward(self, z, Y):
        """z (N, C) logits, Y (N, C) one-hot. Returns (scalar loss, probs)."""
        logp = self.log_softmax(z)
        N = z.shape[0]
        # Because Y is one-hot, (Y * logp).sum(1) picks out log p_{i,y_i}
        # for each row -- the same thing as logp[arange(N), y], but written
        # so the math matches L = -sum_k y_k log p_k literally.
        loss = -(Y * logp).sum() / N
        probs = np.exp(logp)
        self.cache["probs"] = probs
        self.cache["Y"] = Y
        self.cache["N"] = N
        return loss, probs

    def backward(self):
        """dL/dz = (P - Y) / N.

        Derivation: dp_k/dz_j = p_k(delta_kj - p_j) is softmax's full Jacobian.
        Compose with L = -log p_y:
            dL/dz_j = -(1/p_y) * p_y(delta_yj - p_j) = p_j - delta_yj
        The p_y cancels, the 46x46 Jacobian collapses to one subtraction.
        The 1/N is the batch averaging in L; it is introduced here exactly
        once and then flows backward through every other layer untouched.
        """
        P, Y, N = self.cache["probs"], self.cache["Y"], self.cache["N"]
        return (P - Y) / N


class SoftmaxRegression:
    """Stage 2 model: a single Linear layer read out by softmax cross-entropy."""

    l2 = 0.0        # L2 coefficient; 0 disables the penalty entirely

    def __init__(self, d_in=1024, n_classes=46, weight_scale=0.0, seed=0):
        rng = np.random.default_rng(seed)
        # weight_scale=0 -> exact zero init. For a convex single-layer softmax
        # there are no symmetry problems and zeros are the cleanest start.
        self.layers = [Linear(d_in, n_classes, weight_scale=weight_scale,
                              rng=rng, name="Linear(1024->46)")]
        self.criterion = SoftmaxCrossEntropy()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x                       # logits

    def loss(self, x, Y):
        z = self.forward(x)
        loss, probs = self.criterion.forward(z, Y)
        if self.l2:
            # L_total = L_data + (lambda/2) * sum ||W||^2
            # The 1/2 is there purely so the 2 cancels when differentiating.
            # Biases are excluded: a bias shifts the decision boundary rather
            # than scaling an input, so shrinking it only biases the model
            # toward the origin for no benefit.
            loss = loss + 0.5 * self.l2 * sum(
                float((p * p).sum()) for _, n, p in self.param_items() if n == "W")
        return loss, probs

    def backward(self):
        dout = self.criterion.backward()
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        if self.l2:
            # d/dW [ (lambda/2)||W||^2 ] = lambda * W.
            # Substituted into SGD this gives W <- (1 - lr*lambda) W - lr*g,
            # i.e. every step shrinks W multiplicatively -- "weight decay".
            for layer, n, p in self.param_items():
                if n == "W":
                    layer.grads[n] = layer.grads[n] + self.l2 * p
        return dout

    def set_mode(self, train):
        """Switch Dropout layers between training and evaluation."""
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.train = train
        return self

    def predict(self, x):
        return self.forward(x).argmax(axis=1)

    # -- helpers used by gradcheck and the optimizers -------------------
    def param_items(self):
        """Yield (layer, name, array) for every trainable parameter."""
        for layer in self.layers:
            for pname in layer.params:
                yield layer, pname, layer.params[pname]


class MLP:
    """Stage 3: Linear -> ReLU -> Linear -> softmax cross-entropy.

    Same container interface as SoftmaxRegression, so train.py, gradcheck.py
    and tracer.py all work on it with no changes -- which is the payoff for
    making every layer obey one forward/backward contract.
    """

    def __init__(self, d_in=1024, hidden=256, n_classes=46, seed=0, dropout=0.0):
        rng = np.random.default_rng(seed)
        self.layers = [
            # He init: this one feeds a ReLU.
            Linear(d_in, hidden, rng=rng, init="he", name=f"Linear({d_in}->{hidden})"),
            ReLU(),
        ]
        if dropout > 0:
            # After the ReLU, not before: dropping pre-activations would also
            # drop units ReLU was going to zero anyway, so the effective rate
            # would silently depend on how many units happen to be active.
            self.layers.append(Dropout(dropout, rng=rng))
        # The output layer feeds softmax, not ReLU, so the ReLU factor of 2
        # does not apply. Xavier-ish (1/sqrt(n_in)) keeps the initial logits
        # small, which keeps the initial loss near ln(46) instead of starting
        # out wildly overconfident.
        self.layers.append(
            Linear(hidden, n_classes, weight_scale=np.sqrt(1.0 / hidden), rng=rng,
                   name=f"Linear({hidden}->{n_classes})"))
        self.criterion = SoftmaxCrossEntropy()

    l2 = 0.0
    forward = SoftmaxRegression.forward
    loss = SoftmaxRegression.loss
    backward = SoftmaxRegression.backward
    predict = SoftmaxRegression.predict
    param_items = SoftmaxRegression.param_items
    set_mode = SoftmaxRegression.set_mode


# =====================================================================
# Stage 4: convolution, pooling, flattening
# =====================================================================

def im2col(x, kh, kw, stride=1, pad=0):
    """(N, C, H, W) -> (N, C*kh*kw, OH*OW): every sliding patch as a column.

    Convolution's inner sum over (c, u, v) is a dot product between a
    flattened patch and a flattened filter. Lay the patches out as rows and
    the whole convolution becomes ONE matmul that BLAS can run at full speed,
    instead of a six-deep Python loop.

    The price is memory: with a 3x3 kernel each input pixel is copied into up
    to 9 columns. ~9x the memory for ~100x the speed.

    Built from kh*kw strided slice assignments rather than fancy indexing:
    for a fixed kernel offset (u, v), the patch elements at that offset form
    one regular strided slice of the padded input. Nine vectorized copies,
    no index arrays to build.
    """
    N, C, H, W = x.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x

    cols = np.empty((N, C, kh, kw, OH, OW), dtype=x.dtype)
    for u in range(kh):
        u_hi = u + stride * OH
        for v in range(kw):
            v_hi = v + stride * OW
            cols[:, :, u, v, :, :] = xp[:, :, u:u_hi:stride, v:v_hi:stride]
    return cols.reshape(N, C * kh * kw, OH * OW), (OH, OW)


def col2im(cols, x_shape, kh, kw, stride=1, pad=0):
    """Inverse-shaped SCATTER-ADD of im2col. (N, C*kh*kw, OH*OW) -> (N,C,H,W)

    This is NOT the inverse of im2col, and that distinction is the whole
    point. Because patches overlap, one input pixel appears in several
    columns. The chain rule says a value used in several places receives the
    SUM of the gradients from each use, so we accumulate with `+=`.

    Writing `=` here instead of `+=` is the classic convolution bug: the
    forward pass still looks perfectly fine and the network still trains,
    just worse. gradcheck catches it immediately, which is exactly why we
    check before training.
    """
    N, C, H, W = x_shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    cols = cols.reshape(N, C, kh, kw, OH, OW)

    xp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    for u in range(kh):
        u_hi = u + stride * OH
        for v in range(kw):
            v_hi = v + stride * OW
            xp[:, :, u:u_hi:stride, v:v_hi:stride] += cols[:, :, u, v, :, :]
    return xp[:, :, pad:pad + H, pad:pad + W] if pad else xp


class Conv2D(Layer):
    """2-D convolution via im2col.

    W has shape (F, C, kh, kw), b has shape (F,).
    forward:  x (N, C, H, W) -> out (N, F, OH, OW)

    He init here uses fan_in = C*kh*kw, the number of inputs each output unit
    actually sums over -- NOT the number of parameters. The variance argument
    behind He init counts terms in the sum, and weight sharing does not change
    how many terms there are.
    """

    def __init__(self, c_in, c_out, k=3, stride=1, pad=1, rng=None, name=None):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        fan_in = c_in * k * k
        self.params["W"] = (rng.standard_normal((c_out, c_in, k, k))
                            * np.sqrt(2.0 / fan_in)).astype(np.float64)
        self.params["b"] = np.zeros(c_out, dtype=np.float64)
        self.k, self.stride, self.pad = k, stride, pad
        self.c_in, self.c_out = c_in, c_out
        self.name = name or f"Conv({c_in}->{c_out}, {k}x{k})"

    def forward(self, x):
        N, C, H, W = x.shape
        k, s, p = self.k, self.stride, self.pad
        cols, (OH, OW) = im2col(x, k, k, s, p)          # (N, C*k*k, OH*OW)
        # (N, C*k*k, L) -> (N*L, C*k*k): one row per output position.
        cols_flat = cols.transpose(0, 2, 1).reshape(N * OH * OW, C * k * k)
        W_row = self.params["W"].reshape(self.c_out, -1).T   # (C*k*k, F)

        out = cols_flat @ W_row + self.params["b"]           # (N*L, F)
        out = out.reshape(N, OH, OW, self.c_out).transpose(0, 3, 1, 2)

        self.cache.update(x_shape=x.shape, cols_flat=cols_flat, OH=OH, OW=OW)
        return out

    def backward(self, dout):
        N, C, H, W = self.cache["x_shape"]
        k, s, p = self.k, self.stride, self.pad
        OH, OW = self.cache["OH"], self.cache["OW"]
        cols_flat = self.cache["cols_flat"]

        # Match the forward layout: one row per output position.
        dout_r = dout.transpose(0, 2, 3, 1).reshape(N * OH * OW, self.c_out)

        # Identical in form to Linear's gradients, because after im2col this
        # IS a linear layer: the batch axis is now (sample x position), which
        # is precisely what weight sharing means -- every position contributes
        # to the same filter's gradient.
        self.grads["W"] = (cols_flat.T @ dout_r).T.reshape(self.params["W"].shape)
        self.grads["b"] = dout_r.sum(axis=0)

        dcols_flat = dout_r @ self.params["W"].reshape(self.c_out, -1)  # (N*L, C*k*k)
        dcols = dcols_flat.reshape(N, OH * OW, C * k * k).transpose(0, 2, 1)
        return col2im(dcols, (N, C, H, W), k, k, s, p)

    def out_shape(self, in_shape):
        N, C, H, W = in_shape
        OH = (H + 2 * self.pad - self.k) // self.stride + 1
        OW = (W + 2 * self.pad - self.k) // self.stride + 1
        return (N, self.c_out, OH, OW)


class MaxPool2D(Layer):
    """Non-overlapping max pooling (pool == stride).

    forward:  (N, C, H, W) -> (N, C, H//p, W//p)

    d(max)/dx is 1 for the argmax and 0 for every other element, so backward
    ROUTES the incoming gradient to exactly one position per window and
    writes zeros everywhere else. Nothing is averaged or spread.

    Implemented by reshaping each window into a length p*p axis and calling
    argmax on it, which keeps everything vectorized. Ties go to the first
    maximum; exact ties are measure-zero in float arithmetic.

    Like ReLU, this is piecewise linear with kinks, so finite differences are
    invalid wherever a nudge changes which element wins a window.
    """

    def __init__(self, pool=2, name=None):
        super().__init__()
        self.pool = pool
        self.name = name or f"MaxPool({pool}x{pool})"

    def forward(self, x):
        N, C, H, W = x.shape
        p = self.pool
        if H % p or W % p:
            raise ValueError(f"MaxPool{p}: {H}x{W} is not divisible by {p}")
        OH, OW = H // p, W // p
        # (N,C,OH,p,OW,p) -> (N,C,OH,OW,p*p): each window flattened on the last axis.
        xr = (x.reshape(N, C, OH, p, OW, p)
               .transpose(0, 1, 2, 4, 3, 5)
               .reshape(N, C, OH, OW, p * p))
        idx = xr.argmax(axis=-1)
        out = np.take_along_axis(xr, idx[..., None], axis=-1).squeeze(-1)
        self.cache.update(idx=idx, x_shape=x.shape)
        return out

    def backward(self, dout):
        N, C, H, W = self.cache["x_shape"]
        p = self.pool
        OH, OW = H // p, W // p
        idx = self.cache["idx"]

        dxr = np.zeros((N, C, OH, OW, p * p), dtype=dout.dtype)
        # Place each incoming gradient at the winning position only.
        np.put_along_axis(dxr, idx[..., None], dout[..., None], axis=-1)
        return (dxr.reshape(N, C, OH, OW, p, p)
                   .transpose(0, 1, 2, 4, 3, 5)
                   .reshape(N, C, H, W))

    def out_shape(self, in_shape):
        N, C, H, W = in_shape
        return (N, C, H // self.pool, W // self.pool)


class Flatten(Layer):
    """(N, C, H, W) -> (N, C*H*W). No parameters; backward just reshapes back."""

    def __init__(self, name=None):
        super().__init__()
        self.name = name or "Flatten"

    def forward(self, x):
        self.cache["shape"] = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.cache["shape"])

    def out_shape(self, in_shape):
        return (in_shape[0], int(np.prod(in_shape[1:])))


class CNN:
    """Stage 4:  [Conv-ReLU-Pool] x3  ->  Flatten  ->  Linear

      32x32x1  -> conv 16 -> pool -> 16x16x16
               -> conv 32 -> pool ->  8x8x32
               -> conv 64 -> pool ->  4x4x64 = 1024
               -> Linear(1024 -> 46)

    ~70k parameters, about a QUARTER of the MLP's 273k. If weight sharing is
    the real advantage, this should beat the MLP with far fewer parameters and
    a smaller train/test gap. If it needs more parameters to win, the claim
    was wrong.
    """

    def __init__(self, n_classes=46, channels=(16, 32, 64), seed=0, dropout=0.0):
        rng = np.random.default_rng(seed)
        c_prev, size = 1, 32
        self.layers = []
        for c in channels:
            self.layers += [Conv2D(c_prev, c, k=3, stride=1, pad=1, rng=rng),
                            ReLU(), MaxPool2D(2)]
            c_prev, size = c, size // 2
        self.layers += [Flatten()]
        if dropout > 0:
            self.layers.append(Dropout(dropout, rng=rng))
        self.layers += [
            Linear(c_prev * size * size, n_classes,
                   weight_scale=np.sqrt(1.0 / (c_prev * size * size)), rng=rng,
                   name=f"Linear({c_prev*size*size}->{n_classes})"),
        ]
        self.criterion = SoftmaxCrossEntropy()

    l2 = 0.0
    forward = SoftmaxRegression.forward
    loss = SoftmaxRegression.loss
    backward = SoftmaxRegression.backward
    predict = SoftmaxRegression.predict
    param_items = SoftmaxRegression.param_items
    set_mode = SoftmaxRegression.set_mode

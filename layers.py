"""
Layers (stage 2), written so every one of them obeys the same contract:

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

    def __init__(self, d_in, d_out, weight_scale=None, rng=None, name=None):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        # Softmax regression works fine from zeros, but we keep a small random
        # init available so the same class is reusable later.
        if weight_scale is None:
            weight_scale = 0.01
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
        return loss, probs

    def backward(self):
        dout = self.criterion.backward()
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def predict(self, x):
        return self.forward(x).argmax(axis=1)

    # -- helpers used by gradcheck and the optimizers -------------------
    def param_items(self):
        """Yield (layer, name, array) for every trainable parameter."""
        for layer in self.layers:
            for pname in layer.params:
                yield layer, pname, layer.params[pname]

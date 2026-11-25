"""
Optimizers, written by hand.

Each one owns its own state and exposes the same two-method interface:

    opt.step(model)    read layer.grads, update layer.params in place
    opt.lr             current learning rate (logged each epoch)

Stage 2 only needs plain SGD. Momentum and Adam arrive in stage 3, where we
can compare them on the same MLP and actually see the difference.
"""

import numpy as np


class SGD:
    """theta <- theta - lr * dL/dtheta

    That is the whole algorithm. Two things worth being clear about:

    * The gradient already carries the 1/N batch average (introduced once, in
      SoftmaxCrossEntropy.backward), so `lr` means the same thing regardless
      of batch size. Without that, doubling the batch would silently double
      the effective step.

    * Mini-batch SGD is not "approximate gradient descent you settle for".
      The gradient over a random batch is an unbiased estimate of the full
      gradient, and the noise in it is useful -- it is part of why SGD
      generalizes. We get ~611 updates per epoch at batch 128 instead of 1.
    """

    def __init__(self, lr=0.1, lr_decay=1.0, weight_decay=0.0):
        self.lr = lr
        self.lr_decay = lr_decay
        self.weight_decay = weight_decay   # multiplied into lr at the end of each epoch

    def step(self, model):
        for layer, pname, p in model.param_items():
            g = layer.grads.get(pname)
            if g is None or g is NotImplemented:
                raise RuntimeError(
                    f"{layer.name}.{pname} has no gradient -- is it still a TODO?")
            # In-place so we never reallocate a 1024x46 array 611 times an epoch.
            p -= self.lr * g.astype(p.dtype, copy=False)
            if self.weight_decay and pname == "W":
                p -= self.lr * self.weight_decay * p

    def end_epoch(self):
        self.lr *= self.lr_decay

    def describe(self):
        return {"type": "SGD", "lr": self.lr, "lr_decay": self.lr_decay}


class Momentum:
    """Heavy-ball momentum.

        v <- mu * v - lr * g
        theta <- theta + v

    v is a decaying running sum of past gradients. Unrolling it shows why it
    helps: in a direction where the gradient keeps the same sign, the
    geometric series sums to an effective step 1/(1-mu) times larger than
    plain SGD -- 10x at mu=0.9. In a direction where the gradient oscillates,
    successive terms cancel instead.

    That is exactly the right behaviour in a ravine (a loss surface much more
    curved across than along): it accelerates along the floor while damping
    the bouncing between the walls. Those ravines are what make plain SGD
    crawl once it is near a minimum.

    Note the sign convention: v already carries the minus, so theta += v.
    Writing `v = mu*v + g` and `theta -= lr*v` is the same algorithm with lr
    folded in differently -- worth knowing because the two appear
    interchangeably in papers and give different effective learning rates.
    """

    def __init__(self, lr=0.1, mu=0.9, lr_decay=1.0, weight_decay=0.0):
        self.lr, self.mu, self.lr_decay = lr, mu, lr_decay
        self.weight_decay = weight_decay
        self.v = {}          # one velocity buffer per parameter

    def _buf(self, key, like):
        if key not in self.v:
            self.v[key] = np.zeros_like(like)
        return self.v[key]

    def step(self, model):
        for layer, pname, p in model.param_items():
            g = layer.grads[pname].astype(p.dtype, copy=False)
            v = self._buf(f"{id(layer)}.{pname}", p)
            v *= self.mu
            v -= self.lr * g
            p += v
            if self.weight_decay and pname == "W":
                p -= self.lr * self.weight_decay * p

    def end_epoch(self):
        self.lr *= self.lr_decay

    def describe(self):
        return {"type": "Momentum", "lr": self.lr, "mu": self.mu,
                "lr_decay": self.lr_decay}


class Adam:
    """Adaptive moment estimation.

        m <- b1*m + (1-b1)*g          first moment  (mean of g)
        v <- b2*v + (1-b2)*g^2        second moment (mean of g^2, uncentred)
        mhat = m / (1 - b1^t)         bias correction
        vhat = v / (1 - b2^t)
        theta <- theta - lr * mhat / (sqrt(vhat) + eps)

    Two separate ideas, often conflated:

    1. m is momentum, as above -- a smoothed gradient direction.

    2. Dividing by sqrt(vhat) makes the update SCALE-FREE. If a parameter's
       gradient is consistently tiny, sqrt(vhat) is tiny too and the ratio is
       still order 1, so every parameter moves by roughly +/- lr per step
       regardless of its gradient's magnitude. For image models that matters:
       pixels near the border are almost always background and have minute
       gradients, so under plain SGD they barely train at all.

    Why bias correction is not optional: m and v start at 0, so after one
    step m = (1-b1)*g = 0.1*g, a 10x underestimate of the gradient. Dividing
    by (1 - b1^1) = 0.1 recovers g exactly. Skip it and the first ~50 steps
    are nearly frozen, then overshoot as the bias wears off. t counts STEPS,
    not epochs.

    eps sits OUTSIDE the sqrt (sqrt(vhat) + eps). It only exists to stop a
    division by zero when a gradient has been exactly 0 for a while.
    """

    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, lr_decay=1.0,
                 weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.lr_decay = lr_decay
        # DECOUPLED weight decay (AdamW). Putting L2 in the gradient instead
        # means the decay term gets divided by sqrt(vhat) along with
        # everything else, so parameters with large gradients receive LESS
        # decay -- the opposite of what was intended. Applying it directly to
        # the parameter keeps the shrinkage uniform and independent of
        # gradient magnitude. Biases are left alone, as with L2.
        self.weight_decay = weight_decay
        self.m, self.v = {}, {}
        self.t = 0

    def step(self, model):
        self.t += 1
        # Fold the bias correction into a single scalar on lr instead of
        # correcting m and v separately -- algebraically identical, two fewer
        # full-size temporaries per parameter per step.
        lr_t = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for layer, pname, p in model.param_items():
            key = f"{id(layer)}.{pname}"
            g = layer.grads[pname].astype(p.dtype, copy=False)
            if key not in self.m:
                self.m[key] = np.zeros_like(p)
                self.v[key] = np.zeros_like(p)
            m, v = self.m[key], self.v[key]
            m += (1 - self.b1) * (g - m)            # in-place EMA
            v += (1 - self.b2) * (g * g - v)
            p -= lr_t * m / (np.sqrt(v) + self.eps)
            if self.weight_decay and pname == "W":
                p -= self.lr * self.weight_decay * p

    def end_epoch(self):
        self.lr *= self.lr_decay

    def describe(self):
        return {"type": "Adam", "lr": self.lr, "b1": self.b1, "b2": self.b2,
                "lr_decay": self.lr_decay, "weight_decay": self.weight_decay}

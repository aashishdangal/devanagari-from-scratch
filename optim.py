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

    def __init__(self, lr=0.1, lr_decay=1.0):
        self.lr = lr
        self.lr_decay = lr_decay   # multiplied into lr at the end of each epoch

    def step(self, model):
        for layer, pname, p in model.param_items():
            g = layer.grads.get(pname)
            if g is None or g is NotImplemented:
                raise RuntimeError(
                    f"{layer.name}.{pname} has no gradient -- is it still a TODO?")
            # In-place so we never reallocate a 1024x46 array 611 times an epoch.
            p -= self.lr * g.astype(p.dtype, copy=False)

    def end_epoch(self):
        self.lr *= self.lr_decay

    def describe(self):
        return {"type": "SGD", "lr": self.lr, "lr_decay": self.lr_decay}

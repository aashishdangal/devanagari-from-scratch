"""
Data augmentation, pure NumPy.

The CNN reaches 100.00% training accuracy, so it has memorized the training
set outright. Augmentation attacks that at the source: it makes the training
set effectively larger by showing a slightly different version of each image
every epoch, so there is less to memorize.

Everything here operates on NORMALIZED images (x/255 - pixel_mean), which
means the background is the constant -pixel_mean rather than 0. That value is
what we pad with when a warp pulls in pixels from outside the frame; padding
with 0 would paint a grey border the model has never seen.

Two transforms:

  random_affine  rotation, scale, shift, shear -- the rigid-ish variation you
                 get from different writers and different paper placement
  elastic        smooth random displacement fields -- the non-rigid variation
                 you get from a hand wobbling

Both use INVERSE mapping: for each OUTPUT pixel, work out where it came from
in the input and sample there. Mapping forwards instead would scatter input
pixels into the output and leave unfilled holes wherever the transform
expands.
"""

import numpy as np

IMG = 32


def _bilinear_sample(X, sy, sx, fill):
    """Sample X at fractional coordinates (sy, sx), bilinearly.

    X      (N, H, W)
    sy, sx (N, H, W) source coordinates, in input pixel units
    fill   value used wherever the source lands outside the image

    Bilinear rather than nearest-neighbour because the strokes are only a few
    pixels wide: nearest-neighbour rotation visibly breaks a stroke into
    stair-steps, which is an artifact the model would then have to learn
    around. The dataset's own strokes are smooth and anti-aliased.
    """
    N, H, W = X.shape
    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    y1, x1 = y0 + 1, x0 + 1
    wy = (sy - y0).astype(np.float32)
    wx = (sx - x0).astype(np.float32)

    # Anything whose 2x2 neighbourhood is not fully inside gets `fill`.
    valid = (y0 >= 0) & (x0 >= 0) & (y1 < H) & (x1 < W)
    y0c, y1c = np.clip(y0, 0, H - 1), np.clip(y1, 0, H - 1)
    x0c, x1c = np.clip(x0, 0, W - 1), np.clip(x1, 0, W - 1)

    n = np.arange(N)[:, None, None]
    Ia = X[n, y0c, x0c]
    Ib = X[n, y0c, x1c]
    Ic = X[n, y1c, x0c]
    Id = X[n, y1c, x1c]

    top = Ia * (1 - wx) + Ib * wx
    bot = Ic * (1 - wx) + Id * wx
    out = top * (1 - wy) + bot * wy
    return np.where(valid, out, fill).astype(np.float32)


def random_affine(X, rng, fill, max_rot=10.0, max_scale=0.12,
                  max_shift=2.0, max_shear=0.10):
    """Random rotation / scale / shift / shear, one sample per image.

    X: (N, 1024) or (N, 1, 32, 32) normalized. Returns the same shape.

    Ranges are deliberately small. Devanagari characters are distinguished by
    details as fine as one extra loop (dha vs da) or a single inner stroke
    (ba vs waw) -- the pairs stage 5 found the model confusing. Warp hard
    enough and you start turning one class into another, which teaches the
    model that the difference does not matter.
    """
    shape = X.shape
    N = shape[0]
    imgs = X.reshape(N, IMG, IMG)

    theta = np.deg2rad(rng.uniform(-max_rot, max_rot, N)).astype(np.float32)
    scale = (1.0 + rng.uniform(-max_scale, max_scale, N)).astype(np.float32)
    shear = rng.uniform(-max_shear, max_shear, N).astype(np.float32)
    tx = rng.uniform(-max_shift, max_shift, N).astype(np.float32)
    ty = rng.uniform(-max_shift, max_shift, N).astype(np.float32)

    c, s = np.cos(theta), np.sin(theta)
    # Inverse map, so divide by the scale rather than multiplying.
    inv = 1.0 / scale
    a00 = c * inv
    a01 = (s + shear * c) * inv
    a10 = -s * inv
    a11 = (c - shear * s) * inv

    centre = (IMG - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(IMG, dtype=np.float32),
                         np.arange(IMG, dtype=np.float32), indexing="ij")
    dy = (yy - centre)[None]           # (1, 32, 32)
    dx = (xx - centre)[None]

    r = lambda v: v[:, None, None]
    sy = r(a00) * dy + r(a01) * dx + centre + r(ty)
    sx = r(a10) * dy + r(a11) * dx + centre + r(tx)

    out = _bilinear_sample(imgs, sy, sx, fill)
    return out.reshape(shape)


def _gaussian_matrix(n, sigma):
    """K such that K @ D smooths D along its first axis.

    A separable Gaussian blur written as a matrix product. For 32x32 images
    this is one small matmul per axis -- no SciPy, no FFT, no loop.
    """
    i = np.arange(n, dtype=np.float32)
    K = np.exp(-((i[:, None] - i[None, :]) ** 2) / (2.0 * sigma * sigma))
    K /= K.sum(axis=1, keepdims=True)
    return K.astype(np.float32)


def elastic(X, rng, fill, alpha=1.5, sigma=4.0):
    """Elastic distortion: smooth random displacement fields.

    Draw independent N(0,1) noise per pixel for the y and x displacements,
    smooth both with a Gaussian of width `sigma`, scale by `alpha`, and sample
    the input at the displaced coordinates.

    sigma controls how LOCAL the warp is and alpha how STRONG. Small sigma
    with large alpha shreds the strokes; large sigma approaches a plain
    translation.

    alpha=1.5 was chosen by LOOKING at the output (figures/augment_sweep.png),
    not by copying a number from an MNIST tutorial. The usual alpha=6-8 is
    quoted for fields that are not re-normalized after smoothing; because we
    divide by the field's own std, alpha here is directly "displacement
    standard deviation in pixels", and 6 px on a 32 px image tears the strokes
    apart into shapes no writer would produce. At 1.5 the character stays
    legible and merely wobbles.

    Worth knowing: a summary statistic like mean|augmented - original| is
    useless for judging this. The strokes are 3-4 px wide on a mostly-empty
    canvas, so ANY displacement changes a large fraction of the ink pixels.
    The images told the truth; the number did not.
    """
    shape = X.shape
    N = shape[0]
    imgs = X.reshape(N, IMG, IMG)
    K = _gaussian_matrix(IMG, sigma)

    def field():
        d = rng.standard_normal((N, IMG, IMG)).astype(np.float32)
        d = K @ d @ K.T                 # smooth both axes
        # Re-normalize: smoothing shrinks the standard deviation a lot, and
        # without this `alpha` would mean something different for every sigma.
        sd = d.std(axis=(1, 2), keepdims=True)
        return np.divide(d, sd, out=np.zeros_like(d), where=sd > 1e-8) * alpha

    yy, xx = np.meshgrid(np.arange(IMG, dtype=np.float32),
                         np.arange(IMG, dtype=np.float32), indexing="ij")
    sy = yy[None] + field()
    sx = xx[None] + field()
    return _bilinear_sample(imgs, sy, sx, fill).reshape(shape)


def make_augmenter(pixel_mean, affine=True, elastic_p=0.3, seed=0, **kw):
    """Return f(X, rng) -> augmented X. Background value comes from the
    normalization contract, so warps pad with real background, not grey."""
    fill = np.float32(-pixel_mean)

    def f(X, rng):
        out = X
        if affine:
            out = random_affine(out, rng, fill, **kw)
        if elastic_p > 0 and rng.random() < elastic_p:
            out = elastic(out, rng, fill)
        return out
    return f

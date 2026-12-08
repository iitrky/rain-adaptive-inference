"""Cluttered-Digits testbed (CD-24) with corruption suite (CD-24-C) and OOD sets.

Base glyphs: the 1,797 8x8 handwritten digits bundled with scikit-learn.
Base-image identities are split disjointly across the backbone-train (A),
policy-train (B), calibration (C) and test (D) partitions, so no glyph seen in
training is ever rendered into C or D.
"""
import numpy as np
from scipy import ndimage
from sklearn.datasets import load_digits

S = 24  # canvas size
SEEN = ["gauss_noise", "gauss_blur"]               # used in training augmentation
UNSEEN = ["contrast", "occlusion", "impulse", "pixelate"]  # never seen in training
CORRUPTIONS = SEEN + UNSEEN


def base_splits(seed):
    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)
    y = d.target.astype(np.int64)
    rng = np.random.default_rng(1000 + seed)
    idx = rng.permutation(len(y))
    n = len(y)
    cut = [0, int(.5 * n), int(.7 * n), int(.8 * n), n]
    return {k: (X[idx[cut[i]:cut[i + 1]]], y[idx[cut[i]:cut[i + 1]]])
            for i, k in enumerate("ABCD")}


def _place(canvas, patch, r, c, alpha=1.0):
    h, w = patch.shape
    canvas[r:r + h, c:c + w] = np.maximum(canvas[r:r + h, c:c + w], alpha * patch)


def render(Xb, yb, n, rng):
    """returns images (n,24,24,1), labels, foreground boxes (n,4)"""
    imgs = np.zeros((n, S, S), np.float32)
    lab = np.zeros(n, np.int64)
    box = np.zeros((n, 4), np.int64)
    for i in range(n):
        j = rng.integers(len(yb))
        g = Xb[j]
        z = rng.uniform(1.25, 1.75)
        g = ndimage.zoom(g, z, order=1)
        g = ndimage.rotate(g, rng.uniform(-15, 15), reshape=False, order=1)
        g = np.clip(g, 0, 1)
        h, w = g.shape
        canvas = np.zeros((S, S), np.float32)
        for _ in range(rng.integers(2, 5)):  # clutter fragments from other glyphs
            f = Xb[rng.integers(len(yb))]
            a, b = rng.integers(0, 5, 2)
            frag = ndimage.zoom(f[a:a + 4, b:b + 4], rng.uniform(1.0, 1.5), order=1)
            fr, fc = rng.integers(0, S - frag.shape[0]), rng.integers(0, S - frag.shape[1])
            _place(canvas, np.clip(frag, 0, 1), fr, fc, rng.uniform(.4, .9))
        r, c = rng.integers(0, S - h + 1), rng.integers(0, S - w + 1)
        _place(canvas, g, r, c)
        canvas += rng.normal(0, .03, canvas.shape)
        imgs[i] = np.clip(canvas, 0, 1)
        lab[i] = yb[j]
        box[i] = (r, c, r + h, c + w)
    return imgs[..., None], lab, box


def corrupt(x, kind, sev, rng):
    """x (n,24,24,1) in [0,1]; sev in 1..5"""
    x = x[..., 0].copy()
    n = len(x)
    if kind == "gauss_noise":
        x = x + rng.normal(0, [.08, .16, .26, .38, .52][sev - 1], x.shape)
    elif kind == "gauss_blur":
        s = [.5, .8, 1.1, 1.5, 2.0][sev - 1]
        x = np.stack([ndimage.gaussian_filter(im, s) for im in x])
    elif kind == "contrast":
        c = [.6, .45, .3, .2, .12][sev - 1]
        m = x.mean((1, 2), keepdims=True)
        x = (x - m) * c + m
    elif kind == "occlusion":
        k = [4, 6, 8, 10, 12][sev - 1]
        for i in range(n):
            r, c = rng.integers(0, S - k, 2)
            x[i, r:r + k, c:c + k] = rng.uniform(.3, .7)
    elif kind == "impulse":
        p = [.03, .06, .1, .15, .22][sev - 1]
        m = rng.random(x.shape)
        x = np.where(m < p / 2, 0, np.where(m > 1 - p / 2, 1, x))
    elif kind == "pixelate":
        f = [1.5, 2, 3, 4, 6][sev - 1]
        lo = int(round(S / f))
        x = np.stack([ndimage.zoom(ndimage.zoom(im, lo / S, order=1), S / lo, order=0)[:S, :S]
                      for im in x])
    return np.clip(x, 0, 1).astype(np.float32)[..., None]


def augment(x, rng, p=0.5):
    """training-time degradation: only SEEN corruption types, random severity"""
    out = x.copy()
    for i in range(len(x)):
        if rng.random() < p:
            k = SEEN[rng.integers(2)]
            out[i:i + 1] = corrupt(x[i:i + 1], k, int(rng.integers(1, 6)), rng)
    return out


def ood_sets(n, rng):
    """far-OOD: random geometric shapes; near-OOD: clutter only (no digit)"""
    shapes = np.zeros((n, S, S), np.float32)
    yy, xx = np.mgrid[:S, :S]
    for i in range(n):
        for _ in range(rng.integers(1, 4)):
            t = rng.integers(3)
            cy, cx, rad = rng.uniform(4, 20), rng.uniform(4, 20), rng.uniform(2, 7)
            if t == 0:
                m = (yy - cy) ** 2 + (xx - cx) ** 2 < rad ** 2
            elif t == 1:
                m = (abs(yy - cy) < rad) & (abs(xx - cx) < rad * rng.uniform(.3, 1))
            else:
                m = abs((yy - cy) * np.cos(rad) - (xx - cx) * np.sin(rad)) < 1
            shapes[i][m] = rng.uniform(.5, 1)
    shapes = np.clip(shapes + rng.normal(0, .03, shapes.shape), 0, 1)
    return shapes[..., None].astype(np.float32)


def clutter_only(Xb, n, rng):
    imgs = np.zeros((n, S, S), np.float32)
    for i in range(n):
        for _ in range(rng.integers(3, 7)):
            f = Xb[rng.integers(len(Xb))]
            a, b = rng.integers(0, 5, 2)
            frag = np.clip(ndimage.zoom(f[a:a + 4, b:b + 4], rng.uniform(1.0, 1.5), order=1), 0, 1)
            fr, fc = rng.integers(0, S - frag.shape[0]), rng.integers(0, S - frag.shape[1])
            _place(imgs[i], frag, fr, fc, rng.uniform(.4, .9))
        imgs[i] = np.clip(imgs[i] + rng.normal(0, .03, (S, S)), 0, 1)
    return imgs[..., None]


def build(seed, nA=12000, nB=6000, nC=3000, nD=2000, nO=1000):
    rng = np.random.default_rng(seed)
    sp = base_splits(seed)
    out = {}
    for k, n in zip("ABCD", [nA, nB, nC, nD]):
        out[k] = render(*sp[k], n, rng)
    # B and C use the same augmentation distribution as training (exchangeable with
    # each other); D is evaluated clean and under every corruption x severity.
    xB = augment(out["B"][0], rng)
    out["B"] = (xB,) + out["B"][1:]
    xC = augment(out["C"][0], rng)
    out["C"] = (xC,) + out["C"][1:]
    xD = out["D"][0]
    out["D_corr"] = {(c, s): corrupt(xD, c, s, rng) for c in CORRUPTIONS for s in range(1, 6)}
    out["D_aug"] = augment(xD, rng)  # same distribution as C: used to check the risk guarantee
    out["OOD_shapes"] = ood_sets(nO, rng)
    out["OOD_clutter"] = clutter_only(sp["D"][0], nO, rng)
    return out


# ---------------------------------------------------------------- procedural degradation generator (v2)
# Families used ONLY for the policy split (B), the calibration split (C) and the exchangeable test copy.
# None of them is one of the four held-out test corruptions (contrast scaling, occlusion patch,
# impulse noise, pixelation): no global contrast scaling, no constant patches, no salt-and-pepper,
# no spatial down/up-sampling.
PROC_FAMILIES = ["kernel", "noise2", "warp", "quant", "illum"]


def _proc_one(im, fam, rng):
    z = im.copy()
    if fam == "kernel":       # random linear filter: anisotropic blur, motion or sharpening
        k = rng.integers(3, 6) | 1
        if rng.random() < 0.3:
            K = -rng.uniform(0, .3) * np.ones((3, 3)); K[1, 1] = 1 + (-K.sum() + K[1, 1])
        else:
            K = rng.random((k, k)) ** rng.uniform(1, 4)
            if rng.random() < 0.5:  # motion-like line kernel
                K = np.zeros((k, k)); K[k // 2] = 1; K = ndimage.rotate(K, rng.uniform(0, 180), reshape=False, order=1)
            K = K / max(K.sum(), 1e-6)
        z = ndimage.convolve(z, K, mode="nearest")
    elif fam == "noise2":     # non-Gaussian noise processes: uniform, speckle, Poisson-like
        t = rng.integers(3)
        s = rng.uniform(.1, .6)
        if t == 0:
            z = z + rng.uniform(-s, s, z.shape)
        elif t == 1:
            z = z * (1 + rng.normal(0, s, z.shape))
        else:
            lam = rng.uniform(3, 30); z = rng.poisson(np.clip(z, 0, 1) * lam) / lam
    elif fam == "warp":       # smooth elastic displacement field
        a = rng.uniform(1, 4); sg = rng.uniform(1.5, 4)
        dy = ndimage.gaussian_filter(rng.normal(0, 1, z.shape), sg); dx = ndimage.gaussian_filter(rng.normal(0, 1, z.shape), sg)
        dy *= a / (np.abs(dy).max() + 1e-6); dx *= a / (np.abs(dx).max() + 1e-6)
        yy, xx = np.mgrid[:S, :S]
        z = ndimage.map_coordinates(z, [yy + dy, xx + dx], order=1, mode="nearest")
    elif fam == "quant":      # amplitude quantisation with optional dither
        L_ = rng.integers(2, 6)
        z = np.round((z + rng.uniform(-.5, .5, z.shape) / L_ * rng.integers(2)) * (L_ - 1)) / (L_ - 1)
    elif fam == "illum":      # smooth multiplicative illumination field plus offset (spatially varying)
        yy, xx = np.mgrid[:S, :S] / S
        f = 1 + rng.uniform(-.9, .9) * (np.cos(rng.uniform(0, 6.28)) * yy + np.sin(rng.uniform(0, 6.28)) * xx)
        f = f * np.exp(-rng.uniform(0, 3) * ((yy - rng.random()) ** 2 + (xx - rng.random()) ** 2))
        z = z * f + rng.uniform(-.2, .3)
    return np.clip(z, 0, 1)


def augment_v2(x, rng, p_clean=0.25, p_seen=0.25):
    """mixture for policy/calibration data. returns images and family ids:
    0 clean, 1 seen corruption (noise/blur), 2.. procedural families (1-2 composed operators)."""
    out = x.copy(); fam = np.zeros(len(x), np.int64)
    for i in range(len(x)):
        u = rng.random()
        if u < p_clean:
            continue
        if u < p_clean + p_seen:
            k = SEEN[rng.integers(2)]
            out[i:i + 1] = corrupt(x[i:i + 1], k, int(rng.integers(1, 6)), rng); fam[i] = 1
        else:
            f = int(rng.integers(len(PROC_FAMILIES)))
            z = _proc_one(x[i, ..., 0], PROC_FAMILIES[f], rng)
            if rng.random() < 0.3:
                z = _proc_one(z, PROC_FAMILIES[int(rng.integers(len(PROC_FAMILIES)))], rng)
            out[i, ..., 0] = z; fam[i] = 2 + f
    return out.astype(np.float32), fam


def build_v2_splits(seed, nB=6000, nC=3000):
    """fresh renders for B and C (same identity pools as v1) and an exchangeable copy of the clean D renders.
    Uses its own RNG so the v1 test sets returned by build(seed) are unchanged."""
    rng = np.random.default_rng(seed + 777)
    sp = base_splits(seed)
    xB, yB, _ = render(*sp["B"], nB, rng); xB, fB = augment_v2(xB, rng)
    xC, yC, _ = render(*sp["C"], nC, rng); xC, fC = augment_v2(xC, rng)
    return {"B": (xB, yB, fB), "C": (xC, yC, fC)}, rng

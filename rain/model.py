"""Supernet backbone, reliability cues/probe, gating policies, and exact MAC accounting."""
import numpy as np
from scipy import ndimage
from . import autograd as A

C = 24            # channels
L = 8             # residual blocks
TRUNK = 2         # blocks always executed before the policy decides
EXITS = (2, 4, 6, 8)
WFRAC = np.array([.25, .5, .75, 1.0], np.float32)
H = 12            # feature resolution
NPOL = L - TRUNK  # gated blocks
# nested channel masks: option k keeps the first round(WFRAC[k]*C) inner channels
WMASK = np.stack([(np.arange(C) < int(round(f * C))).astype(np.float32) for f in WFRAC])

MAC_STEM = H * H * 9 * 1 * C
MAC_BLOCK = 2 * H * H * 9 * C * C
MAC_HEAD = C * 10


def init_backbone(rng):
    he = lambda fan, shape, s=1.0: (rng.normal(0, np.sqrt(2 / fan), shape) * s).astype(np.float32)
    P = {"stem_W": he(9, (9, C)), "stem_b": np.zeros(C, np.float32)}
    for l in range(1, L + 1):
        P[f"W1_{l}"] = he(9 * C, (9 * C, C))
        P[f"b1_{l}"] = np.zeros(C, np.float32)
        P[f"W2_{l}"] = he(9 * C, (9 * C, C), 0.2)
        P[f"b2_{l}"] = np.zeros(C, np.float32)
    for e in EXITS:
        P[f"We_{e}"] = (rng.normal(0, 0.1, (C, 10))).astype(np.float32)
        P[f"be_{e}"] = np.zeros(10, np.float32)
    return P


def as_tensors(P, trainable):
    f = A.param if trainable else A.const
    return {k: f(v) for k, v in P.items()}


def stem(T, x):
    return A.relu(A.conv2d(x, T["stem_W"], T["stem_b"], stride=2))


def block(T, l, h, g=None, m=None, s=None):
    """h + g * s * F_l(h; width mask m).  g:(N,1,1,1) m:(N,1,1,C) s:(N,H,W,1) tensors or None"""
    u = A.relu(A.conv2d(h, T[f"W1_{l}"], T[f"b1_{l}"]))
    if m is not None:
        u = A.mul(u, m)
    r = A.conv2d(u, T[f"W2_{l}"], T[f"b2_{l}"])
    if m is not None:  # bias of a fully skipped width option is still applied; keep it masked by g/s
        pass
    if s is not None:
        r = A.mul(r, s)
    if g is not None:
        r = A.mul(r, g)
    return A.add(h, r)


def head(T, e, h):
    return A.linear(A.gap(h), T[f"We_{e}"], T[f"be_{e}"])


# ---------------------------------------------------------------- reliability cues
def _local_mean(z, k):
    return ndimage.uniform_filter(z, size=(1, k, k), mode="nearest")


def quality_cues(x):
    """Q(x): 4 hand-crafted, parameter-free quality maps at 12x12. x:(N,24,24,1)"""
    z = x[..., 0]
    sh = [np.roll(np.roll(z, i, 1), j, 2) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    med = np.median(np.stack(sh), 0)
    noise = _local_mean(np.abs(z - med), 4)
    gy, gx = np.gradient(z, axis=(1, 2))
    grad = _local_mean(np.sqrt(gx ** 2 + gy ** 2), 4)
    mu = _local_mean(z, 4)
    std = np.sqrt(np.maximum(_local_mean(z ** 2, 4) - mu ** 2, 0))
    q = np.stack([noise, grad, std, mu], -1)
    return q.reshape(len(z), H, 2, H, 2, 4).mean((2, 4)).astype(np.float32)


def trunk_and_cues(P, x, feat_stats):
    """Runs stem + trunk blocks (always executed) and returns h2 plus cue maps.
    U: per-position and global predictive entropy of the exit-2 head.
    D: per-position diagonal-Mahalanobis drift of h2 against clean training statistics."""
    T = as_tensors(P, False)
    h = stem(T, A.const(x))
    for l in range(1, TRUNK + 1):
        h = block(T, l, h)
    return cues_from_h2(P, x, h.d, feat_stats)


def cues_from_h2(P, x, h2, feat_stats):
    W, b = P[f"We_{TRUNK}"], P[f"be_{TRUNK}"]
    lp = h2 @ W + b
    pp = np.exp(lp - lp.max(-1, keepdims=True)); pp /= pp.sum(-1, keepdims=True)
    ent_p = -(pp * np.log(pp + 1e-9)).sum(-1) / np.log(10)
    lg = h2.mean((1, 2)) @ W + b
    pg = np.exp(lg - lg.max(-1, keepdims=True)); pg /= pg.sum(-1, keepdims=True)
    ent_g = -(pg * np.log(pg + 1e-9)).sum(-1) / np.log(10)
    maxp = pg.max(-1)
    mu, var = feat_stats
    drift = np.log1p(((h2 - mu) ** 2 / var).mean(-1))
    N = len(x)
    U = np.stack([ent_p, np.broadcast_to(ent_g[:, None, None], (N, H, H)),
                  np.broadcast_to(maxp[:, None, None], (N, H, H))], -1)
    cues = np.concatenate([quality_cues(x), U, drift[..., None]], -1).astype(np.float32)
    return h2.astype(np.float32), cues, pg.astype(np.float32)


CUE_GROUPS = {"Q": [0, 1, 2, 3], "U": [4, 5, 6], "D": [7]}
NCUE = 8
PH = 12  # probe hidden channels


# ---------------------------------------------------------------- policies
def init_policy(kind, rng, din):
    r = lambda *s: (rng.normal(0, 0.1, s)).astype(np.float32)
    Q = {}
    if kind in ("rain", "rain_reg", "rain_noprobe"):
        Q.update(pW1=(rng.normal(0, np.sqrt(2 / (9 * NCUE)), (9 * NCUE, PH))).astype(np.float32),
                 pb1=np.zeros(PH, np.float32),
                 pW2=(rng.normal(0, np.sqrt(2 / (9 * PH)), (9 * PH, PH))).astype(np.float32),
                 pb2=np.zeros(PH, np.float32),
                 cW=r(PH, 1), cb=np.zeros(1, np.float32),
                 rW=r(PH, 3 if kind != "rain_reg" else 1), rb=np.zeros(3 if kind != "rain_reg" else 1, np.float32))
    if kind == "feat":
        Q.update(cW=r(C, 1), cb=np.zeros(1, np.float32))
    Q.update(mW1=r(din, 32), mb1=np.zeros(32, np.float32), mW2=r(32, NPOL + 4 * NPOL),
             mb2=np.concatenate([np.full(NPOL, 2.0), np.tile([0, 0, 0, 2.0], NPOL)]).astype(np.float32),
             sa=np.ones(NPOL, np.float32), sb=np.full(NPOL, 2.0, np.float32))
    return Q


def policy_din(kind):
    return {"rain": 3, "rain_noprobe": 3, "rain_reg": 1, "conf": 2, "feat": C}[kind]


def policy_forward(kind, Qt, h2, cues, pg, use_spatial):
    """returns dict of tensors: depth logits (N,NPOL), width logits (N,NPOL,4),
    spatial demand logits (N,H,H,1) or None, reliability output."""
    N = h2.shape[0]
    out = {}
    if kind.startswith("rain"):
        z = A.relu(A.conv2d(A.const(cues), Qt["pW1"], Qt["pb1"]))
        z = A.relu(A.conv2d(z, Qt["pW2"], Qt["pb2"]))
        rel = A.linear(A.gap(z), Qt["rW"], Qt["rb"])
        out["rel"] = rel
        inp = A.softmax(rel) if kind != "rain_reg" else A.sigmoid(rel)
        if use_spatial:
            out["c"] = A.add(A.reshape(A.matmul(A.reshape(z, (N * H * H, PH)), Qt["cW"]), (N, H, H, 1)), Qt["cb"])
    elif kind == "conf":
        ent = -(pg * np.log(pg + 1e-9)).sum(-1) / np.log(10)
        inp = A.const(np.stack([pg.max(-1), ent], -1))
    elif kind == "feat":
        inp = A.const(h2.mean((1, 2)))
        if use_spatial:
            out["c"] = A.add(A.reshape(A.matmul(A.const(h2.reshape(N * H * H, C)), Qt["cW"]), (N, H, H, 1)), Qt["cb"])
    hdn = A.relu(A.linear(inp, Qt["mW1"], Qt["mb1"]))
    o = A.linear(hdn, Qt["mW2"], Qt["mb2"])
    out["depth"] = A.getitem(o, (slice(None), slice(0, NPOL)))
    out["width"] = A.reshape(A.getitem(o, (slice(None), slice(NPOL, None))), (N, NPOL, 4))
    out["inp"] = inp
    return out


# ---------------------------------------------------------------- exact MAC accounting
def dilate(mask):
    """3x3 dilation of a boolean (N,H,W) mask: positions needed by the first conv."""
    return ndimage.binary_dilation(mask, structure=np.ones((1, 3, 3), bool))


def block_macs(width_frac, smask=None):
    """MACs of one block for each sample. smask:(N,H,W) bool active output positions."""
    wc = np.rint(np.asarray(width_frac) * C)
    if smask is None:
        a = a1 = np.ones_like(wc, dtype=np.float64)
    else:
        a = smask.mean((1, 2))
        a1 = dilate(smask).mean((1, 2))
    return H * H * 9 * C * wc * a1 + H * H * 9 * wc * C * a


def probe_macs():
    return H * H * 9 * NCUE * PH + H * H * 9 * PH * PH + H * H * PH + PH * 3 + 24 * 24 * 30


def cue_macs():
    return H * H * C * 10 + H * H * C * 3  # per-position exit-2 head + drift

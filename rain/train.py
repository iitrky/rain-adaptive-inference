import time
import numpy as np
from . import autograd as A
from . import model as M
from .data import augment

BS = 128


def _cosine(lr, t, T):
    return lr * 0.5 * (1 + np.cos(np.pi * t / T))


def random_masks(n, rng, full_frac=0.5):
    """Per-sample random sub-network configurations for supernet training."""
    g = np.ones((n, M.L), np.float32)
    w = np.full((n, M.L), 3, np.int64)
    s = np.ones((n, M.L, M.H, M.H), np.float32)
    nf = int(n * full_frac)
    for i in range(nf, n):
        keep = rng.uniform(0.0, 1.0)
        g[i, M.TRUNK:] = rng.random(M.NPOL) < keep
        w[i, M.TRUNK:] = rng.integers(0, 4, M.NPOL)
        if rng.random() < 0.5:
            for l in range(M.TRUNK, M.L):
                field = np.kron(rng.random((4, 4)), np.ones((3, 3)))
                s[i, l] = field < rng.uniform(0.3, 1.0)
    return g, w, s


def forward_cfg(T, x, g, w, s, exits=True):
    """forward with constant per-sample masks (g:(N,L) w:(N,L) idx s:(N,L,H,H))."""
    N = len(x)
    h = M.stem(T, A.const(x))
    logits = {}
    for l in range(1, M.L + 1):
        gl = A.const(g[:, l - 1].reshape(N, 1, 1, 1))
        ml = A.const(M.WMASK[w[:, l - 1]].reshape(N, 1, 1, M.C))
        sl = A.const(s[:, l - 1][..., None])
        h = M.block(T, l, h, gl, ml, sl)
        if exits and l in M.EXITS:
            logits[l] = M.head(T, l, h)
    if not exits:
        logits[M.L] = M.head(T, M.L, h)
    return logits, h


def train_backbone(P, data, rng, epochs, supernet=True, lr=2e-3, log=print):
    x, y = data[0], data[1]
    T = M.as_tensors(P, True)
    keys = [k for k in T if supernet or not (k.startswith("We_") or k.startswith("be_")) or k.endswith(f"_{M.L}")]
    opt = A.Adam([T[k] for k in keys], lr=lr, wd=1e-4)
    nb = len(x) // BS
    total = epochs * nb
    step = 0
    for ep in range(epochs):
        t0 = time.time()
        xa = augment(x, rng)
        perm = rng.permutation(len(x))
        tl = 0
        for b in range(nb):
            idx = perm[b * BS:(b + 1) * BS]
            xb, yb = xa[idx], y[idx]
            if supernet:
                g, w, s = random_masks(len(idx), rng)
                lg, _ = forward_cfg(T, xb, g, w, s, exits=True)
                loss = A.cross_entropy(lg[M.L], yb)
                for e in M.EXITS[:-1]:
                    loss = A.add(loss, A.scale(A.cross_entropy(lg[e], yb), 0.5 / (len(M.EXITS) - 1)))
            else:
                n = len(idx)
                lg, _ = forward_cfg(T, xb, np.ones((n, M.L), np.float32), np.full((n, M.L), 3),
                                    np.ones((n, M.L, M.H, M.H), np.float32), exits=False)
                loss = A.cross_entropy(lg[M.L], yb)
            opt.zero()
            A.backward(loss)
            opt.step(_cosine(lr, step, total))
            step += 1
            tl += float(loss.d)
        log(f"  backbone ep{ep} loss {tl / nb:.3f} ({time.time() - t0:.0f}s)")
    return {k: T[k].d for k in T}


def eval_cfg(P, x, g, w, s, exits=True, bs=500):
    T = M.as_tensors(P, False)
    out = {}
    for i in range(0, len(x), bs):
        lg, _ = forward_cfg(T, x[i:i + bs], g[i:i + bs], w[i:i + bs], s[i:i + bs], exits=exits)
        for k, v in lg.items():
            out.setdefault(k, []).append(v.d)
    return {k: np.concatenate(v) for k, v in out.items()}


def full_cfg(n):
    return (np.ones((n, M.L), np.float32), np.full((n, M.L), 3, np.int64),
            np.ones((n, M.L, M.H, M.H), np.float32))


def minimal_cfg(n):
    g, w, s = full_cfg(n)
    g[:, M.TRUNK:] = 0
    return g, w, s


def feature_stats(P, x):
    T = M.as_tensors(P, False)
    h = M.stem(T, A.const(x))
    for l in range(1, M.TRUNK + 1):
        h = M.block(T, l, h)
    f = h.d.reshape(-1, M.C)
    return f.mean(0), f.var(0) + 1e-4


# ---------------------------------------------------------------- phase 2: policies
def precompute(P, x, stats, bs=500):
    hs, cs, ps = [], [], []
    for i in range(0, len(x), bs):
        h2, c, p = M.trunk_and_cues(P, x[i:i + bs], stats)
        hs.append(h2); cs.append(c); ps.append(p)
    return np.concatenate(hs), np.concatenate(cs), np.concatenate(ps)


def reliability_targets(P, x, y):
    n = len(x)
    full = eval_cfg(P, x, *full_cfg(n), exits=False)[M.L]
    mini = eval_cfg(P, x, *minimal_cfg(n), exits=False)[M.L]
    ok_full = full.argmax(1) == y
    ok_min = mini.argmax(1) == y
    cls = np.where(ok_min, 0, np.where(ok_full, 1, 2))
    z = mini - mini.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    r_reg = np.exp(lp[np.arange(n), y] / 0.5)  # exp(-CE/tau), tau=0.5 (outline's target)
    return cls, r_reg.astype(np.float32)


def run_blocks(T, h2, gate, width, spatial):
    """blocks TRUNK+1..L with tensors gate (N,NPOL) width-mask (N,NPOL,C) spatial list or None"""
    N = h2.shape[0]
    h = A.const(h2)
    for j, l in enumerate(range(M.TRUNK + 1, M.L + 1)):
        g = A.reshape(A.getitem(gate, (slice(None), j)), (N, 1, 1, 1)) if gate is not None else None
        m = A.reshape(A.getitem(width, (slice(None), j, slice(None))), (N, 1, 1, M.C)) if width is not None else None
        s = spatial[j] if spatial is not None else None
        h = M.block(T, l, h, g, m, s)
    return M.head(T, M.L, h)


def _logistic(rng, shape):
    u = rng.uniform(1e-6, 1 - 1e-6, shape).astype(np.float32)
    return np.log(u) - np.log(1 - u)


def gates_from_policy(out, rng, tau, hard, use_depth, use_width, use_spatial, Qt):
    N = out["depth"].shape[0]
    res = {}
    if use_depth:
        if hard:
            res["g"] = A.const((out["depth"].d > 0).astype(np.float32))
        else:
            res["g"] = A.sigmoid(A.scale(A.add(out["depth"], A.const(_logistic(rng, (N, M.NPOL)))), 1 / tau))
    else:
        res["g"] = A.const(np.ones((N, M.NPOL), np.float32))
    if use_width:
        if hard:
            pi = np.eye(4, dtype=np.float32)[out["width"].d.argmax(-1)]
            res["pi"] = A.const(pi)
        else:
            gum = -np.log(-np.log(rng.uniform(1e-6, 1 - 1e-6, (N, M.NPOL, 4)))).astype(np.float32)
            res["pi"] = A.softmax(A.scale(A.add(out["width"], A.const(gum)), 1 / tau))
    else:
        res["pi"] = A.const(np.tile(np.eye(4, dtype=np.float32)[3], (N, M.NPOL, 1)))
    res["wmask"] = A.reshape(A.matmul(A.reshape(res["pi"], (N * M.NPOL, 4)), A.const(M.WMASK)), (N, M.NPOL, M.C))
    res["s"] = None
    if use_spatial and "c" in out:
        res["s"] = []
        for j in range(M.NPOL):
            a = A.add(A.scale(out["c"], 1.0), A.const(np.zeros((1, 1, 1, 1), np.float32)))
            logit = A.add(A.mul(a, A.getitem(Qt["sa"], slice(j, j + 1))), A.getitem(Qt["sb"], slice(j, j + 1)))
            if hard:
                res["s"].append(A.const((logit.d > 0).astype(np.float32)))
            else:
                res["s"].append(A.sigmoid(A.scale(A.add(logit, A.const(_logistic(rng, logit.shape))), 1 / tau)))
    return res


def soft_cost(res):
    """expected fraction of gated-block MACs (differentiable)."""
    N = res["g"].shape[0]
    wbar = A.matmul(A.reshape(res["pi"], (N * M.NPOL, 4)), A.const(M.WFRAC[:, None]))
    wbar = A.reshape(wbar, (N, M.NPOL))
    c = A.mul(res["g"], wbar)
    if res["s"] is not None:
        abar = A.concat([A.reshape(A.mean(sj, axis=(1, 2, 3)), (N, 1)) for sj in res["s"]], -1)
        c = A.mul(c, abar)
    return A.mean(c)


def train_policy(kind, P, pre, y, cls, r_reg, rng, epochs=10, lam=1.0, use_depth=True,
                 use_width=True, use_spatial=True, cue_drop=(), lam_rel=0.3, lr=3e-3, log=print, fam=None, lam_vrex=0.0):
    h2, cues, pg = pre
    cues = cues.copy()
    for grp in cue_drop:
        cues[..., M.CUE_GROUPS[grp]] = 0.0
    Qnp = M.init_policy(kind, rng, M.policy_din(kind))
    Qt = M.as_tensors(Qnp, True)
    Tb = M.as_tensors(P, False)
    opt = A.Adam(list(Qt.values()), lr=lr)
    n = len(y)
    nb = n // BS
    total = epochs * nb
    step = 0
    for ep in range(epochs):
        tau = max(0.2, 1.0 * (0.2 / 1.0) ** (ep / max(epochs - 2, 1)))
        perm = rng.permutation(n)
        acc = 0; cst = 0
        for b in range(nb):
            idx = perm[b * BS:(b + 1) * BS]
            out = M.policy_forward(kind, Qt, h2[idx], cues[idx], pg[idx], use_spatial)
            res = gates_from_policy(out, rng, tau, False, use_depth, use_width, use_spatial, Qt)
            lg = run_blocks(Tb, h2[idx], res["g"], res["wmask"], res["s"])
            cost = soft_cost(res)
            loss = A.add(A.cross_entropy(lg, y[idx]), A.scale(cost, lam))
            gd = res["g"]
            ent = A.mean(A.add(A.mul(gd, A.log(gd)), A.mul(A.sub(A.const(np.ones_like(gd.d)), gd),
                                                              A.log(A.sub(A.const(np.ones_like(gd.d)), gd)))))
            loss = A.sub(loss, A.scale(ent, 0.01))
            if kind == "rain":
                loss = A.add(loss, A.scale(A.cross_entropy(out["rel"], cls[idx]), lam_rel))
                if lam_vrex > 0 and fam is not None:
                    # family-invariant regime learning: penalise the variance of the regime loss across
                    # degradation families present in the batch (risk-extrapolation style)
                    fb = fam[idx]; ces = []
                    for f in np.unique(fb):
                        wmask = (fb == f).astype(np.float32)
                        if wmask.sum() >= 4:
                            ces.append(A.reshape(A.cross_entropy(out["rel"], cls[idx], wmask), (1,)))
                    if len(ces) > 1:
                        cv = A.concat(ces, 0); mu = A.mean(cv)
                        dv = A.sub(cv, A.reshape(mu, (1,)))
                        loss = A.add(loss, A.scale(A.mean(A.mul(dv, dv)), lam_vrex))
            elif kind == "rain_reg":
                diff = A.sub(A.sigmoid(out["rel"]), A.const(r_reg[idx][:, None]))
                loss = A.add(loss, A.scale(A.mean(A.mul(diff, diff)), lam_rel * 4))
            opt.zero()
            A.backward(loss)
            opt.step(_cosine(lr, step, total))
            step += 1
            acc += (lg.d.argmax(1) == y[idx]).mean(); cst += float(cost.d)
        log(f"  policy[{kind}] ep{ep} tau {tau:.2f} acc {acc / nb:.3f} cost {cst / nb:.3f}")
    return {k: v.d for k, v in Qt.items()}, dict(use_depth=use_depth, use_width=use_width,
                                                   use_spatial=use_spatial, cue_drop=list(cue_drop))


def run_policy(kind, P, Q, flags, pre, bs=500):
    """hard (inference) execution: returns logits, per-sample MACs, depth count, mean width, rel probs, spatial masks"""
    h2, cues, pg = pre
    cues = cues.copy()
    for grp in flags["cue_drop"]:
        cues[..., M.CUE_GROUPS[grp]] = 0.0
    Qt = M.as_tensors(Q, False)
    Tb = M.as_tensors(P, False)
    rng = np.random.default_rng(0)
    L_, macs, depth, wmean, rel, smask = [], [], [], [], [], []
    for i in range(0, len(h2), bs):
        sl = slice(i, i + bs)
        out = M.policy_forward(kind, Qt, h2[sl], cues[sl], pg[sl], flags["use_spatial"])
        res = gates_from_policy(out, rng, 1.0, True, flags["use_depth"], flags["use_width"], flags["use_spatial"], Qt)
        lg = run_blocks(Tb, h2[sl], res["g"], res["wmask"], res["s"])
        L_.append(lg.d)
        g = res["g"].d
        wf = (res["pi"].d * M.WFRAC).sum(-1)
        n = len(g)
        mac = np.full(n, M.MAC_STEM + M.TRUNK * M.MAC_BLOCK + M.MAC_HEAD, np.float64)
        if kind.startswith("rain"):
            mac += M.probe_macs() + M.cue_macs()
        elif kind == "conf":
            mac += M.C * 10
        elif kind == "feat":
            mac += M.H * M.H * M.C
        sm_all = []
        for j in range(M.NPOL):
            sm = res["s"][j].d[..., 0] > 0.5 if res["s"] is not None else None
            mac += g[:, j] * M.block_macs(wf[:, j], sm)
            sm_all.append(np.ones((n, M.H, M.H), bool) if sm is None else sm)
        smask.append(np.stack(sm_all, 1))
        macs.append(mac)
        depth.append(M.TRUNK + g.sum(1))
        wmean.append((g * wf).sum(1) / np.maximum(g.sum(1), 1))
        if "rel" in out:
            r = out["rel"].d
            if kind == "rain_reg":
                rel.append(1 / (1 + np.exp(-r)))
            else:
                e = np.exp(r - r.max(1, keepdims=True)); rel.append(e / e.sum(1, keepdims=True))
    return dict(logits=np.concatenate(L_), macs=np.concatenate(macs), depth=np.concatenate(depth),
                width=np.concatenate(wmean), rel=np.concatenate(rel) if rel else None,
                smask=np.concatenate(smask))

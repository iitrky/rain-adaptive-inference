"""Batch-1 CPU latency with genuine skipping: skipped blocks are not run, narrow blocks use sliced
weights, and spatially gated blocks evaluate the matrix product only on active rows (gather/scatter).
Single thread. Usage: OMP_NUM_THREADS=1 python bench_latency.py SEED"""
import sys, os, time, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rain import data as D, model as M, train as TR

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
B = pickle.load(open(f"results/seed{seed}/backbones.pkl", "rb")); P, PST = B["P"], B["P_static"]
POL = pickle.load(open(f"results/seed{seed}/policies.pkl", "rb"))
d = D.build(seed)  # identical to run_seed.py, so cue statistics match the evaluated policies
stats = TR.feature_stats(P, d["A"][0][:3000])


def im2col1(x, k=3, s=1, p=1):
    xp = np.pad(x, ((p, p), (p, p), (0, 0)))
    H, W, C = x.shape; Ho = (H + 2 * p - k) // s + 1; Wo = (W + 2 * p - k) // s + 1
    sh, sw, sc = xp.strides
    v = np.lib.stride_tricks.as_strided(xp, (Ho, Wo, k, k, C), (sh * s, sw * s, sh, sw, sc))
    return v.reshape(Ho * Wo, k * k * C)


def block1(Pp, l, h, wc=M.C, smask=None):
    W1 = Pp[f"W1_{l}"][:, :wc]; b1 = Pp[f"b1_{l}"][:wc]
    W2 = Pp[f"W2_{l}"].reshape(9, M.C, M.C)[:, :wc, :].reshape(9 * wc, M.C); b2 = Pp[f"b2_{l}"]
    if smask is None:
        u = np.maximum(im2col1(h) @ W1 + b1, 0).reshape(M.H, M.H, wc)
        return h + (im2col1(u) @ W2 + b2).reshape(M.H, M.W if hasattr(M, "W") else M.H, M.C)
    need = M.dilate(smask[None])[0].ravel(); act = smask.ravel()
    u = np.zeros((M.H * M.H, wc), np.float32)
    u[need] = np.maximum(im2col1(h)[need] @ W1 + b1, 0)
    r = np.zeros((M.H * M.H, M.C), np.float32)
    r[act] = im2col1(u.reshape(M.H, M.H, wc))[act] @ W2 + b2
    return h + r.reshape(M.H, M.H, M.C)


def stem1(Pp, x):
    return np.maximum(im2col1(x, s=2) @ Pp["stem_W"] + Pp["stem_b"], 0).reshape(M.H, M.H, M.C)


def head1(Pp, e, h):
    return h.mean((0, 1)) @ Pp[f"We_{e}"] + Pp[f"be_{e}"]


def run_static(Pp, x):
    h = stem1(Pp, x)
    for l in range(1, M.L + 1):
        h = block1(Pp, l, h)
    return head1(Pp, M.L, h)


def run_early(x, th=0.9):
    h = stem1(P, x)
    for l in range(1, M.L + 1):
        h = block1(P, l, h)
        if l in M.EXITS:
            z = head1(P, l, h); p = np.exp(z - z.max()); p /= p.sum()
            if p.max() >= th or l == M.L:
                return z


def run_policy1(name, x):
    kind, Q, fl = POL[name]
    h = stem1(P, x)
    for l in range(1, M.TRUNK + 1):
        h = block1(P, l, h)
    if kind.startswith("rain"):
        h2, cues, pg = M.cues_from_h2(P, x[None], h[None], stats)
    else:  # baselines need only h2 and exit-2 probabilities
        z = h.mean((0, 1)) @ P[f"We_{M.TRUNK}"] + P[f"be_{M.TRUNK}"]
        pg = np.exp(z - z.max()); pg = (pg / pg.sum())[None]; h2 = h[None]; cues = None
    Qt = M.as_tensors(Q, False)
    out = M.policy_forward(kind, Qt, h2, cues, pg, fl["use_spatial"])
    g = out["depth"].d[0] > 0 if fl["use_depth"] else np.ones(M.NPOL, bool)
    wi = out["width"].d[0].argmax(-1) if fl["use_width"] else np.full(M.NPOL, 3)
    for j, l in enumerate(range(M.TRUNK + 1, M.L + 1)):
        if not g[j]:
            continue
        sm = None
        if fl["use_spatial"] and "c" in out:
            sm = (out["c"].d[0, ..., 0] * Q["sa"][j] + Q["sb"][j]) > 0
        h = block1(P, l, h, int(round(M.WFRAC[wi[j]] * M.C)), sm)
    return head1(P, M.L, h)


def trunk1(x):
    h = stem1(P, x)
    for l in range(1, M.TRUNK + 1):
        h = block1(P, l, h)
    return h


def run_trunk_cues(x):
    h = trunk1(x)
    return M.cues_from_h2(P, x[None], h[None], stats)


def timeit(fn, X, rep=1):
    for x in X[:20]:
        fn(x)
    t = time.perf_counter()
    for x in X:
        fn(x)
    return (time.perf_counter() - t) / len(X) * 1e3


sets = {"clean": d["D"][0][:300], "noise@5": d["D_corr"][("gauss_noise", 5)][:300],
        "occlusion@5": d["D_corr"][("occlusion", 5)][:300]}
res = {}
for k, X in sets.items():
    res[k] = {"static_full": timeit(lambda x: run_static(PST, x), X),
              "earlyexit_th0.9": timeit(run_early, X),
              "cue_overhead": timeit(run_trunk_cues, X) - timeit(trunk1, X)}
    for n in ["rain_lam1.0", "conf_lam1.0", "feat_lam1.0"]:
        res[k][n] = timeit(lambda x: run_policy1(n, x), X)
    print(k, {a: round(b, 3) for a, b in res[k].items()}, flush=True)
json.dump(res, open(f"results/seed{seed}/latency.json", "w"), indent=1)

"""Latency scaling study: batch-1, single-thread CPU time of the static network versus RAIN-2 as the channel width C
grows. RAIN-2's per-input execution plans (depth gates, widths, spatial masks) and its probe are taken from the
trained seed-0 policy on real test inputs; the backbone weights at width C are random (latency does not depend on
weight values). Cue extraction and the probe are executed for real at every C.
Usage: OMP_NUM_THREADS=1 python bench_scaling.py"""
import sys, os, time, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rain import data as D, model as M, train as TR, autograd as A

seed = 0
B = pickle.load(open(f"results/seed{seed}/backbones.pkl", "rb")); P = B["P"]
kind, Q, fl = pickle.load(open(f"results_v2/seed{seed}/policies.pkl", "rb"))["rain2_lam1.0"]
d = D.build(seed); stats = TR.feature_stats(P, d["A"][0][:3000])
sets = {"clean": d["D"][0][:200], "unseen s5": np.concatenate([d["D_corr"][(c, 5)][:50] for c in ["contrast", "occlusion", "impulse", "pixelate"]])}

# real execution plans from the trained policy
plans = {}
Qt = M.as_tensors(Q, False)
for k, x in sets.items():
    h2, cues, pg = TR.precompute(P, x, stats)
    out = M.policy_forward(kind, Qt, h2, cues, pg, True)
    g = out["depth"].d > 0; wi = out["width"].d.argmax(-1)
    sm = np.stack([(out["c"].d[..., 0] * Q["sa"][j] + Q["sb"][j]) > 0 for j in range(M.NPOL)], 1)
    rel = np.exp(out["rel"].d - out["rel"].d.max(1, keepdims=True)); rel /= rel.sum(1, keepdims=True)
    plans[k] = [(g[i], wi[i], sm[i], rel[i, 2] >= 0.5) for i in range(len(x))]


def im2col1(x, k=3, s=1, p=1):
    xp = np.pad(x, ((p, p), (p, p), (0, 0))); H, W, C = x.shape; Ho = (H + 2 * p - k) // s + 1; Wo = (W + 2 * p - k) // s + 1
    sh, sw, sc = xp.strides
    return np.lib.stride_tricks.as_strided(xp, (Ho, Wo, k, k, C), (sh * s, sw * s, sh, sw, sc)).reshape(Ho * Wo, k * k * C)


def make_net(C, rng):
    N = {"stem_W": rng.normal(0, .1, (9, C)).astype(np.float32), "stem_b": np.zeros(C, np.float32)}
    for l in range(1, M.L + 1):
        N[f"W1_{l}"] = rng.normal(0, .02, (9 * C, C)).astype(np.float32); N[f"b1_{l}"] = np.zeros(C, np.float32)
        N[f"W2_{l}"] = rng.normal(0, .02, (9 * C, C)).astype(np.float32); N[f"b2_{l}"] = np.zeros(C, np.float32)
    N["We"] = rng.normal(0, .1, (C, 10)).astype(np.float32); N["be"] = np.zeros(10, np.float32)
    return N


def block1(N, l, h, C, wc=None, smask=None):
    wc = C if wc is None else wc
    W1 = N[f"W1_{l}"][:, :wc]; b1 = N[f"b1_{l}"][:wc]; W2 = N[f"W2_{l}"].reshape(9, C, C)[:, :wc, :].reshape(9 * wc, C)
    if smask is None:
        u = np.maximum(im2col1(h) @ W1 + b1, 0).reshape(M.H, M.H, wc)
        return h + (im2col1(u) @ W2 + N[f"b2_{l}"]).reshape(M.H, M.H, C)
    need = M.dilate(smask[None])[0].ravel(); act = smask.ravel()
    if not act.any():
        return h
    u = np.zeros((M.H * M.H, wc), np.float32); u[need] = np.maximum(im2col1(h)[need] @ W1 + b1, 0)
    r = np.zeros((M.H * M.H, C), np.float32); r[act] = im2col1(u.reshape(M.H, M.H, wc))[act] @ W2 + N[f"b2_{l}"]
    return h + r.reshape(M.H, M.H, C)


def run_static(N, C, x):
    h = np.maximum(im2col1(x, s=2) @ N["stem_W"] + N["stem_b"], 0).reshape(M.H, M.H, C)
    for l in range(1, M.L + 1):
        h = block1(N, l, h, C)
    return h.mean((0, 1)) @ N["We"] + N["be"]


def run_rain(N, C, x, plan, mu, var):
    g, wi, sm, abstain = plan
    h = np.maximum(im2col1(x, s=2) @ N["stem_W"] + N["stem_b"], 0).reshape(M.H, M.H, C)
    for l in range(1, M.TRUNK + 1):
        h = block1(N, l, h, C)
    # cue extraction (real, at width C) and probe (trained weights; its input has 8 channels at every C)
    lp = h @ N["We"] + N["be"]; pp = np.exp(lp - lp.max(-1, keepdims=True)); pp /= pp.sum(-1, keepdims=True)
    ent = -(pp * np.log(pp + 1e-9)).sum(-1); drift = np.log1p(((h - mu) ** 2 / var).mean(-1))
    qmap = M.quality_cues(x[None])[0]
    cues = np.concatenate([qmap, ent[..., None], np.repeat(ent.mean(), M.H * M.H).reshape(M.H, M.H, 1),
                           np.repeat(pp.max(), M.H * M.H).reshape(M.H, M.H, 1), drift[..., None]], -1).astype(np.float32)
    z = np.maximum(im2col1(cues) @ Q["pW1"] + Q["pb1"], 0).reshape(M.H, M.H, M.PH)
    z = np.maximum(im2col1(z) @ Q["pW2"] + Q["pb2"], 0)
    rl = z.mean(0) @ Q["rW"] + Q["rb"]; hid = np.maximum(np.exp(rl) / np.exp(rl).sum() @ Q["mW1"] + Q["mb1"], 0); _ = hid @ Q["mW2"]
    if abstain:
        return None
    for j, l in enumerate(range(M.TRUNK + 1, M.L + 1)):
        if g[j]:
            h = block1(N, l, h, C, int(round(M.WFRAC[wi[j]] * C)), sm[j])
    return h.mean((0, 1)) @ N["We"] + N["be"]


def t(fn, items):
    for it in items[:10]:
        fn(it)
    t0 = time.perf_counter()
    for it in items:
        fn(it)
    return (time.perf_counter() - t0) / len(items) * 1e3


res = {}
for C in [24, 64, 128, 256]:
    N = make_net(C, np.random.default_rng(C)); mu = np.zeros(C, np.float32); var = np.ones(C, np.float32)
    for k, x in sets.items():
        ts = t(lambda i: run_static(N, C, x[i]), list(range(len(x))))
        tr = t(lambda i: run_rain(N, C, x[i], plans[k][i], mu, var), list(range(len(x))))
        res[f"C{C}|{k}"] = {"static_ms": ts, "rain2_ms": tr, "speedup": ts / tr}
        print(f"C={C:4d} {k:10s} static {ts:7.3f} ms  RAIN-2 {tr:7.3f} ms  speed-up x{ts/tr:4.2f}", flush=True)
json.dump(res, open("results_v2/agg/latency_scaling.json", "w"), indent=1)

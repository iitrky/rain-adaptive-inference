"""v2 pipeline for one seed: reuses the seed's frozen supernet and the identical v1 test sets, builds new
policy/calibration splits with the procedural degradation generator, trains policies, evaluates.
Usage: python run_v2.py SEED"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rain import data as D, model as M, train as TR

seed = int(sys.argv[1])
OUT = f"results_v2/seed{seed}"; os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

t0 = time.time()
B = pickle.load(open(f"results/seed{seed}/backbones.pkl", "rb")); P, P_static = B["P"], B["P_static"]
d = D.build(seed)                       # identical v1 test sets (same RNG stream)
stats = TR.feature_stats(P, d["A"][0][:3000])
v2, rngP = D.build_v2_splits(seed)
xD = d["D"][0]; yD = d["D"][1]
xDaug, famDaug = D.augment_v2(xD, rngP)  # exchangeable with C (same generator mixture)
log("v2 splits", {k: np.bincount(v[2]).tolist() for k, v in v2.items()})

sets = {"clean": (xD, yD), "aug": (xDaug, yD), "cal": (v2["C"][0], v2["C"][1])}
for (c, s), x in d["D_corr"].items():
    if s in (1, 3, 5):
        sets[f"{c}@{s}"] = (x, yD)
sets["ood_shapes"] = (d["OOD_shapes"], None); sets["ood_clutter"] = (d["OOD_clutter"], None)
fams = {"cal": v2["C"][2], "aug": famDaug}
pre = {k: TR.precompute(P, v[0], stats) for k, v in sets.items()}
drift = {k: v[1][..., 7].mean((1, 2)) for k, v in pre.items()}
log("precomputed", f"{time.time()-t0:.0f}s")

CK = f"{OUT}/ckpt.pkl"
summary, per_sample, done = pickle.load(open(CK, "rb")) if os.path.exists(CK) else ({}, {}, {})
def save():
    pickle.dump((summary, per_sample, done), open(CK + ".tmp", "wb")); os.replace(CK + ".tmp", CK)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def ece(prob, y, nb=15):
    conf = prob.max(1); ok = prob.argmax(1) == y; bins = np.linspace(0, 1, nb + 1); e = 0
    for i in range(nb):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)
def record(name, k, logits, macs, extra=None):
    y = sets[k][1]; prob = softmax(logits)
    row = {"macs": float(macs.mean())}
    ps = {"maxp": prob.max(1).astype(np.float32), "macs": macs.astype(np.float32), "drift": drift[k].astype(np.float32)}
    if k in fams: ps["fam"] = fams[k]
    if y is not None:
        ok = prob.argmax(1) == y; row.update(acc=float(ok.mean()), ece=ece(prob, y)); ps["ok"] = ok
    for kk, vv in (extra or {}).items():
        if np.ndim(vv) == 0: row[kk] = float(vv)
        else: ps[kk] = np.asarray(vv, np.float32)
    summary.setdefault(name, {})[k] = row; per_sample.setdefault(name, {})[k] = ps

full_mac = M.MAC_STEM + M.L * M.MAC_BLOCK + M.MAC_HEAD
if "static_full_standalone" not in summary:
    for k, (x, _) in sets.items():
        n = len(x)
        record("static_full_standalone", k, TR.eval_cfg(P_static, x, *TR.full_cfg(n), exits=False)[M.L], np.full(n, full_mac))
        lgs = TR.eval_cfg(P, x, *TR.full_cfg(n), exits=True)
        for th in [0.8, 0.9]:
            chosen = np.zeros((n, 10)); mac = np.zeros(n); dn = np.zeros(n, bool)
            for e in M.EXITS:
                p = softmax(lgs[e]); take = (~dn) & ((p.max(1) >= th) | (e == M.L))
                chosen[take] = lgs[e][take]; mac[take] = M.MAC_STEM + e * M.MAC_BLOCK + M.MAC_HEAD * (M.EXITS.index(e) + 1); dn |= take
            record(f"earlyexit_th{th}", k, chosen, mac)
    save(); log("static/early-exit done", f"{time.time()-t0:.0f}s")

xB, yB, fB = v2["B"]
preB = TR.precompute(P, xB, stats)
cls, r_reg = TR.reliability_targets(P, xB, yB)
log("regime counts B (easy/rec/unrec):", np.bincount(cls, minlength=3).tolist(),
    "| unrec share by family:", [round(float((cls[fB == f] == 2).mean()), 3) for f in range(7)])
json.dump({"regime_counts": np.bincount(cls, minlength=3).tolist(),
           "unrec_by_family": [float((cls[fB == f] == 2).mean()) for f in range(7)],
           "drift_tertiles_B": np.quantile(preB[1][..., 7].mean((1, 2)), [1/3, 2/3]).tolist()},
          open(f"{OUT}/splitinfo.json", "w"))

variants = []
for lam in [0.5, 1.0, 2.0]:
    variants += [(f"rain2_lam{lam}", "rain", dict(lam=lam, lam_vrex=1.0)),
                 (f"conf_lam{lam}", "conf", dict(lam=lam)), (f"feat_lam{lam}", "feat", dict(lam=lam))]
variants += [("rain_novrex_lam1.0", "rain", dict(lam=1.0, lam_vrex=0.0)),
             ("rain2_nospatial_lam1.0", "rain", dict(lam=1.0, lam_vrex=1.0, use_spatial=False))]
for name, kind, kw in variants:
    if name in done: continue
    log("== policy", name)
    Q, flags = TR.train_policy(kind, P, preB, yB, cls, r_reg, np.random.default_rng(seed * 100 + len(done) + 50),
                               epochs=10, log=log, fam=fB, **kw)
    done[name] = (kind, Q, flags)
    for k in sets:
        r = TR.run_policy(kind, P, Q, flags, pre[k])
        extra = {"depth": r["depth"]}
        if r["rel"] is not None and r["rel"].shape[1] == 3:
            extra["p_easy"] = r["rel"][:, 0]; extra["p_unrec"] = r["rel"][:, 2]
        record(name, k, r["logits"], r["macs"], extra)
    save()
    log(f"   clean acc {summary[name]['clean']['acc']:.4f} MMAC {summary[name]['clean']['macs']/1e6:.2f} ({time.time()-t0:.0f}s)")

json.dump({"summary": summary, "full_mac": full_mac}, open(f"{OUT}/summary.json", "w"), indent=1)
pickle.dump(per_sample, open(f"{OUT}/per_sample.pkl", "wb"))
pickle.dump(done, open(f"{OUT}/policies.pkl", "wb"))
log("DONE", f"{time.time()-t0:.0f}s")

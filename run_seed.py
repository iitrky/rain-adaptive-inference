"""Full experiment pipeline for one seed. Usage: python run_seed.py SEED [EPOCHS]"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rain import data as D, model as M, train as TR

seed = int(sys.argv[1])
EP = int(sys.argv[2]) if len(sys.argv) > 2 else 20
OUT = f"results/seed{seed}"
os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log.txt", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n"); logf.flush()


t0 = time.time()
rng = np.random.default_rng(seed)
d = D.build(seed)
log("data built", {k: len(v[0]) for k, v in d.items() if k in "ABCD"})

# ---------------- backbones
if os.path.exists(f"{OUT}/backbones.pkl"):
    _B = pickle.load(open(f"{OUT}/backbones.pkl", "rb")); P, P_static = _B["P"], _B["P_static"]
    log("loaded saved backbones")
else:
    log("== standalone static backbone")
    P_static = TR.train_backbone(M.init_backbone(np.random.default_rng(seed + 50)), d["A"][:2], rng, EP,
                                 supernet=False, log=log)
    log("== supernet backbone")
    P = TR.train_backbone(M.init_backbone(np.random.default_rng(seed + 60)), d["A"][:2], rng, EP,
                          supernet=True, log=log)
    pickle.dump({"P": P, "P_static": P_static}, open(f"{OUT}/backbones.pkl", "wb"))
stats = TR.feature_stats(P, d["A"][0][:3000])

# ---------------- evaluation sets
sets = {"clean": (d["D"][0], d["D"][1]), "aug": (d["D_aug"], d["D"][1]), "cal": (d["C"][0], d["C"][1])}
for (c, s), x in d["D_corr"].items():
    if s in (1, 3, 5):
        sets[f"{c}@{s}"] = (x, d["D"][1])
sets["ood_shapes"] = (d["OOD_shapes"], None)
sets["ood_clutter"] = (d["OOD_clutter"], None)
boxes = d["D"][2]

pre = {k: TR.precompute(P, v[0], stats) for k, v in sets.items()}
log("precomputed cues", f"{time.time() - t0:.0f}s")


def ece(prob, y, nb=15):
    conf = prob.max(1); pred = prob.argmax(1); ok = pred == y
    bins = np.linspace(0, 1, nb + 1); e = 0
    for i in range(nb):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


summary = {}
per_sample = {}


def record(name, k, logits, macs, extra=None):
    y = sets[k][1]
    prob = softmax(logits)
    row = {"macs": float(macs.mean())}
    ps = {"maxp": prob.max(1).astype(np.float32), "macs": macs.astype(np.float32)}
    if y is not None:
        ok = prob.argmax(1) == y
        row.update(acc=float(ok.mean()), ece=ece(prob, y))
        ps["ok"] = ok
    if extra:
        for kk, vv in extra.items():
            if np.ndim(vv) == 0:
                row[kk] = float(vv)
            else:
                ps[kk] = np.asarray(vv, np.float32)
    summary.setdefault(name, {})[k] = row
    per_sample.setdefault(name, {})[k] = ps


CK = f"{OUT}/ckpt.pkl"
if os.path.exists(CK):
    summary, per_sample, policies_done = pickle.load(open(CK, "rb"))
    log("resumed checkpoint with", len(summary), "entries")
else:
    policies_done = {}
def save_ck():
    pickle.dump((summary, per_sample, policies_done), open(CK + ".tmp", "wb")); os.replace(CK + ".tmp", CK)
# ---------------- static models
full_mac = M.MAC_STEM + M.L * M.MAC_BLOCK + M.MAC_HEAD
STATIC_CFGS = [(8, 3), (8, 1), (6, 3), (5, 2), (4, 3), (4, 1), (3, 3), (2, 3)]
for k, (x, _) in (sets.items() if "static_full_standalone" not in summary else []):
    n = len(x)
    lg = TR.eval_cfg(P_static, x, *TR.full_cfg(n), exits=False)[M.L]
    record("static_full_standalone", k, lg, np.full(n, full_mac))
for dd, wi in (STATIC_CFGS if "static_d2_w1.0" not in summary else []):
    for k, (x, _) in sets.items():
        n = len(x)
        g, w, s = TR.full_cfg(n)
        g[:, dd:] = 0
        w[:, M.TRUNK:] = wi
        lg = TR.eval_cfg(P, x, g, w, s, exits=False)[M.L]
        mac = M.MAC_STEM + M.TRUNK * M.MAC_BLOCK + (dd - M.TRUNK) * M.block_macs(M.WFRAC[wi])[()] + M.MAC_HEAD
        record(f"static_d{dd}_w{M.WFRAC[wi]}", k, lg, np.full(n, mac))
log("static done", f"{time.time() - t0:.0f}s")

# ---------------- early exit (BranchyNet / MSDNet-style confidence thresholding)
DONE_EE = "earlyexit_th0.99" in summary
ee_logits = {} if DONE_EE else {k: TR.eval_cfg(P, x, *TR.full_cfg(len(x)), exits=True) for k, (x, _) in sets.items()}
for th in ([] if DONE_EE else [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]):
    for k in sets:
        lgs = ee_logits[k]
        n = len(sets[k][0])
        chosen = np.zeros((n, 10)); mac = np.zeros(n); done = np.zeros(n, bool); exit_at = np.zeros(n)
        for e in M.EXITS:
            p = softmax(lgs[e])
            take = (~done) & ((p.max(1) >= th) | (e == M.L))
            chosen[take] = lgs[e][take]
            mac[take] = M.MAC_STEM + e * M.MAC_BLOCK + M.MAC_HEAD * (M.EXITS.index(e) + 1)
            exit_at[take] = e
            done |= take
        record(f"earlyexit_th{th}", k, chosen, mac, {"depth": exit_at})
log("early exit done", f"{time.time() - t0:.0f}s"); save_ck()

# ---------------- policies
yB = d["B"][1]
preB = TR.precompute(P, d["B"][0], stats)
cls, r_reg = TR.reliability_targets(P, d["B"][0], yB)
log("reliability classes on B (easy/recoverable/unrecoverable):", np.bincount(cls, minlength=3).tolist())
PEP = 10
variants = []
for lam in [0.5, 1.0, 2.0, 4.0]:
    for kind in ["rain", "conf", "feat"]:
        variants.append((f"{kind}_lam{lam}", kind, dict(lam=lam)))
for lam in [1.0]:
    variants += [
        (f"rain_nospatial_lam{lam}", "rain", dict(lam=lam, use_spatial=False)),
        (f"rain_nowidth_lam{lam}", "rain", dict(lam=lam, use_width=False)),
        (f"rain_nodepth_lam{lam}", "rain", dict(lam=lam, use_depth=False)),
        (f"rain_noQ_lam{lam}", "rain", dict(lam=lam, cue_drop=("Q",))),
        (f"rain_noU_lam{lam}", "rain", dict(lam=lam, cue_drop=("U",))),
        (f"rain_noD_lam{lam}", "rain", dict(lam=lam, cue_drop=("D",))),
        (f"rainreg_lam{lam}", "rain_reg", dict(lam=lam)),
        (f"rain_noprobe_lam{lam}", "rain_noprobe", dict(lam=lam)),
    ]
policies = policies_done
for name, kind, kw in variants:
    if name in policies:
        continue
    log("== policy", name)
    Q, flags = TR.train_policy(kind, P, preB, yB, cls, r_reg, np.random.default_rng(seed * 100 + len(policies)),
                               epochs=PEP, log=log, **kw)
    policies[name] = (kind, Q, flags)
    for k in sets:
        r = TR.run_policy(kind, P, Q, flags, pre[k])
        extra = {"depth": r["depth"], "width": r["width"]}
        if r["rel"] is not None:
            if r["rel"].shape[1] == 3:
                extra["p_easy"] = r["rel"][:, 0]; extra["p_unrec"] = r["rel"][:, 2]
            else:
                extra["r_scalar"] = r["rel"][:, 0]
        if k == "clean":
            sm = r["smask"]  # (n,NPOL,H,H)
            fg = np.zeros((len(sm), M.H, M.H), bool)
            for i, (a, b, c2, d2) in enumerate(boxes):
                fg[i, a // 2:(c2 + 1) // 2, b // 2:(d2 + 1) // 2] = True
            act = sm.mean(1)
            extra["fg_area"] = float(fg.mean())
            extra["fg_compute_share"] = float((act * fg).sum() / max(act.sum(), 1e-9))
            if name.startswith("rain_lam1.0") or name.startswith("feat_lam1.0"):
                np.save(f"{OUT}/smask_{name}.npy", sm[:16])
                np.save(f"{OUT}/clean_imgs.npy", sets["clean"][0][:16])
        record(name, k, r["logits"], r["macs"], extra)
    log(f"   clean acc {summary[name]['clean']['acc']:.4f} MMAC {summary[name]['clean']['macs'] / 1e6:.2f}",
        f"({time.time() - t0:.0f}s)")
    save_ck()
pickle.dump(policies, open(f"{OUT}/policies.pkl", "wb"))

json.dump({"summary": summary, "full_mac": full_mac, "rel_class_counts": np.bincount(cls, minlength=3).tolist(),
           "elapsed_s": time.time() - t0}, open(f"{OUT}/summary.json", "w"), indent=1)
with open(f"{OUT}/per_sample.pkl", "wb") as f:
    pickle.dump(per_sample, f)
log("DONE", f"{time.time() - t0:.0f}s")

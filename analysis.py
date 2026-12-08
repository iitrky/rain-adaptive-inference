"""Aggregate results over seeds, run risk-controlled selection (Learn-then-Test, fixed-sequence
binomial tests), compute OOD AUROC, compute-response statistics, and draw all figures."""
import json, pickle, glob, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = sorted(int(p.split("seed")[-1]) for p in glob.glob("results/seed*") if os.path.exists(p + "/per_sample.pkl"))
OUT = "results/agg"; os.makedirs(OUT, exist_ok=True); os.makedirs("paper/figs", exist_ok=True)
SEEN = ["gauss_noise", "gauss_blur"]; UNSEEN = ["contrast", "occlusion", "impulse", "pixelate"]
CORR = SEEN + UNSEEN; SEVS = [1, 3, 5]
S = {s: json.load(open(f"results/seed{s}/summary.json")) for s in SEEDS}
PS = {s: pickle.load(open(f"results/seed{s}/per_sample.pkl", "rb")) for s in SEEDS}
FULL = S[SEEDS[0]]["full_mac"]
print("seeds", SEEDS, "full MMAC", FULL / 1e6)


def ms(vals):
    v = np.asarray(vals, float); return float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)


def corr_mean(summ, name, key, group):
    return np.mean([summ[name][f"{c}@{s}"][key] for c in group for s in SEVS])


def row(name):
    r = {}
    for key, fn in [("clean_acc", lambda s: S[s]["summary"][name]["clean"]["acc"]),
                    ("clean_mac", lambda s: S[s]["summary"][name]["clean"]["macs"] / FULL),
                    ("ece", lambda s: S[s]["summary"][name]["clean"]["ece"]),
                    ("seen_acc", lambda s: corr_mean(S[s]["summary"], name, "acc", SEEN)),
                    ("unseen_acc", lambda s: corr_mean(S[s]["summary"], name, "acc", UNSEEN)),
                    ("seen_mac", lambda s: corr_mean(S[s]["summary"], name, "macs", SEEN) / FULL),
                    ("unseen_mac", lambda s: corr_mean(S[s]["summary"], name, "macs", UNSEEN) / FULL),
                    ("ood_mac", lambda s: S[s]["summary"][name]["ood_shapes"]["macs"] / FULL)]:
        r[key] = ms([fn(s) for s in SEEDS])
    return r


names = list(S[SEEDS[0]]["summary"].keys())
table = {n: row(n) for n in names}
# compute response: ratio of per-sample MACs on corrupted vs clean, per corruption type at severity 5
resp = {}
for n in names:
    resp[n] = {c: ms([S[s]["summary"][n][f"{c}@5"]["macs"] / S[s]["summary"][n]["clean"]["macs"] for s in SEEDS])
               for c in CORR}

# ---------------- reliability-depth relation
rel_stats = {}
for n in names:
    if not n.startswith("rain_lam"):
        continue
    rs = []
    for s in SEEDS:
        d = PS[s][n]["clean"]
        if "p_easy" in d:
            rs.append(stats.spearmanr(d["p_easy"], d["macs"]).correlation)
    rel_stats[n] = ms(rs)
fgshare = {n: ms([S[s]["summary"][n]["clean"].get("fg_compute_share", np.nan) for s in SEEDS]) for n in names
           if "fg_compute_share" in S[SEEDS[0]]["summary"][n]["clean"]}
fgarea = ms([S[s]["summary"]["rain_lam1.0"]["clean"]["fg_area"] for s in SEEDS])


# ---------------- selective prediction with Learn-then-Test (fixed-sequence binomial tests)
def ltt_threshold(score, ok, alpha, delta, grid=np.linspace(0.0, 1.0, 101)):
    """Learn-then-Test with a FIXED (data-independent) grid and Bonferroni FWER control.
    H_j: R(lambda_j) > alpha is rejected when the binomial p-value <= delta/|grid|.
    Returns the smallest rejected threshold (largest coverage); inf if none is certified."""
    m = len(grid)
    rejected = []
    for lam in grid:
        sel = score >= lam
        n = int(sel.sum())
        if n == 0:
            continue
        err = int((~ok[sel]).sum())
        if stats.binom.cdf(err, n, alpha) <= delta / m:
            rejected.append(lam)
    return min(rejected) if rejected else np.inf


def kappa(d, use_rel):
    k = d["maxp"].astype(float).copy()
    if use_rel and "p_unrec" in d:
        k = k * (1 - d["p_unrec"])
        k[d["p_unrec"] >= 0.5] = -1.0  # early abstention after the trunk
    return k


def abst_macs(d, use_rel, trunk_mac):
    m = d["macs"].astype(float).copy()
    if use_rel and "p_unrec" in d:
        m[d["p_unrec"] >= 0.5] = trunk_mac
    return m


TRUNK_MAC = None


def selective_eval(name, use_rel, alpha=0.05, delta=0.1, trials=200):
    out = {"viol": [], "cov_ex": [], "risk_ex": [], "shift": {}}
    shift_sets = [f"{c}@{s}" for c in CORR for s in SEVS]
    for s in SEEDS:
        P = PS[s][name]
        trunk = S[s]["summary"]["static_d2_w1.0"]["clean"]["macs"]
        kc, oc = kappa(P["cal"], use_rel), P["cal"]["ok"]
        ka, oa = kappa(P["aug"], use_rel), P["aug"]["ok"]
        K = np.concatenate([kc, ka]); O = np.concatenate([oc, oa])
        rng = np.random.default_rng(s)
        for t in range(trials):
            idx = rng.permutation(len(K)); h = len(K) // 2
            lam = ltt_threshold(K[idx[:h]], O[idx[:h]], alpha, delta)
            te = idx[h:]; sel = K[te] >= lam
            cov = sel.mean(); risk = (~O[te][sel]).mean() if sel.any() else 0.0
            out["viol"].append(risk > alpha); out["cov_ex"].append(cov); out["risk_ex"].append(risk)
        lam = ltt_threshold(kc, oc, alpha, delta)
        for k in shift_sets + ["clean"]:
            d = P[k]; kk = kappa(d, use_rel); sel = kk >= lam
            m = abst_macs(d, use_rel, trunk)
            out["shift"].setdefault(k, []).append(
                (sel.mean(), (~d["ok"][sel]).mean() if sel.any() else 0.0, m.mean() / FULL))
        for k in ["ood_shapes", "ood_clutter"]:
            d = P[k]; kk = kappa(d, use_rel)
            out["shift"].setdefault(k, []).append(((kk >= lam).mean(), np.nan, abst_macs(d, use_rel, trunk).mean() / FULL))
    res = {"viol_rate": float(np.mean(out["viol"])), "cov_ex": ms(out["cov_ex"]), "risk_ex": ms(out["risk_ex"])}
    for k, v in out["shift"].items():
        v = np.array(v, float)
        res[k] = {"cov": ms(v[:, 0]), "risk": ms(v[:, 1]), "mac": ms(v[:, 2])}
    sh = [res[f"{c}@{s}"] for c in UNSEEN for s in SEVS]
    res["unseen_mean"] = {"cov": float(np.mean([x["cov"][0] for x in sh])), "risk": float(np.mean([x["risk"][0] for x in sh])),
                          "mac": float(np.mean([x["mac"][0] for x in sh]))}
    sh = [res[f"{c}@{s}"] for c in SEEN for s in SEVS]
    res["seen_mean"] = {"cov": float(np.mean([x["cov"][0] for x in sh])), "risk": float(np.mean([x["risk"][0] for x in sh])),
                        "mac": float(np.mean([x["mac"][0] for x in sh]))}
    return res


def auroc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; sc = np.r_[pos, neg]
    order = np.argsort(sc); r = np.empty(len(sc)); r[order] = np.arange(1, len(sc) + 1)
    return (r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def aurc(score, ok):
    o = np.argsort(-score); e = (~ok[o]).astype(float)
    return float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean())


sel_methods = {}
for lam in ["1.0"]:
    for nm, ur in [(f"rain_lam{lam}", True), (f"rain_lam{lam}", False), (f"conf_lam{lam}", False), (f"feat_lam{lam}", False)]:
        sel_methods[(nm, ur)] = selective_eval(nm, ur)
sel_methods[("static_full_standalone", False)] = selective_eval("static_full_standalone", False)
sel_methods[("earlyexit_th0.9", False)] = selective_eval("earlyexit_th0.9", False)

oodres = {}
for (nm, ur) in sel_methods:
    a1, a2, au = [], [], []
    for s in SEEDS:
        P = PS[s][nm]
        a1.append(auroc(kappa(P["clean"], ur), kappa(P["ood_shapes"], ur)))
        a2.append(auroc(kappa(P["clean"], ur), kappa(P["ood_clutter"], ur)))
        au.append(np.mean([aurc(kappa(P[f"{c}@{sv}"], ur), P[f"{c}@{sv}"]["ok"]) for c in CORR for sv in SEVS]))
    oodres[f"{nm}|{ur}"] = {"auroc_shapes": ms(a1), "auroc_clutter": ms(a2), "aurc_corr": ms(au)}

json.dump({"table": table, "resp": resp, "rel_depth_spearman": rel_stats, "fg_share": fgshare, "fg_area": fgarea,
           "selective": {f"{k[0]}|{k[1]}": v for k, v in sel_methods.items()}, "ood": oodres, "seeds": SEEDS,
           "full_mac": FULL},
          open(f"{OUT}/aggregate.json", "w"), indent=1)

# ---------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
# marker / hatch per family so the figures stay readable in greyscale and for colour-blind readers
MRK = {"rain": "o", "conf": "^", "feat": "D", "static": "s", "earlyexit": "v"}
HAT = {"rain": "", "conf": "///", "feat": "...", "static": "xx", "earlyexit": "\\\\"}
COL = {"rain": "#1f5aa6", "conf": "#c2571a", "feat": "#4d8f3a", "static": "#777777", "earlyexit": "#8a3ea0"}
LBL = {"rain": "RAIN (ours)", "conf": "Confidence-gated", "feat": "Feature-gated", "static": "Static sub-networks",
       "earlyexit": "Early exit (MSP)"}

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for j, (acc_key, mac_key, ttl) in enumerate([("clean_acc", "clean_mac", "Clean test set"),
                                               ("unseen_acc", "unseen_mac", "Unseen corruptions (mean)")]):
    ax = axs[j]
    for fam in ["static", "earlyexit", "conf", "feat", "rain"]:
        if fam == "static":
            ns = [n for n in names if n.startswith("static_d")]
        elif fam == "earlyexit":
            ns = [n for n in names if n.startswith("earlyexit")]
        else:
            ns = [f"{fam}_lam{l}" for l in ["0.5", "1.0", "2.0", "4.0"]]
        pts = sorted([(table[n][mac_key][0], table[n][acc_key][0], table[n][acc_key][1]) for n in ns])
        x, y, e = map(np.array, zip(*pts))
        if fam == "static":
            ax.scatter(x * 100, y * 100, s=12, c=COL[fam], marker="s", label=LBL[fam], zorder=2)
        else:
            ax.errorbar(x * 100, y * 100, yerr=e * 100, c=COL[fam], marker=MRK[fam], ms=3, lw=1, capsize=1.5, label=LBL[fam])
    sf = table["static_full_standalone"]
    ax.axhline(sf[acc_key][0] * 100, ls=":", c="k", lw=0.8)
    ax.set_xlabel("Executed MACs (% of full network)"); ax.set_ylabel("Top-1 accuracy (%)")
    ax.text(-0.16, 1.04, "(" + "ab"[j] + ")", transform=ax.transAxes, va="bottom", fontweight="bold")
axs[0].legend(frameon=False, fontsize=6.5, loc="lower right")
plt.tight_layout(); plt.savefig("paper/figs/pareto.pdf"); plt.close()

# compute response
fig, ax = plt.subplots(figsize=(3.5, 2.5))
fams = [("conf_lam1.0", "conf"), ("feat_lam1.0", "feat"), ("rain_lam1.0", "rain"), ("earlyexit_th0.9", "earlyexit")]
w = 0.2
for i, (n, fam) in enumerate(fams):
    v = [resp[n][c][0] for c in CORR]; e = [resp[n][c][1] for c in CORR]
    ax.bar(np.arange(len(CORR)) + (i - 1.5) * w, v, w, yerr=e, color=COL[fam], hatch=HAT[fam], edgecolor="white", linewidth=0, label=LBL[fam], capsize=1, error_kw={"lw": 0.6})
ax.axhline(1, c="k", lw=0.6)
ax.set_xticks(range(len(CORR))); ax.set_xticklabels(["noise*", "blur*", "contrast", "occlusion", "impulse", "pixelate"], rotation=25)
ax.set_ylabel("MACs(corrupted) / MACs(clean)"); ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(); plt.savefig("paper/figs/compute_response.pdf"); plt.close()

# reliability vs compute scatter (seed 0, mixed clean + corrupted)
s0 = SEEDS[0]; P = PS[s0]["rain_lam1.0"]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for k, c, lab, mk in [("clean", "#1f5aa6", "clean", "o"), ("gauss_noise@5", "#c2571a", "noise s5", "^"), ("occlusion@5", "#4d8f3a", "occlusion s5", "s")]:
    d = P[k]; ax.scatter(d["p_easy"][:600], d["macs"][:600] / FULL * 100, s=3, alpha=.4, c=c, marker=mk, label=lab)
ax.set_xlabel(r"predicted reliability $\pi_{\mathrm{easy}}(x)$"); ax.set_ylabel("executed MACs (%)"); ax.legend(frameon=False, fontsize=6, markerscale=3)
plt.tight_layout(); plt.savefig("paper/figs/rel_vs_compute.pdf"); plt.close()

# spatial masks
sm = np.load(f"results/seed{s0}/smask_rain_lam1.0.npy"); im = np.load(f"results/seed{s0}/clean_imgs.npy")
fig, axs = plt.subplots(2, 6, figsize=(7, 2.5))
for i in range(6):
    axs[0, i].imshow(im[i, ..., 0], cmap="gray"); axs[0, i].axis("off")
    axs[1, i].imshow(sm[i].mean(0), cmap="magma", vmin=0, vmax=1); axs[1, i].axis("off")
plt.tight_layout(); plt.savefig("paper/figs/spatial.pdf"); plt.close()

# risk-coverage curves on unseen corruptions (seed 0, severity 3)
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for nm, ur, fam, lab in [("rain_lam1.0", True, "rain", "RAIN score"), ("rain_lam1.0", False, "feat", "RAIN backbone, MSP"),
                         ("conf_lam1.0", False, "conf", "Confidence-gated, MSP"), ("static_full_standalone", False, "static", "Static full, MSP")]:
    ks, oks = [], []
    for c in UNSEEN:
        d = PS[s0][nm][f"{c}@3"]; ks.append(kappa(d, ur)); oks.append(d["ok"])
    k = np.concatenate(ks); o = np.concatenate(oks); idx = np.argsort(-k); e = (~o[idx]).astype(float)
    cov = np.arange(1, len(e) + 1) / len(e); risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    ax.plot(cov * 100, risk * 100, c=COL[fam], lw=1, label=lab, ls="--" if (nm == "rain_lam1.0" and not ur) else "-")
ax.set_xlabel("coverage (%)"); ax.set_ylabel("selective risk (%)"); ax.legend(frameon=False, fontsize=6); ax.set_ylim(0, None)
plt.tight_layout(); plt.savefig("paper/figs/risk_coverage.pdf"); plt.close()
print("analysis done")

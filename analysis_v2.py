"""v2 analysis: accuracy/compute, generalisation of early abstention to unseen degradations, and
global vs drift-stratified Learn-then-Test risk control under exchangeability and under shift."""
import json, pickle, glob, os
import numpy as np
from scipy import stats

SEEDS = sorted(int(p.split("seed")[-1]) for p in glob.glob("results_v2/seed*") if os.path.exists(p + "/per_sample.pkl"))
S = {s: json.load(open(f"results_v2/seed{s}/summary.json")) for s in SEEDS}
PS = {s: pickle.load(open(f"results_v2/seed{s}/per_sample.pkl", "rb")) for s in SEEDS}
SI = {s: json.load(open(f"results_v2/seed{s}/splitinfo.json")) for s in SEEDS}
V1 = {s: pickle.load(open(f"results/seed{s}/per_sample.pkl", "rb")) for s in SEEDS}
FULL = S[SEEDS[0]]["full_mac"]
SEEN = ["gauss_noise", "gauss_blur"]; UNSEEN = ["contrast", "occlusion", "impulse", "pixelate"]; CORR = SEEN + UNSEEN; SEVS = [1, 3, 5]
SHIFT = [f"{c}@{v}" for c in CORR for v in SEVS]
GRID = np.linspace(0, 1, 101)
ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def kappa(d, use_rel):
    k = d["maxp"].astype(float).copy()
    if use_rel and "p_unrec" in d:
        k = k * (1 - d["p_unrec"]); k[d["p_unrec"] >= 0.5] = -1.0
    return k


def ltt(score, ok, alpha, delta, m_total):
    rej = []
    for lam in GRID:
        sel = score >= lam; n = int(sel.sum())
        if n and stats.binom.cdf(int((~ok[sel]).sum()), n, alpha) <= delta / m_total:
            rej.append(lam)
    return min(rej) if rej else np.inf


def strata(drift, cuts):
    return np.digitize(drift, cuts)  # 0,1,2


def calibrate(d, use_rel, alpha, delta, mode, cuts):
    k, ok = kappa(d, use_rel), d["ok"]
    if mode == "global":
        return {"global": ltt(k, ok, alpha, delta, len(GRID))}
    g = strata(d["drift"], cuts); G = len(cuts) + 1
    return {j: ltt(k[g == j], ok[g == j], alpha, delta, G * len(GRID)) for j in range(G)}


def apply(d, use_rel, lam, cuts):
    k = kappa(d, use_rel)
    if "global" in lam:
        return k >= lam["global"]
    g = strata(d["drift"], cuts)
    return np.array([k[i] >= lam[g[i]] for i in range(len(k))])


def evaluate(name, use_rel, mode, alpha=0.05, delta=0.1, trials=200):
    res = {"viol_ex": [], "cov_ex": [], "viol_ex_strata": [], "shift": {}}
    for s in SEEDS:
        P = PS[s][name]; cuts = SI[s]["drift_tertiles_B"]
        pool = {f: np.concatenate([P["cal"][f], P["aug"][f]]) for f in ["maxp", "ok", "drift"] + (["p_unrec"] if "p_unrec" in P["cal"] else [])}
        rng = np.random.default_rng(s)
        for _ in range(trials):
            idx = rng.permutation(len(pool["ok"])); h = len(idx) // 2
            ca = {f: v[idx[:h]] for f, v in pool.items()}; te = {f: v[idx[h:]] for f, v in pool.items()}
            lam = calibrate(ca, use_rel, alpha, delta, mode, cuts); sel = apply(te, use_rel, lam, cuts)
            r = (~te["ok"][sel]).mean() if sel.any() else 0.0
            res["viol_ex"].append(r > alpha); res["cov_ex"].append(sel.mean())
            if mode == "strata":
                g = strata(te["drift"], cuts)
                res["viol_ex_strata"].append(any(((~te["ok"][sel & (g == j)]).mean() > alpha) for j in range(3) if (sel & (g == j)).any()))
        lam = calibrate(P["cal"], use_rel, alpha, delta, mode, cuts)
        for k in SHIFT + ["clean", "ood_shapes", "ood_clutter"]:
            d = P[k]; sel = apply(d, use_rel, lam, cuts)
            risk = float((~d["ok"][sel]).mean()) if ("ok" in d and sel.any()) else (0.0 if "ok" in d else np.nan)
            res["shift"].setdefault(k, []).append((float(sel.mean()), risk))
    out = {"viol_ex": float(np.mean(res["viol_ex"])), "cov_ex": ms(res["cov_ex"])}
    if res["viol_ex_strata"]:
        out["viol_ex_any_stratum"] = float(np.mean(res["viol_ex_strata"]))
    per = {k: np.array(v) for k, v in res["shift"].items()}
    out["per_set"] = {k: {"cov": ms(v[:, 0]), "risk": ms(v[:, 1])} for k, v in per.items()}
    for grp, ks in [("seen", [f"{c}@{v}" for c in SEEN for v in SEVS]), ("unseen", [f"{c}@{v}" for c in UNSEEN for v in SEVS])]:
        risks = np.array([per[k][:, 1] for k in ks]); covs = np.array([per[k][:, 0] for k in ks])
        out[grp] = {"risk": float(risks.mean()), "cov": float(covs.mean()),
                    "shift_viol": float((risks > alpha).mean()),  # share of (set, seed) pairs whose risk exceeds alpha
                    "max_risk": float(risks.max())}
    out["shapes_cov"] = ms(per["ood_shapes"][:, 0]); out["clutter_cov"] = ms(per["ood_clutter"][:, 0])
    return out


def abstain_rates(name, src="v2"):
    PSx = PS if src == "v2" else V1
    r = {}
    for k in ["clean", "aug"] + SHIFT + ["ood_shapes", "ood_clutter"]:
        if k == "aug" and src == "v1":
            continue
        r[k] = ms([(PSx[s][name][k]["p_unrec"] >= 0.5).mean() for s in SEEDS])
    r["unseen_s5"] = ms([np.mean([(PSx[s][name][f"{c}@5"]["p_unrec"] >= 0.5).mean() for c in UNSEEN]) for s in SEEDS])
    r["unseen_all"] = ms([np.mean([(PSx[s][name][f"{c}@{v}"]["p_unrec"] >= 0.5).mean() for c in UNSEEN for v in SEVS]) for s in SEEDS])
    # quality of abstention: among inputs abstained after the trunk, how often would the full answer have been wrong?
    def prec(PSx, s, ks):
        a = np.concatenate([PSx[s][name][k]["p_unrec"] >= 0.5 for k in ks]); ok = np.concatenate([PSx[s][name][k]["ok"] for k in ks])
        return float((~ok[a]).mean()) if a.any() else np.nan
    r["abst_err_rate_unseen"] = ms([prec(PSx, s, [f"{c}@{v}" for c in UNSEEN for v in SEVS]) for s in SEEDS])
    return r


def corr_mean(s, n, key, grp):
    return np.mean([S[s]["summary"][n][f"{c}@{v}"][key] for c in grp for v in SEVS])


def table_row(n):
    g = lambda f: ms([f(s) for s in SEEDS])
    return {"clean_acc": g(lambda s: S[s]["summary"][n]["clean"]["acc"]), "clean_mac": g(lambda s: S[s]["summary"][n]["clean"]["macs"] / FULL),
            "ece": g(lambda s: S[s]["summary"][n]["clean"]["ece"]), "seen_acc": g(lambda s: corr_mean(s, n, "acc", SEEN)),
            "unseen_acc": g(lambda s: corr_mean(s, n, "acc", UNSEEN)), "unseen_mac": g(lambda s: corr_mean(s, n, "macs", UNSEEN) / FULL),
            "ood_mac": g(lambda s: S[s]["summary"][n]["ood_shapes"]["macs"] / FULL)}


if __name__ == "__main__":
    names = list(S[SEEDS[0]]["summary"].keys())
    out = {"seeds": SEEDS, "table": {n: table_row(n) for n in names}}
    out["abstain"] = {"rain2_lam1.0": abstain_rates("rain2_lam1.0"), "rain_novrex_lam1.0": abstain_rates("rain_novrex_lam1.0"),
                      "v1_rain_lam1.0": abstain_rates("rain_lam1.0", "v1")}
    out["selective"] = {}
    for alpha in [0.05, 0.10]:
        for n, ur in [("rain2_lam1.0", True), ("rain2_lam1.0", False), ("conf_lam1.0", False), ("feat_lam1.0", False),
                      ("earlyexit_th0.9", False), ("static_full_standalone", False)]:
            for mode in ["global", "strata"]:
                out["selective"][f"{alpha}|{n}|{ur}|{mode}"] = evaluate(n, ur, mode, alpha)
    os.makedirs("results_v2/agg", exist_ok=True)
    json.dump(out, open("results_v2/agg/aggregate_v2.json", "w"), indent=1, default=float)
    print("seeds", SEEDS)
    for n in ["static_full_standalone", "earlyexit_th0.8", "earlyexit_th0.9", "conf_lam1.0", "feat_lam1.0", "rain_novrex_lam1.0",
              "rain2_lam1.0", "rain2_lam0.5", "rain2_nospatial_lam1.0"]:
        if n in out["table"]:
            r = out["table"][n]
            print(f"{n:24s} clean {r['clean_acc'][0]*100:.1f} mac {r['clean_mac'][0]*100:.1f} unseen {r['unseen_acc'][0]*100:.1f} umac {r['unseen_mac'][0]*100:.1f} oodmac {r['ood_mac'][0]*100:.1f}")
    for k, v in out["abstain"].items():
        print("ABSTAIN", k, "unseen_s5", v["unseen_s5"], "unseen_all", v["unseen_all"], "shapes", v["ood_shapes"], "clean", v["clean"], "err|abst", v["abst_err_rate_unseen"])
    for k, v in out["selective"].items():
        print("SEL", k, "viol_ex", round(v["viol_ex"], 3), v.get("viol_ex_any_stratum"), "cov_ex", np.round(v["cov_ex"], 3),
              "| unseen risk", round(v["unseen"]["risk"], 3), "cov", round(v["unseen"]["cov"], 3), "shiftviol", round(v["unseen"]["shift_viol"], 3),
              "| seen risk", round(v["seen"]["risk"], 3), "shiftviol", round(v["seen"]["shift_viol"], 3), "| shapes", np.round(v["shapes_cov"], 3))

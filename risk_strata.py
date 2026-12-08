"""Sensitivity of stratified Learn-then-Test to the stratifying variable (Protocol P2).
Stratifiers (boundaries always fixed on the policy split B, never on calibration or test data):
  drift     : image-level drift D-bar, tertiles (the stratifier of the first P2 analysis)
  quality   : first principal component of the four image-level quality cues, tertiles
  joint     : drift halves x quality halves (4 strata)
Writes results_v2/agg/strata_sensitivity.json."""
import json, pickle, os
import numpy as np
from scipy import stats

SEEDS = [0, 1, 2]
UN = ["contrast", "occlusion", "impulse", "pixelate"]; SEEN = ["gauss_noise", "gauss_blur"]; SV = [1, 3, 5]
GRID = np.linspace(0, 1, 101); ALPHA, DELTA = 0.05, 0.1
PS = {s: pickle.load(open(f"results_v2/seed{s}/per_sample.pkl", "rb")) for s in SEEDS}
QS = {s: pickle.load(open(f"results_v2/seed{s}/quality.pkl", "rb")) for s in SEEDS}
PRE = {s: json.load(open(f"results_v2/seed{s}/splitinfo.json")) for s in SEEDS}


def kappa(d, use_rel):
    k = d["maxp"].astype(float).copy()
    if use_rel:
        k = k * (1 - d["p_unrec"]); k[d["p_unrec"] >= 0.5] = -1.0
    return k


def ltt(score, ok, m_total):
    rej = [lam for lam in GRID if (score >= lam).any() and
           stats.binom.cdf(int((~ok[score >= lam]).sum()), int((score >= lam).sum()), ALPHA) <= DELTA / m_total]
    return min(rej) if rej else np.inf


class Strat:
    def __init__(self, kind, s):
        self.kind = kind
        qB = QS[s]["B"]; self.mu, self.sd = qB.mean(0), qB.std(0) + 1e-9
        z = (qB - self.mu) / self.sd
        self.pc = np.linalg.svd(z - z.mean(0), full_matrices=False)[2][0]
        qscore = z @ self.pc
        self.qcuts = np.quantile(qscore, [1 / 3, 2 / 3]); self.qmed = np.median(qscore)
        self.dcuts = PRE[s]["drift_tertiles_B"]
        # drift median on B is the middle of the tertiles' span is not available; use mean of tertiles as split
        self.dmed = float(np.mean(self.dcuts))
        self.G = {"drift": 3, "quality": 3, "joint": 4, "none": 1}[kind]

    def __call__(self, drift, q):
        if self.kind == "none":
            return np.zeros(len(drift), int)
        if self.kind == "drift":
            return np.digitize(drift, self.dcuts)
        qs = ((q - self.mu) / self.sd) @ self.pc
        if self.kind == "quality":
            return np.digitize(qs, self.qcuts)
        return (drift > self.dmed).astype(int) * 2 + (qs > self.qmed).astype(int)


def evaluate(name, use_rel, kind, trials=200):
    viol, cov, shift = [], [], {}
    for s in SEEDS:
        P, Q = PS[s][name], QS[s]; st = Strat(kind, s)
        def grp(k): return st(P[k]["drift"], Q[k])
        K = np.concatenate([kappa(P["cal"], use_rel), kappa(P["aug"], use_rel)])
        O = np.concatenate([P["cal"]["ok"], P["aug"]["ok"]]); Gp = np.concatenate([grp("cal"), grp("aug")])
        rng = np.random.default_rng(s)
        for _ in range(trials):
            idx = rng.permutation(len(K)); h = len(K) // 2; a, b = idx[:h], idx[h:]
            lam = {g: ltt(K[a][Gp[a] == g], O[a][Gp[a] == g], st.G * len(GRID)) for g in range(st.G)}
            sel = K[b] >= np.array([lam[g] for g in Gp[b]])
            viol.append(((~O[b][sel]).mean() if sel.any() else 0) > ALPHA); cov.append(sel.mean())
        kc, oc, gc = kappa(P["cal"], use_rel), P["cal"]["ok"], grp("cal")
        lam = {g: ltt(kc[gc == g], oc[gc == g], st.G * len(GRID)) for g in range(st.G)}
        for k in [f"{c}@{v}" for c in SEEN + UN for v in SV] + ["ood_shapes"]:
            kk = kappa(P[k], use_rel); sel = kk >= np.array([lam[g] for g in grp(k)])
            r = float((~P[k]["ok"][sel]).mean()) if ("ok" in P[k] and sel.any()) else 0.0
            shift.setdefault(k, []).append((float(sel.mean()), r))
    un = np.array([shift[f"{c}@{v}"] for c in UN for v in SV])  # (12, seeds, 2)
    se = np.array([shift[f"{c}@{v}"] for c in SEEN for v in SV])
    return {"viol_ex": float(np.mean(viol)), "cov_ex": float(np.mean(cov)),
            "unseen_shift_viol": float((un[..., 1] > ALPHA).mean()), "unseen_risk": float(un[..., 1].mean()),
            "unseen_cov": float(un[..., 0].mean()), "seen_shift_viol": float((se[..., 1] > ALPHA).mean()),
            "shapes_cov": float(np.mean([x[0] for x in shift["ood_shapes"]]))}


if __name__ == "__main__":
    out = {}
    for name, ur, lab in [("static_full_standalone", False, "Static full"), ("conf_lam1.0", False, "Confidence-gated"),
                          ("feat_lam1.0", False, "Feature-gated"), ("rain2_lam1.0", True, "RAIN-2 kappa")]:
        for kind in ["none", "drift", "quality", "joint"]:
            r = evaluate(name, ur, kind); out[f"{lab}|{kind}"] = r
            print(f"{lab:17s} {kind:8s} viol_ex {r['viol_ex']*100:4.1f} cov_ex {r['cov_ex']*100:5.1f} | unseen viol {r['unseen_shift_viol']*100:4.0f} risk {r['unseen_risk']*100:5.1f} cov {r['unseen_cov']*100:5.1f} | seen viol {r['seen_shift_viol']*100:4.0f} | shapes {r['shapes_cov']*100:5.1f}", flush=True)
    os.makedirs("results_v2/agg", exist_ok=True)
    json.dump(out, open("results_v2/agg/strata_sensitivity.json", "w"), indent=1)

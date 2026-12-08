"""Writes paper/numbers.tex and paper/tables_auto.tex from results/ (run after analysis.py).
Also recomputes the alpha sweep for selective prediction -> results/agg/selective_alpha.json."""
import json, runpy, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rain import model as M

g = runpy.run_path("analysis.py")
A = json.load(open("results/agg/aggregate.json")); T = A["table"]
S, SEEDS, cm, UN, FULL = g["S"], g["SEEDS"], g["corr_mean"], g["UNSEEN"], g["FULL"]
METHODS = [("rain_lam1.0", True), ("rain_lam1.0", False), ("conf_lam1.0", False), ("feat_lam1.0", False),
           ("earlyexit_th0.9", False), ("static_full_standalone", False)]
SEL = {f"{a}|{n}|{u}": g["selective_eval"](n, u, alpha=a) for a in [0.02, 0.05, 0.10] for n, u in METHODS}
json.dump(SEL, open("results/agg/selective_alpha.json", "w"), indent=1, default=float)
LAT = json.load(open("results/seed1/latency.json"))

pm = lambda v, d=1: f"{v[0]*100:.{d}f}$\\pm${v[1]*100:.{d}f}"
p0 = lambda v, d=1: f"{v[0]*100:.{d}f}"


def paired(a, b, key):
    f = {"clean": lambda s, n: S[s]["summary"][n]["clean"]["acc"],
         "unseen": lambda s, n: cm(S[s]["summary"], n, "acc", UN)}[key]
    d = np.array([(f(s, a) - f(s, b)) * 100 for s in SEEDS]); return d.mean(), d.min(), d.max()


rows = [("Static full (standalone)", "static_full_standalone"), ("Supernet, full config.", "static_d8_w1.0"),
        ("Static sub-net (4 blocks)", "static_d4_w1.0"), ("Early exit, $t{=}0.5$", "earlyexit_th0.5"), ("Early exit, $t{=}0.8$", "earlyexit_th0.8"),
        ("Early exit, $t{=}0.9$", "earlyexit_th0.9"), ("Confidence-gated", "conf_lam1.0"), ("Feature-gated", "feat_lam1.0"),
        ("RAIN (ours)", "rain_lam1.0"), ("RAIN (ours), $\\beta{=}0.5$", "rain_lam0.5")]
L = []
for lab, n in rows:
    r = T[n]
    L.append(f"{lab} & {pm(r['clean_acc'])} & {p0(r['clean_mac'])} & {r['ece'][0]*100:.2f} & {pm(r['seen_acc'])} & {pm(r['unseen_acc'])} & {p0(r['unseen_mac'])}\\\\")
    if n in ("static_d4_w1.0", "earlyexit_th0.9"):
        L.append("\\midrule")
main = "\n".join(L)
abl = [("RAIN, full", "rain_lam1.0"), ("w/o spatial gating", "rain_nospatial_lam1.0"), ("w/o width gating", "rain_nowidth_lam1.0"),
       ("w/o depth gating", "rain_nodepth_lam1.0"), ("w/o quality cues $\\mathbf{Q}$", "rain_noQ_lam1.0"),
       ("w/o uncertainty cues $\\mathbf{U}$", "rain_noU_lam1.0"), ("w/o drift cue $\\mathbf{D}$", "rain_noD_lam1.0"),
       ("regression target $e^{-\\mathcal{L}/\\tau}$", "rainreg_lam1.0"), ("no regime supervision ($\\eta{=}0$)", "rain_noprobe_lam1.0")]
L = []
for lab, n in abl:
    r = T[n]
    if n == "rain_lam1.0":
        dc = du = "--"
    else:
        a = paired("rain_lam1.0", n, "clean"); b = paired("rain_lam1.0", n, "unseen")
        dc = f"{-a[0]:+.2f} [{-a[2]:+.1f},{-a[1]:+.1f}]"; du = f"{-b[0]:+.2f} [{-b[2]:+.1f},{-b[1]:+.1f}]"
    L.append(f"{lab} & {pm(r['clean_acc'])} & {p0(r['clean_mac'])} & {dc} & {pm(r['unseen_acc'])} & {du} & {A['fg_share'][n][0]*100:.0f}\\\\")
ablt = "\n".join(L).replace("-0.00 ", "0.00 ").replace("+0.00 ", "0.00 ")
selrows = [("Static full, MSP", "static_full_standalone|False"), ("Early exit $t{=}0.9$, MSP", "earlyexit_th0.9|False"),
           ("Confidence-gated, MSP", "conf_lam1.0|False"), ("Feature-gated, MSP", "feat_lam1.0|False"),
           ("RAIN, MSP only", "rain_lam1.0|False"), ("RAIN, $\\kappa$ + early abstention", "rain_lam1.0|True")]
L = []
for lab, k in selrows:
    v = SEL["0.05|" + k]; v2 = SEL["0.02|" + k]
    L.append(f"{lab} & {v['viol_rate']*100:.1f} & {v['cov_ex'][0]*100:.1f} & {v2['cov_ex'][0]*100:.1f} & {v['seen_mean']['risk']*100:.1f} & {v['unseen_mean']['cov']*100:.1f} & {v['unseen_mean']['risk']*100:.1f} & {v['ood_shapes']['cov'][0]*100:.1f} & {v['unseen_mean']['mac']*100:.1f}\\\\")
selt = "\n".join(L)
L = []
for lab, k in selrows:
    o = A["ood"][k]
    L.append(f"{lab} & {pm(o['auroc_shapes'])} & {pm(o['auroc_clutter'])} & {pm(o['aurc_corr'])}\\\\")
oodt = "\n".join(L)
L = []
for lab, k in [("Static full", "static_full"), ("Early exit $t{=}0.9$", "earlyexit_th0.9"), ("Confidence-gated", "conf_lam1.0"),
               ("Feature-gated", "feat_lam1.0"), ("RAIN", "rain_lam1.0"), ("\\quad of which cue extraction", "cue_overhead")]:
    L.append(f"{lab} & {LAT['clean'][k]:.2f} & {LAT['noise@5'][k]:.2f} & {LAT['occlusion@5'][k]:.2f}\\\\")
latt = "\n".join(L)
C = ["gauss_noise", "gauss_blur", "contrast", "occlusion", "impulse", "pixelate"]
respt = "\n".join(lab + " & " + " & ".join(f"{A['resp'][n][c][0]:.2f}" for c in C) + "\\\\"
                  for lab, n in [("Early exit $t{=}0.9$", "earlyexit_th0.9"), ("Confidence-gated", "conf_lam1.0"),
                                 ("Feature-gated", "feat_lam1.0"), ("RAIN", "rain_lam1.0")])
open("paper/tables_auto.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{%\n{v}}}" for k, v in
    [("TabMain", main), ("TabAbl", ablt), ("TabSel", selt), ("TabOOD", oodt), ("TabLat", latt), ("TabResp", respt)]))
Q = M.init_policy("rain", np.random.default_rng(0), 3)
nprobe = sum(Q[k].size for k in ["pW1", "pb1", "pW2", "pb2", "cW", "cb", "rW", "rb"])
cp = M.probe_macs() + M.cue_macs()
nb = {"FULLMAC": f"{FULL/1e6:.2f}", "NSEEDS": "three", "SEEDLIST": ", ".join(map(str, SEEDS)),
      "PROBEPARAMS": f"{nprobe:,}".replace(",", "{,}"), "CUEPROBE": f"{cp/1e6:.2f}~M", "CUEPROBEPCT": f"{cp/FULL*100:.1f}"}
open("paper/numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nb.items()))
print("tables written")

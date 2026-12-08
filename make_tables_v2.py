"""Writes paper/tables_v2.tex (Protocol P2 tables) from results_v2/agg. Run after analysis_v2.py and the
abstention-detail cell (results_v2/agg/abstain_detail.json)."""
import json
import numpy as np

AG = json.load(open("results_v2/agg/aggregate_v2.json"))
AB = json.load(open("results_v2/agg/abstain_detail.json"))
SEEDS = AG["seeds"]; T = AG["table"]
pm = lambda v: f"{v[0]*100:.1f}$\\pm${v[1]*100:.1f}"
p0 = lambda v: f"{v[0]*100:.1f}"

# abstention table
cols = ["clean", "gauss_noise", "gauss_blur", "contrast", "occlusion", "impulse", "pixelate", "unseen_s5_mean", "ood_clutter", "ood_shapes"]
L = []
for k, lab in [("v1", "v1 (seen corruptions only)"), ("novrex", "Generator, no invariance"), ("rain2", "RAIN-2 (generator + invariance)")]:
    L.append(lab + " & " + " & ".join(f"{np.mean(AB[k][c])*100:.1f}" for c in cols) + "\\\\")
tab_abst = "\n".join(L)

# P2 accuracy/compute table with paired deltas against RAIN-2
S = {s: json.load(open(f"results_v2/seed{s}/summary.json")) for s in SEEDS}
UN = ["contrast", "occlusion", "impulse", "pixelate"]
def acc(s, n, k): return S[s]["summary"][n][k]["acc"]
def un(s, n): return np.mean([acc(s, n, f"{c}@{v}") for c in UN for v in (1, 3, 5)])
L = []
for n, lab in [("conf_lam1.0", "Confidence-gated"), ("feat_lam1.0", "Feature-gated"), ("rain_novrex_lam1.0", "RAIN, no invariance"),
               ("rain2_nospatial_lam1.0", "RAIN-2 w/o spatial gating"), ("rain2_lam1.0", "\\textbf{RAIN-2}")]:
    r = T[n]
    if n == "rain2_lam1.0":
        dc = du = "--"
    else:
        a = [(acc(s, "rain2_lam1.0", "clean") - acc(s, n, "clean")) * 100 for s in SEEDS]
        b = [(un(s, "rain2_lam1.0") - un(s, n)) * 100 for s in SEEDS]
        dc = f"{np.mean(a):+.2f} [{min(a):+.1f},{max(a):+.1f}]"; du = f"{np.mean(b):+.2f} [{min(b):+.1f},{max(b):+.1f}]"
    L.append(f"{lab} & {pm(r['clean_acc'])} & {p0(r['clean_mac'])} & {pm(r['unseen_acc'])} & {p0(r['unseen_mac'])} & {dc} & {du}\\\\")
tab_p2 = "\n".join(L)

# risk control: global vs stratified
L = []
for m, lab in [("static_full_standalone|False", "Static full, MSP"), ("earlyexit_th0.9|False", "Early exit $t{=}0.9$, MSP"),
               ("conf_lam1.0|False", "Confidence-gated, MSP"), ("feat_lam1.0|False", "Feature-gated, MSP"),
               ("rain2_lam1.0|False", "RAIN-2, MSP only"), ("rain2_lam1.0|True", "RAIN-2, $\\kappa$ + early abstention")]:
    for mode, ml in [("global", "global"), ("strata", "stratified")]:
        v = AG["selective"][f"0.05|{m}|{mode}"]
        L.append(f"{lab if mode == 'global' else ''} & {ml} & {v['viol_ex']*100:.1f} & {v['cov_ex'][0]*100:.1f} & "
                 f"{v['seen']['shift_viol']*100:.0f} & {v['unseen']['risk']*100:.1f} & {v['unseen']['cov']*100:.1f} & "
                 f"{v['unseen']['shift_viol']*100:.0f} & {v['shapes_cov'][0]*100:.1f}\\\\")
    L.append("\\midrule" if m != "rain2_lam1.0|True" else "")
tab_strat = "\n".join(l for l in L if l)
# stratifier sensitivity
SS = json.load(open("results_v2/agg/strata_sensitivity.json"))
L = []
for lab in ["Static full", "Confidence-gated", "Feature-gated", "RAIN-2 kappa"]:
    for kind, kl in [("none", "none (global)"), ("drift", "drift tertiles"), ("quality", "quality tertiles"), ("joint", "drift $\\times$ quality")]:
        r = SS[f"{lab}|{kind}"]
        L.append(f"{(lab.replace('kappa', '$\\kappa$') if kind == 'none' else '')} & {kl} & {r['viol_ex']*100:.1f} & {r['cov_ex']*100:.1f} & {r['seen_shift_viol']*100:.0f} & {r['unseen_shift_viol']*100:.0f} & {r['unseen_risk']*100:.1f} & {r['unseen_cov']*100:.1f}\\\\")
    L.append("\\midrule")
tab_ss = "\n".join(L[:-1])
# latency scaling
LS = json.load(open("results_v2/agg/latency_scaling.json"))
L = []
for C in [24, 64, 128, 256]:
    a, b = LS[f"C{C}|clean"], LS[f"C{C}|unseen s5"]
    L.append(f"{C} & {a['static_ms']:.2f} & {a['rain2_ms']:.2f} & {a['speedup']:.2f}$\\times$ & {b['static_ms']:.2f} & {b['rain2_ms']:.2f} & {b['speedup']:.2f}$\\times$\\\\")
tab_ls = "\n".join(L)
open("paper/tables_v2.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{%\n{v}}}" for k, v in
                                                  [("TabAbst", tab_abst), ("TabPtwo", tab_p2), ("TabStrat", tab_strat), ("TabStratSens", tab_ss), ("TabScale", tab_ls)]))
print(tab_abst); print(tab_p2); print(tab_strat[:600])

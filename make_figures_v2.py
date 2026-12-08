"""Draws the two Protocol-P2 figures of the paper from the aggregated results:
  paper/figs/abstention_generalisation.pdf  (early abstention per corruption family, Section 6.4)
  paper/figs/stratified_violations.pdf      (unseen sets whose selective risk exceeds alpha, Section 6.5)
Run after analysis_v2.py and abstain_detail.py."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False})
os.makedirs("paper/figs", exist_ok=True)
GREY, LIGHT, DARK = "#b5b5b5", "#8fb3dc", "#1f5aa6"

# ---------------------------------------------------------------- early abstention per family
AB = json.load(open("results_v2/agg/abstain_detail.json"))
cols = ["clean", "gauss_noise", "gauss_blur", "contrast", "occlusion", "impulse", "pixelate", "ood_clutter", "ood_shapes"]
labels = ["clean", "noise*", "blur*", "contrast", "occlusion", "impulse", "pixelate", "clutter\n(near OOD)", "shapes\n(far OOD)"]
series = [("v1", "v1: seen corruptions only", GREY, "xx"), ("novrex", "generator, no invariance", LIGHT, "///"),
          ("rain2", "RAIN-2: generator + invariance", DARK, "")]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
x = np.arange(len(cols)); w = 0.26
ax.axvspan(2.5, 6.5, color="#f0f0f0", zorder=0)
ax.text(4.5, 101, "unseen corruption families (severity 5)", ha="center", va="top", fontsize=7, color="#555555")
rng = np.random.default_rng(0)
for i, (k, lab, c, h) in enumerate(series):
    vals = np.array([AB[k][cname] for cname in cols]) * 100          # (columns, seeds)
    pos = x + (i - 1) * w
    ax.bar(pos, vals.mean(1), w, color=c, hatch=h, edgecolor="white", linewidth=0, label=lab, zorder=2)
    for j in range(len(cols)):
        ax.scatter(pos[j] + rng.uniform(-0.05, 0.05, vals.shape[1]), vals[j], s=4, color="#333333", zorder=3)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("abstained after trunk (%)"); ax.set_ylim(0, 102)
ax.legend(loc="upper left", fontsize=7)
plt.tight_layout(); plt.savefig("paper/figs/abstention_generalisation.pdf"); plt.close(fig)

# ---------------------------------------------------------------- global vs stratified risk control
SEL = json.load(open("results_v2/agg/aggregate_v2.json"))["selective"]
methods = [("static_full_standalone", False, "Static full"), ("earlyexit_th0.9", False, "Early exit"),
           ("conf_lam1.0", False, "Conf.-gated"), ("feat_lam1.0", False, "Feat.-gated"), ("rain2_lam1.0", True, "RAIN-2")]
g = [SEL[f"0.05|{m}|{u}|global"]["unseen"]["shift_viol"] * 100 for m, u, _ in methods]
s = [SEL[f"0.05|{m}|{u}|strata"]["unseen"]["shift_viol"] * 100 for m, u, _ in methods]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
x = np.arange(len(methods)); w = 0.36
for off, v, c, h, lab in [(-w / 2, g, GREY, "///", "one global threshold"), (w / 2, s, DARK, "", "per drift stratum (Prop. 3)")]:
    b = ax.bar(x + off, v, w, color=c, hatch=h, edgecolor="white", linewidth=0, label=lab)
    ax.bar_label(b, labels=[f"{t:.0f}" for t in v], fontsize=7, padding=1)
ax.set_xticks(x); ax.set_xticklabels([m[2] for m in methods], rotation=20, ha="right")
ax.set_ylabel(r"unseen sets with risk > $\alpha$ (%)"); ax.set_ylim(0, 100)
ax.text(0.02, 0.97, "↓ lower = better", transform=ax.transAxes, va="top", fontsize=7, color="#777777")
ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); plt.savefig("paper/figs/stratified_violations.pdf"); plt.close(fig)
print("global  ", [round(v) for v in g]); print("stratified", [round(v) for v in s])

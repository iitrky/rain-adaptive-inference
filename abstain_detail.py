"""Per-corruption early-abstention rates (severity 5) for v1 RAIN, generator-only RAIN and RAIN-2.
Writes results_v2/agg/abstain_detail.json, used by make_tables_v2.py and the abstention figure."""
import json, pickle
import numpy as np

SEEDS = [0, 1, 2]
UN = ["contrast", "occlusion", "impulse", "pixelate"]; SEEN = ["gauss_noise", "gauss_blur"]
PS = {s: pickle.load(open(f"results_v2/seed{s}/per_sample.pkl", "rb")) for s in SEEDS}
V1 = {s: pickle.load(open(f"results/seed{s}/per_sample.pkl", "rb")) for s in SEEDS}
rate = lambda P, n, k: float((P[n][k]["p_unrec"] >= 0.5).mean())
out = {}
for lab, src, name in [("v1", V1, "rain_lam1.0"), ("novrex", PS, "rain_novrex_lam1.0"), ("rain2", PS, "rain2_lam1.0")]:
    out[lab] = {c: [rate(src[s], name, f"{c}@5") for s in SEEDS] for c in SEEN + UN}
    for k in ["ood_shapes", "ood_clutter", "clean"]:
        out[lab][k] = [rate(src[s], name, k) for s in SEEDS]
    out[lab]["unseen_s5_mean"] = [float(np.mean([rate(src[s], name, f"{c}@5") for c in UN])) for s in SEEDS]
json.dump(out, open("results_v2/agg/abstain_detail.json", "w"), indent=1)
print({k: round(float(np.mean(v["unseen_s5_mean"])) * 100, 1) for k, v in out.items()})

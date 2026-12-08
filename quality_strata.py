"""Image-level quality summaries for every P2 evaluation set (re-rendered exactly as run_v2.py does), used to
test stratifiers for risk control that are not functions of the model's own score.
Writes results_v2/seed{s}/quality.pkl: {set: (n,4) array of [noise, edge energy, local contrast, brightness] means}."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rain import data as D, model as M

for seed in [int(a) for a in sys.argv[1:]] or [0, 1, 2]:
    d = D.build(seed)
    v2, rngP = D.build_v2_splits(seed)
    xDaug, _ = D.augment_v2(d["D"][0], rngP)
    sets = {"clean": d["D"][0], "aug": xDaug, "cal": v2["C"][0], "B": v2["B"][0],
            "ood_shapes": d["OOD_shapes"], "ood_clutter": d["OOD_clutter"]}
    for (c, s), x in d["D_corr"].items():
        if s in (1, 3, 5):
            sets[f"{c}@{s}"] = x
    q = {k: M.quality_cues(x).mean((1, 2)) for k, x in sets.items()}
    pickle.dump(q, open(f"results_v2/seed{seed}/quality.pkl", "wb"))
    print(seed, "done", len(q))

"""Fast end-to-end smoke test (a few seconds on one CPU core): loads the released seed-0 supernet,
builds a small slice of the testbed, trains a RAIN policy for one epoch with the family-invariant
objective, runs hard inference and checks shapes, MAC accounting and the regime targets."""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from rain import data as D, model as M, train as TR

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
B = pickle.load(open(os.path.join(ROOT, "results/seed0/backbones.pkl"), "rb"))
P = B["P"]
rng = np.random.default_rng(0)
sp = D.base_splits(0)
x, y = D.render(*sp["B"], 512, rng)[:2]
xv, fam = D.augment_v2(x, rng)   # procedural degradation generator (Protocol P2)
stats = TR.feature_stats(P, x)
pre = TR.precompute(P, xv, stats)
cls, r_reg = TR.reliability_targets(P, xv, y)
assert set(np.unique(cls)) <= {0, 1, 2}, "regimes must be easy/recoverable/unrecoverable"
Q, flags = TR.train_policy("rain", P, pre, y, cls, r_reg, rng, epochs=1, log=lambda *a: None,
                           fam=fam, lam_vrex=1.0)
r = TR.run_policy("rain", P, Q, flags, pre)
n = len(y)
assert r["logits"].shape == (n, 10)
full = M.MAC_STEM + M.L * M.MAC_BLOCK + M.MAC_HEAD
assert np.all(r["macs"] > 0) and np.all(r["macs"] <= 1.2 * full), "MACs outside the expected range"
assert r["rel"].shape == (n, 3) and np.allclose(r["rel"].sum(1), 1, atol=1e-4), "regime posterior must sum to 1"
print(f"smoke test passed: n={n}, mean MACs {100 * r['macs'].mean() / full:.1f}% of full, "
      f"regime counts {np.bincount(cls, minlength=3).tolist()}")

# Implementation details

This page connects the paper (Neurocomputing version, `paper/main_els.tex`) to the code. Equation, section,
table and figure numbers follow the compiled manuscript.

## 1. Equations → code

| Eq. | Meaning | Where |
|---|---|---|
| (1) | Gated residual block with depth gate, nested width mask and spatial mask | `rain/model.py: block` |
| (2) | Exact MAC cost, including the rows that 3×3 convolutions read outside the active set | `rain/model.py: block_macs, dilate, probe_macs, cue_macs`; per-sample accounting in `rain/train.py: run_policy` |
| (3) | Outcome regime r(x, y) ∈ {easy, recoverable, unrecoverable} from the minimal and full configurations | `rain/train.py: reliability_targets` (`minimal_cfg`, `full_cfg`) |
| (4)–(6) | Expected costs J_min, J_max, J_∅ and the three-way rule (Proposition 1) | Implemented as early abstention π_u ≥ ½ plus the cost-aware gates; see Eq. (20) |
| (7) | Training objective: task loss + β · normalised compute + η · regime loss | `rain/train.py: train_policy` (`lam` = β, `lam_rel` = η) |
| (8) | Selective risk | `analysis.py: selective_eval`, `analysis_v2.py: evaluate` |
| (9) | Quality cue map **Q** (local noise, edge energy, local contrast, brightness) | `rain/model.py: quality_cues` |
| (10) | Uncertainty cue map **U** from the trunk exit | `rain/model.py: cues_from_h2` |
| (11) | Drift cue map **D** (standardised feature distance to clean statistics) | `rain/model.py: cues_from_h2`; statistics from `rain/train.py: feature_stats` |
| (12)–(13) | Reliability probe: regime posterior **π** and spatial demand map | `rain/model.py: init_policy, policy_forward` (`kind="rain"`) |
| (14) | Family-invariant regime loss (mean + ξ · variance across degradation families) | `rain/train.py: train_policy` (`fam`, `lam_vrex` = ξ) |
| (15) | Binary-concrete depth gates | `rain/train.py: gates_from_policy` |
| (16)–(17) | Gumbel-softmax width choice and nested channel mask | `rain/train.py: gates_from_policy`; masks `rain/model.py: WMASK, WFRAC` |
| (18) | Spatial gate from the demand map | `rain/train.py: gates_from_policy` |
| (19) | Differentiable compute proxy | `rain/train.py: soft_cost` |
| (20) | Selection score κ with early abstention | `analysis.py: kappa`, `analysis_v2.py: kappa` |
| (21)–(22) | Binomial p-values on a fixed 101-point grid, Bonferroni, Learn-then-Test threshold (Proposition 2) | `analysis.py: ltt_threshold`, `analysis_v2.py: ltt` |
| (23) | Stratum-wise thresholds on drift tertiles fixed on split B (Proposition 3) | `analysis_v2.py: strata, calibrate, apply`; other stratifiers in `risk_strata.py` |

Algorithm 1 (training) is `run_seed.py` / `run_v2.py` with `rain/train.py: train_backbone, train_policy`.
Algorithm 2 (inference) is `rain/train.py: run_policy`, followed by the threshold from Eq. (22) or (23).

## 2. Testbed (Section 5.1)

`rain/data.py: build(seed)` renders 24 × 24 cluttered scenes from the scikit-learn digits. Base-glyph
identities are split disjointly over A (backbone, 12,000), B (policy, 6,000), C (calibration, 3,000) and
D (test, 2,000). Corruptions: seen = Gaussian noise, Gaussian blur (training augmentation); unseen =
contrast, occlusion, impulse noise, pixelation; severities 1–5. OOD sets: random shapes (far) and clutter
without a digit (near).

Protocol P2 (`build_v2_splits`, rng seed + 777) re-renders B and C through the procedural generator
`augment_v2`. The generator has five families (`kernel`, `noise2`, `warp`, `quant`, `illum`), a quarter of
the samples are clean and a quarter seen-corrupted. None of the four unseen test families is in the
generator.

## 3. Hyperparameters (Table 3)

| Item | Value |
|---|---|
| Backbone | stem + 8 residual blocks, 24 channels, 12 × 12 features, trunk = 2 blocks, exits after blocks 2/4/6/8 |
| Width choices | {0.25, 0.5, 0.75, 1.0} of the channels (nested) |
| Stage 1 | 20 epochs, Adam, lr 2·10⁻³, cosine schedule, batch 128, weight decay 10⁻⁴; supernet sampling: half of each batch runs the full network, the other half a random depth / width / spatial configuration (`random_masks`) |
| Stage 2 | 10 epochs, Adam, lr 3·10⁻³, batch 128, supernet frozen |
| Gate temperature τ | geometric annealing 1.0 → 0.2 |
| Probe | 2 conv layers, 12 hidden channels; policy MLP 3 → 32 → (6 + 24) |
| Loss weights | η = 0.3, ξ = 1 (P2), gate-entropy 0.01, β ∈ {0.5, 1, 2, 4} |
| Risk control | α = 0.05 (and 0.10), δ = 0.1, fixed grid of 101 thresholds, Bonferroni; 3 drift strata (P2) |
| Evaluation | 200 random calibration/test re-splits for violation rates |
| Seeds | 0, 1, 2 |

## 4. Baselines and ablations (Sections 5.3, 6.3)

All policies share one frozen supernet per seed and the same schedule (`run_seed.py: variants`):
static full and static sub-networks, early exit (confidence thresholds 0.5, 0.7, 0.8, 0.9, 0.95, 0.99), confidence-gated (`conf`),
feature-gated (`feat`), RAIN, RAIN without spatial / width / depth gates, without Q / U / D cues,
scalar-reliability regression (`rain_reg`) and no probe (`rain_noprobe`). P2 adds RAIN-2 and RAIN without
the invariance term (`rain_novrex`).

## 5. Tables and figures → scripts

| Output | Produced by |
|---|---|
| Tables 4, 5, 6, 11, 12 and all numbers quoted in the text (`paper/numbers.tex`, `paper/tables_auto.tex`) | `analysis.py` → `make_tables.py` |
| Tables 7, 8, 9, 10, 13 (`paper/tables_v2.tex`) | `analysis_v2.py`, `abstain_detail.py`, `quality_strata.py`, `risk_strata.py`, `bench_scaling.py` → `make_tables_v2.py` |
| Figs. 4–7 (Pareto, compute response, reliability vs compute, spatial masks) | `analysis.py` |
| Fig. 8 (abstention generalisation), Fig. 9 (stratified violations) | `make_figures_v2.py` |
| Tables 1–3 and Figs. 1–3 (positioning, notation, configuration, system-model diagrams) | written in `paper/sec_*.tex` (TikZ) |

## 6. Released artefacts

For each seed, `results/seedS` (P1) and `results_v2/seedS` (P2) hold `log.txt`, `summary.json`, the trained
supernet weights (`backbones.pkl`, P1 only), the trained policies (`policies.pkl`) and the per-sample
predictions, MACs and regime posteriors (`per_sample.pkl.xz`; `scripts/unpack_results.sh` decompresses them).
The large resumable training checkpoints are not included; `reproduce_all.sh` recreates them.

## 7. Determinism

Every random draw is seeded from the seed argument: data rendering, initialisation, minibatch order, gate
noise and the calibration re-splits. Re-running the analysis scripts on the released outputs reproduces every
table bit-for-bit (verified). A full retraining is expected to agree closely but not necessarily to the last
digit across machines, because floating-point summation order depends on the BLAS build; run with
`OMP_NUM_THREADS=1` for the closest match.

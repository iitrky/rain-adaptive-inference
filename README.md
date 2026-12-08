# RAIN: Reliability Fields for Risk Controlled Adaptive Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24988258.svg)](https://doi.org/10.5281/zenodo.24988258)

Reference implementation of the paper

> Ramya Devi R, Anitha Julian, G. Arul Dalton. *Reliability Fields for Risk Controlled Adaptive Inference.*
> Submitted to *Neural Computing and Applications* (Springer).

RAIN decides, after a short trunk, whether a dynamic network should **answer cheaply**, **compute fully** or
**abstain**. A small reliability probe estimates a three-regime posterior (easy / recoverable / unrecoverable)
and a spatial demand map from quality, uncertainty and drift cues. These drive joint depth, width and spatial
gates. Learn-then-Test gives the selective risk control. A procedural degradation generator with a
family-invariant objective (Protocol P2) teaches abstention that transfers to corruption families never seen
in training.

Everything runs on a CPU with NumPy, SciPy, scikit-learn and Matplotlib. There is no deep-learning framework:
`rain/autograd.py` is a small reverse-mode autodiff engine, checked by finite differences in
`tests/gradcheck.py`.

## Main results (three seeds, from the files in `results*/agg`)

| Result | Value |
|---|---|
| Clean accuracy / MACs, RAIN (β = 1) | 92.0 % at 36.4 % of the full network |
| Unseen-corruption accuracy vs early exit, matched compute | +4.62 points (range +4.27 to +4.92 over seeds) |
| Early abstention on unseen families, severity 5 (v1 → RAIN-2) | 0.8 % → 20.8 % |
| Rejected inputs that would have been misclassified | 89.4 % |
| LTT certified coverage at α = 0.05 (RAIN-2, exchangeable data) | 44.6 % |
| Projected CPU latency vs static at width 256 (timing model, untrained weights) | 1.88× faster clean, 2.28× unseen |

The latency at large width is a **projection** from real execution plans on untrained wide backbones. It is
not a measurement of trained models. Under unseen shift, drift stratification trades coverage for fewer
violations but restores the guarantee for no method. The paper discusses both limits.

## Installation

```bash
git clone https://github.com/iitrky/rain-adaptive-inference.git
cd rain-adaptive-inference
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13 on Linux, CPU only. No GPU is needed and no dataset is downloaded: the testbed is
generated from the 1,797 digits bundled with scikit-learn.

## Quick checks (seconds)

```bash
python tests/gradcheck.py        # autodiff vs finite differences  -> "gradcheck OK"
python tests/test_smoke.py       # load released supernet, train a RAIN-2 policy for 1 epoch, run inference
```

## Reproducing the paper

**From the shipped experiment outputs** (about 6 minutes on one core). This regenerates every table, macro and
figure of the paper bit-for-bit:

```bash
sh scripts/reproduce_tables.sh
```

**From scratch** (about 7 CPU-hours on one core). This retrains all supernets and 20+ policy variants for
3 seeds, under both protocols:

```bash
sh scripts/reproduce_all.sh
```

Compile the manuscript with the official Springer Nature class (sn-jnl): `cd paper && pdflatex main_sn && pdflatex main_sn`
(`paper/preview_sn/sn-jnl.cls` is only a local stand-in used to preview the layout; the Elsevier version `main_els.tex` is kept too).

## Repository layout

| Path | Contents |
|---|---|
| `rain/autograd.py` | Reverse-mode autodiff: conv2d via im2col, softmax / cross-entropy, Adam. |
| `rain/data.py` | CD-24 testbed: identity-disjoint splits A/B/C/D, 6 corruptions × 5 severities, two OOD sets, procedural degradation generator (P2). |
| `rain/model.py` | Supernet backbone (C = 24, L = 8, trunk = 2), quality/uncertainty/drift cues, reliability probe and policies, exact MAC model. |
| `rain/train.py` | Stage-1 supernet training, regime targets, Stage-2 policy training with binary-concrete / Gumbel-softmax gates and the family-invariant penalty, hard inference. |
| `run_seed.py` | Protocol P1 for one seed: backbones, static and early-exit baselines, all policy variants and ablations, evaluation. |
| `run_v2.py` | Protocol P2 for one seed: generator-rendered policy/calibration splits, RAIN-2 and baselines. |
| `analysis.py`, `make_tables.py` | P1 aggregation, Learn-then-Test, OOD AUROC, AURC, figures, tables. |
| `analysis_v2.py`, `abstain_detail.py`, `quality_strata.py`, `risk_strata.py`, `make_tables_v2.py`, `make_figures_v2.py` | P2 aggregation, abstention transfer, global vs stratified risk control, stratifier sensitivity, tables and figures. |
| `bench_latency.py`, `bench_scaling.py` | Batch-1 CPU latency with real block skipping, weight slicing and row gathering; width-scaling timing model. |
| `results/`, `results_v2/` | Released outputs per seed: logs, summaries, trained supernet and policy weights (`backbones.pkl`, `policies.pkl`), compressed per-sample predictions (`per_sample.pkl.xz`), aggregates. |
| `paper/` | Elsevier LaTeX source, figures and the scripts that assemble it. |
| `docs/IMPLEMENTATION.md` | Map from every numbered equation, algorithm, table and figure to the code that implements or produces it, with all hyperparameters. |

## Citation

If you use this code, please cite the paper and the archived release v1.0.0, DOI [10.5281/zenodo.24988258](https://doi.org/10.5281/zenodo.24988258) (see `CITATION.cff`). The reference will be updated with the
journal details on acceptance.

## License

MIT, see `LICENSE`.

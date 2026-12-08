#!/usr/bin/env sh
# Full re-run from scratch: trains everything again (about 7 CPU-hours on one core).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
python tests/gradcheck.py
for s in 0 1 2; do python run_seed.py $s 20; done        # Protocol P1: supernets, baselines, policies
python analysis.py
python bench_latency.py 1                                # measured batch-1 latency (C=24)
python make_tables.py
for s in 0 1 2; do python run_v2.py $s; done              # Protocol P2: procedural generator + family-invariant probe
python quality_strata.py                                 # image-quality descriptors for stratification
python analysis_v2.py && python abstain_detail.py && python risk_strata.py
python bench_scaling.py                                  # width-scaling timing model (untrained wide backbones)
python make_tables_v2.py && python make_figures_v2.py
cd paper && python make_refs_els.py && python make_els.py && pdflatex main_els && pdflatex main_els

#!/usr/bin/env sh
# Rebuild every table, macro and figure of the paper from the shipped experiment outputs (minutes, 1 CPU).
set -e
cd "$(dirname "$0")/.."
sh scripts/unpack_results.sh
python analysis.py            # P1 aggregation, Learn-then-Test risk control, OOD, figures -> paper/figs/
python make_tables.py         # paper/numbers.tex, paper/tables_auto.tex
python analysis_v2.py         # P2 aggregation and stratified risk control
python abstain_detail.py      # abstention breakdown
python risk_strata.py         # stratifier sensitivity (drift / quality / joint)
python make_tables_v2.py      # paper/tables_v2.tex
python make_figures_v2.py     # the two Protocol-P2 figures
echo "tables written to paper/; figures to paper/figs/"

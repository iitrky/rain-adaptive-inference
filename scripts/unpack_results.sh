#!/usr/bin/env sh
# Decompress the per-sample outputs shipped with the repository (needed by the analysis scripts).
set -e
cd "$(dirname "$0")/.."
for f in results/seed*/per_sample.pkl.xz results_v2/seed*/per_sample.pkl.xz; do
  [ -f "${f%.xz}" ] || xz -dk "$f"
done
echo "per-sample outputs ready"

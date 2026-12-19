#!/bin/bash
# Run every baseline representation through both heads.
#   ./run.sh dmg500 results_subset500     # development subset (500 DeepMethyGene genes)
#   ./run.sh all    results               # full experiment (all 13,982 genes / 13,988 targets)
# Prerequisites: Rscript export_data.R ; .venv/bin/python pc_baseline.py
set -euo pipefail
cd "$(dirname "$0")"
GENES=${1:-dmg500}
OUT=${2:-results_${GENES}}
for r in purity pc10 pc50 pc200; do
  .venv/bin/python heads.py --rep reps/$r.npy --genes "$GENES" --out "$OUT"
done

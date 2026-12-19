#!/bin/bash
# Lasso heads on the factor / transformer representations (and 500 PCs as reference).
# Same protocol as the ridge head: path fit on train, penalty per gene by val MSE, test scored once.
set -u
V=.venv/bin/python
J=${1:-8}
run () { echo "=== $1 ($2) $(date +%H:%M:%S)"; $V heads.py --rep "$2" --name "$1" --heads lasso \
    --out "$3" --lasso-jobs "$J" --lasso-tol 1e-3 --lasso-alphas 20 2>&1 | grep -v -i warn; }
run cpgpt2m_frozen cpgpt_ft/vm/cpgpt2m_frozen.npy results_cpgpt
run all_train_pc500 reps/sweep/all_train_pc500.npy  results_pc_sweep
run cpgpt100m       reps/cpgpt100m.npy              results_cpgpt
run mgpt_encoder    reps/mgpt_encoder.npy           results_mgpt
run mgpt_factors    reps/mgpt_factors.npy           results_mgpt
echo "=== done $(date +%H:%M:%S)"

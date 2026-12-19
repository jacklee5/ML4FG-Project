#!/usr/bin/env bash
# VM side: run every line of a grid file ("<run_name> <ft_cpgpt.py args...>") sequentially, skipping runs
# that already have run.json. Logs to ~/cpgpt/ft/logs/<run_name>.log; marker GRID_DONE_<file> at the end.
set -uo pipefail
H=~/cpgpt; cd $H/ft; mkdir -p logs runs
grid=$1
while read -r name args; do
  [ -z "$name" ] || [[ "$name" == \#* ]] && continue
  [ -f runs/$name/run.json ] && { echo "skip $name"; continue; }
  echo "$(date) START $name $args"
  $H/.venv/bin/python $H/main_exp/cpgpt_ft/ft_cpgpt.py --out runs/$name $args > logs/$name.log 2>&1 \
    && echo "$(date) END $name $(python3 -c "import json;d=json.load(open('runs/$name/run.json'));print(d['best_val_mse'],d['best_epoch'],d['seconds'])")" \
    || { echo "$(date) FAIL $name"; tail -5 logs/$name.log; }
done < "$grid"
touch GRID_DONE_$(basename $grid)

#!/usr/bin/env bash
# VM-side driver for the CpGPT-100M job (copied to ~/cpgpt/driver.sh by `cloud/cpgpt.sh launch`).
# Runs detached, resumable (step markers), relaunched at boot by cloud/cpgpt_startup.sh:
#   setup (cpgpt_vm_setup.sh) -> data (cpgpt_data.sh: Xena download + prepare_input.py) -> embed_cpgpt.py (data prep + one-pass embedding) -> heads.py
#   (--genes all --out results_cpgpt) -> DONE marker -> poweroff.
# On error or when the wall-clock budget (since the first launch) runs out: FAILED + log tail -> poweroff.
H=~/cpgpt
cd "$H" || exit 1
LOG="$H/driver.log"
exec >> "$LOG" 2>&1
BUDGET_S=${BUDGET_S:-11700}   # 3.25 h since the first launch (keeps total VM time under ~4 h)
[ -f START ] || date +%s > START
[ -f DONE ] && { echo "$(date) already DONE"; exit 0; }
rm -f FAILED
left() { echo $(( $(cat START) + BUDGET_S - $(date +%s) )); }
finish() {  # $1 = DONE|FAILED, $2 = message
  if [ "$1" = FAILED ]; then { echo "$(date) $2"; echo "--- driver.log tail:"; tail -40 "$LOG"; } > FAILED
  else echo "$(date) $2" > DONE; fi
  rm -f RUN_PENDING
  echo "$(date) $1: $2 -- powering off"; sync; sudo poweroff; exit 0
}
step() {  # name, marker, command...
  local name=$1 marker=$2; shift 2
  [ -f "$marker" ] && { echo "$(date) skip $name (done)"; return; }
  local t=$(left); [ "$t" -gt 60 ] || finish FAILED "time budget exhausted before step $name"
  echo "$(date) START $name (budget left ${t}s)"; echo "$name" > CURRENT_STEP
  timeout "$t" "$@" || finish FAILED "step $name failed (exit $?)"
  touch "$marker"; echo "$(date) END $name"
}
echo "$(date) driver start (pid $$)"
for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 5; done
step setup SETUP_OK bash "$H/cpgpt_vm_setup.sh"
step data DATA_OK bash "$H/cpgpt_data.sh"
step embed EMBED_OK bash -c "cd $H && .venv/bin/python embed_cpgpt.py"
step heads HEADS_OK bash -c "cd $H/main_exp && rm -rf results_cpgpt && ../.venv/bin/python heads.py --rep reps/cpgpt100m.npy --name cpgpt100m --genes all --out results_cpgpt"
finish DONE "all steps finished"

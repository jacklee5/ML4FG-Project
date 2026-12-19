#!/usr/bin/env bash
# Runs on the GPU VM. Starts train.py with the arguments saved in run_args (written by
# `cloud/gpu.sh run`). Called by `gpu.sh run` and again at every boot by the VM startup
# script, so training resumes on its own after a Spot preemption + restart.
# On success: removes run_args and writes FINISHED (so the next boot does nothing).
# On failure: writes FAILED with the exit code and leaves run_args (no retry loop).
cd "$(dirname "$0")" || exit 1
[ -f run_args ] || exit 0
pgrep -f '[t]rain.py' >/dev/null && exit 0     # already running
rm -f FINISHED FAILED
LOG="run_$(date +%Y%m%d_%H%M%S).log"
echo "$LOG" > current_log
# shellcheck disable=SC2046
.venv/bin/python train.py $(cat run_args) > "$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then rm -f run_args; date > FINISHED; else echo "exit $rc $(date)" > FAILED; fi

#!/bin/bash
# GCE startup script for the DeepMethyGene GPU VM (installed as instance metadata by
# `cloud/gpu.sh run`). Runs as root at every boot: if a run is pending (run_args exists),
# wait for the GPU driver, then start DeepMethyGene/launch.sh as the owning user, detached.
for d in /home/*/DeepMethyGene; do
  [ -f "$d/run_args" ] && [ -f "$d/launch.sh" ] || continue
  for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 5; done
  u=$(stat -c %U "$d")
  sudo -u "$u" setsid nohup bash "$d/launch.sh" > /dev/null 2>&1 < /dev/null &
done

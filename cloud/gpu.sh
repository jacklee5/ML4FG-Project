#!/usr/bin/env bash
# Run DeepMethyGene on a Google Cloud Spot GPU VM (default: 1x L4). Run each step from your Mac:
#   ./cloud/gpu.sh create     # create the Spot GPU VM (starts billing)
#   ./cloud/gpu.sh setup      # python venv + PyTorch on the VM (~5 min, once)
#   ./cloud/gpu.sh upload     # copy DeepMethyGene code + exported data (data/, ~1.3 GB)
#   ./cloud/gpu.sh code       # copy only the code (train.py, launch.sh, startup script)
#   ./cloud/gpu.sh run [train.py args...]   # start training in the background, e.g.
#                             #   ./cloud/gpu.sh run --amp --genes ARSH MAPK9 --out results/pilot.tsv
#   ./cloud/gpu.sh keepalive  # on the Mac: restart the VM after Spot preemptions, notify, and when
#                             #   training finishes download results + stop the VM (keeps Mac awake)
#   ./cloud/gpu.sh status     # progress (last log lines) + GPU use
#   ./cloud/gpu.sh download   # copy results/ and logs back to DeepMethyGene/cloud_results/
#   ./cloud/gpu.sh stop       # stop the VM (disk kept, ~$0.30/day)
#   ./cloud/gpu.sh delete     # delete VM + disk (stops billing) -- don't forget!
# After a Spot preemption the VM only needs to be started again (keepalive does this): a startup
# script relaunches the saved `run` arguments at boot, and train.py skips finished (gene, variant)s.
set -euo pipefail

VM="${VM:-deepmethygene}"
ZONE="${ZONE:-us-central1-c}"   # a and b were stocked out of Spot L4 on 2026-11-11
MACHINE="${MACHINE:-g2-standard-4}"   # 4 vCPU, 16 GB, 1x NVIDIA L4 (24 GB)
# PROVISIONING=STANDARD ./cloud/gpu.sh create  -> non-Spot VM (no preemptions, ~1.6x price). An existing
# stopped VM can be switched with: gcloud compute instances set-scheduling VM --no-preemptible \
#   --provisioning-model=STANDARD --clear-instance-termination-action --maintenance-policy=TERMINATE
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2404-nvidia-580}"   # Deep Learning VM: driver + CUDA preinstalled
HERE="$(cd "$(dirname "$0")/.." && pwd)"
D="$HERE/DeepMethyGene"
SSH=(gcloud compute ssh "$VM" --zone "$ZONE" --command)

case "${1:-}" in
create)
  gcloud compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE" \
    $([ "${PROVISIONING:-SPOT}" = SPOT ] && echo --provisioning-model SPOT --instance-termination-action STOP || echo --provisioning-model STANDARD --maintenance-policy TERMINATE) \
    --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
    --boot-disk-size 100GB --boot-disk-type pd-balanced \
    --metadata install-nvidia-driver=True ;;
start)
  gcloud compute instances start "$VM" --zone "$ZONE" ;;
stop)
  gcloud compute instances stop "$VM" --zone "$ZONE" ;;
setup)
  "${SSH[@]}" "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv && \
    (python3 -m venv --help >/dev/null 2>&1 && python3 -c 'import ensurepip' 2>/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv)) && rm -rf ~/DeepMethyGene/.venv && \
    python3 -m venv ~/DeepMethyGene/.venv && ~/DeepMethyGene/.venv/bin/pip install -q --upgrade pip && \
    ~/DeepMethyGene/.venv/bin/pip install -q torch numpy pandas && \
    ~/DeepMethyGene/.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'" ;;
upload)
  "${SSH[@]}" "mkdir -p ~/DeepMethyGene/data ~/DeepMethyGene/results"
  "$0" code
  gcloud compute scp --zone "$ZONE" "$D"/data/* "$VM:~/DeepMethyGene/data/" ;;
code)
  gcloud compute scp --zone "$ZONE" "$D/train.py" "$D/launch.sh" "$VM:~/DeepMethyGene/"
  # startup script: relaunches a pending run at every boot (i.e. after a preemption + restart)
  gcloud compute instances add-metadata "$VM" --zone "$ZONE" \
    --metadata-from-file startup-script="$HERE/cloud/gpu_startup.sh" ;;
run)
  shift
  ARGS="$*"
  # run_args is what launch.sh (now and at every later boot) passes to train.py.
  # setsid + </dev/null fully detach the job, so ssh returns at once and a dropped connection can't stop it.
  "${SSH[@]}" "cd ~/DeepMethyGene || exit 1; pgrep -af '[t]rain.py' && { echo 'a training process is already running (above)'; exit 1; }; \
    printf '%s\n' '$ARGS' > run_args; setsid nohup bash launch.sh > /dev/null 2>&1 < /dev/null & \
    sleep 3; echo started: \$(cat run_args), log: ~/DeepMethyGene/\$(cat current_log)" ;;
keepalive)
  INTERVAL="${INTERVAL:-120}"
  caffeinate -i -w $$ &   # keep the Mac awake while this loop runs
  notify() { echo "$(date +%T) $1"; osascript -e "display notification \"$1\" with title \"DeepMethyGene VM\" sound name \"Glass\"" 2>/dev/null || true; }
  pending=0
  while true; do
    st=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)" 2>/dev/null || echo UNKNOWN)
    case "$st" in
    RUNNING)
      out=$("${SSH[@]}" "cd ~/DeepMethyGene; if pgrep -f '[t]rain.py' >/dev/null; then echo state=RUN; \
        elif [ -f FAILED ]; then echo state=FAILED; elif [ -f FINISHED ]; then echo state=FINISHED; \
        elif [ -f run_args ]; then echo state=PENDING; else echo state=IDLE; fi; \
        f=\$(cat current_log 2>/dev/null); [ -n \"\$f\" ] && grep -vi warn \$f | tail -1" -- -o ConnectTimeout=20 2>/dev/null) || {
        echo "$(date +%T) VM running, ssh not reachable yet"; sleep "$INTERVAL"; continue; }
      state=$(sed -n 's/^state=//p' <<<"$out"); last=$(grep -v '^state=' <<<"$out" | tail -1)
      case "$state" in
      RUN) pending=0; echo "$(date +%T) training: $last" ;;
      FINISHED) notify "Training finished; downloading results and stopping the VM"
        "$0" download || true; "$0" stop; exit 0 ;;
      FAILED) notify "Training FAILED; stopping the VM. Last log line: $last"
        "$0" stop; exit 1 ;;
      PENDING) pending=$((pending + 1)); echo "$(date +%T) run pending (booting?)"
        if [ $pending -ge 4 ]; then   # startup script did not relaunch it: start it directly
          notify "Run did not restart on boot; launching it over ssh"
          "${SSH[@]}" "cd ~/DeepMethyGene; setsid nohup bash launch.sh > /dev/null 2>&1 < /dev/null &" || true; pending=0
        fi ;;
      *) notify "VM is running but no run is queued; stopping keepalive"; exit 0 ;;
      esac ;;
    TERMINATED|STOPPED|SUSPENDED)
      notify "VM is $st (Spot preemption?); restarting"
      gcloud compute instances start "$VM" --zone "$ZONE" >/dev/null 2>&1 \
        && echo "$(date +%T) restarted" || echo "$(date +%T) restart failed (stockout?); retrying in ${INTERVAL}s" ;;
    *) echo "$(date +%T) VM status: $st" ;;
    esac
    sleep "$INTERVAL"
  done ;;
status)
  "${SSH[@]}" "cd ~/DeepMethyGene && (pgrep -f '[t]rain.py' >/dev/null && echo RUNNING || echo 'not running'); \
    [ -f FINISHED ] && echo \"FINISHED \$(cat FINISHED)\"; [ -f FAILED ] && echo \"FAILED \$(cat FAILED)\"; \
    for f in \$(ls -t run_*.log 2>/dev/null | head -1); do echo \"\$f:\"; grep -vi warn \$f | tail -5; done; \
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv" ;;
download)
  mkdir -p "$D/cloud_results"
  gcloud compute scp --zone "$ZONE" --recurse "$VM:~/DeepMethyGene/results/*" "$VM:~/DeepMethyGene/run_*.log" "$D/cloud_results/"
  ls -l "$D/cloud_results" ;;
delete)
  gcloud compute instances delete "$VM" --zone "$ZONE" ;;
*)
  sed -n '2,18p' "$0"; exit 1 ;;
esac

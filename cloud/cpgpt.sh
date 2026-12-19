#!/usr/bin/env bash
# One-pass CpGPT-100M sample embeddings on a Google Cloud Spot GPU VM (1x L4). From the Mac:
#   ./cloud/cpgpt.sh create     # create the Spot GPU VM (starts billing)
#   ./cloud/cpgpt.sh setup      # venv + CpGPT (PyPI) + CpGPT-100M weights + human dependencies (HF)
#   ./cloud/cpgpt.sh upload     # copy heads.py, mx_data.py + data/{samples,targets,genes}.csv, shapes.txt, Y.f32
#   ./cloud/cpgpt.sh launch     # start the detached driver (setup->Xena data->embed->heads->DONE->poweroff)
#   ./cloud/cpgpt.sh status     # VM state, DONE/FAILED marker, driver.log tail, GPU use
#   ./cloud/cpgpt.sh start; ./cloud/cpgpt.sh download; ./cloud/cpgpt.sh stop
#                               # fetch out/ (embeddings, settings, sanity) + results_cpgpt/
#   ./cloud/cpgpt.sh stop       # stop the VM (disk kept)
#   ./cloud/cpgpt.sh delete     # delete VM + disk
# Conventions follow cloud/gpu.sh (same project/zone/image, Spot, STOP on preemption).
set -euo pipefail

VM="${VM:-cpgpt-gpu}"
ZONE="${ZONE:-us-central1-a}"   # c was stocked out of Spot L4 on 2026-12-14
MACHINE="${MACHINE:-g2-standard-8}"   # 8 vCPU, 32 GB, 1x NVIDIA L4 (24 GB)
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2404-nvidia-580}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
C="$HERE/main_exp/cpgpt"
M="$HERE/main_exp"
SSH=(gcloud compute ssh "$VM" --zone "$ZONE" --command)

case "${1:-}" in
create)
  gcloud compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE" \
    --provisioning-model SPOT --instance-termination-action STOP \
    --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
    --boot-disk-size 100GB --boot-disk-type pd-balanced \
    --metadata install-nvidia-driver=True ;;
start)
  gcloud compute instances start "$VM" --zone "$ZONE" ;;
stop)
  gcloud compute instances stop "$VM" --zone "$ZONE" ;;
setup)
  gcloud compute scp --zone "$ZONE" "$HERE/cloud/cpgpt_vm_setup.sh" "$VM:~/"
  "${SSH[@]}" "bash ~/cpgpt_vm_setup.sh 2>&1 | tee ~/cpgpt_setup.log | grep -v -i warn | tail -40" ;;
upload)
  # small files only: heads.py + the data it needs (not meth.f32); beta input is built on the VM
  # from the Xena download (see launch / cpgpt_data.sh). Y.f32 is ~49 MB.
  "${SSH[@]}" "mkdir -p ~/cpgpt/input ~/cpgpt/main_exp/data ~/cpgpt/main_exp/reps"
  gcloud compute scp --zone "$ZONE" "$C/embed_cpgpt.py" "$HERE/cloud/cpgpt_vm_setup.sh" "$VM:~/cpgpt/"
  gcloud compute scp --zone "$ZONE" "$M/heads.py" "$M/mx_data.py" "$VM:~/cpgpt/main_exp/"
  gcloud compute scp --zone "$ZONE" "$M"/data/{samples.csv,targets.csv,genes.csv,shapes.txt,Y.f32} "$VM:~/cpgpt/main_exp/data/"
  ;;
launch)
  # detached driver: setup -> embed -> heads -> DONE -> poweroff; relaunched at boot after a preemption
  gcloud compute scp --zone "$ZONE" "$HERE/cloud/cpgpt_driver.sh" "$VM:~/cpgpt/driver.sh"
  "${SSH[@]}" "mkdir -p ~/cpgpt/main_exp/cpgpt"
  gcloud compute scp --zone "$ZONE" "$C/embed_cpgpt.py" "$C/expected_md5.txt" "$HERE/cloud/cpgpt_vm_setup.sh" "$HERE/cloud/cpgpt_data.sh" "$VM:~/cpgpt/"
  gcloud compute scp --zone "$ZONE" "$C/prepare_input.py" "$VM:~/cpgpt/main_exp/cpgpt/"
  gcloud compute instances add-metadata "$VM" --zone "$ZONE" \
    --metadata-from-file startup-script="$HERE/cloud/cpgpt_startup.sh"
  "${SSH[@]}" "cd ~/cpgpt && pgrep -af '^bash (.*/)?driver.sh' && exit 1; touch RUN_PENDING; \
    setsid nohup bash driver.sh > /dev/null 2>&1 < /dev/null & sleep 5; tail -3 ~/cpgpt/driver.log" ;;
status)
  # works whether the VM is running or (after DONE/FAILED/preemption) stopped
  st=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)")
  echo "VM $VM ($ZONE): $st"
  [ "$st" = RUNNING ] && "${SSH[@]}" "cd ~/cpgpt; for f in DONE FAILED CURRENT_STEP; do [ -f \$f ] && echo \"\$f: \$(head -1 \$f)\"; done; \
    grep -v -i warn driver.log | tail -15; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" || true ;;
download)
  # VM must be running: ./cloud/cpgpt.sh start first if it powered itself off (then stop again)
  mkdir -p "$C/out" "$M/reps"
  gcloud compute scp --zone "$ZONE" --recurse "$VM:~/cpgpt/out/*" "$VM:~/cpgpt/driver.log" "$VM:~/cpgpt/versions.txt" "$C/out/"
  gcloud compute scp --zone "$ZONE" --recurse "$VM:~/cpgpt/main_exp/results_cpgpt" "$M/"
  cp "$C/out/cpgpt100m.npy" "$M/reps/cpgpt100m.npy"
  cp "$C/out/cpgpt100m_samples.txt" "$M/reps/cpgpt100m_samples.txt"
  ls -l "$C/out" "$M/results_cpgpt"/* ;;
delete)
  gcloud compute instances delete "$VM" --zone "$ZONE" ;;
*)
  sed -n '2,12p' "$0"; exit 1 ;;
esac

#!/usr/bin/env bash
# CpGPT2M fine-tuning on the on-demand L4 VM (laptop side). VM/ZONE can be overridden (fallback zone).
#   ./cloud/cpgpt_ft.sh start|stop|status
#   ./cloud/cpgpt_ft.sh upload      # code + small CpG candidate files -> ~/cpgpt/main_exp/cpgpt_ft/
#   ./cloud/cpgpt_ft.sh ssh 'cmd'   # run a command on the VM
#   ./cloud/cpgpt_ft.sh download    # ~/cpgpt/ft/{runs,*.json,*.tsv,*.npy,logs} -> main_exp/cpgpt_ft/vm/
set -euo pipefail
VM="${VM:-cpgpt-gpu-od}"
ZONE="${ZONE:-us-central1-c}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
F="$HERE/main_exp/cpgpt_ft"
case "${1:-}" in
start) gcloud compute instances start "$VM" --zone "$ZONE" ;;
stop) gcloud compute instances stop "$VM" --zone "$ZONE" ;;
status) gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)" ;;
upload)
  gcloud compute ssh "$VM" --zone "$ZONE" --command "mkdir -p ~/cpgpt/main_exp/cpgpt_ft ~/cpgpt/ft"
  gcloud compute scp --zone "$ZONE" "$F"/{prep_inputs.py,ft_cpgpt.py,score_ft.py,run_grid.sh,cpg_candidates.tsv,window_union_probes.txt.gz} \
    "$VM:~/cpgpt/main_exp/cpgpt_ft/" ;;
ssh) shift; gcloud compute ssh "$VM" --zone "$ZONE" --command "$*" ;;
download)
  mkdir -p "$F/vm"
  gcloud compute ssh "$VM" --zone "$ZONE" --command "cd ~/cpgpt/ft && tar czf /tmp/ft_out.tgz --exclude='*.pt' --exclude=work runs logs *.json *.tsv *.npy 2>/dev/null; ls -la /tmp/ft_out.tgz"
  gcloud compute scp --zone "$ZONE" "$VM:/tmp/ft_out.tgz" "$F/vm/"
  tar xzf "$F/vm/ft_out.tgz" -C "$F/vm" && rm "$F/vm/ft_out.tgz" ;;
*) sed -n 2,7p "$0"; exit 1 ;;
esac

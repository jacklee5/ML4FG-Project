#!/usr/bin/env bash
# Run geneEXPLORER on a Google Cloud Spot VM. Run each step from your Mac, in order:
#   ./cloud/gcp.sh create     # create the Spot VM (starts billing)
#   ./cloud/gcp.sh setup      # install R + packages on the VM (~20-40 min, once)
#   ./cloud/gcp.sh upload     # copy code + preprocessed data to the VM
#   ./cloud/gcp.sh run        # start both full runs in the background on the VM
#   ./cloud/gcp.sh status     # check progress
#   ./cloud/gcp.sh download   # copy results back to geneEXPLORER/cloud_results/
#   ./cloud/gcp.sh delete     # delete VM + disk (stops billing) -- don't forget!
#   ./cloud/gcp.sh reset      # clear chunks/results/logs from a failed run (asks first)
# If the Spot VM is pre-empted: ./cloud/gcp.sh start, then ./cloud/gcp.sh run (resumes from saved chunks).
set -euo pipefail

VM="${VM:-geneexplorer}"
ZONE="${ZONE:-us-central1-a}"
MACHINE="${MACHINE:-n2d-highmem-16}"   # 16 vCPU, 128 GB
CORES="${CORES:-16}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
G="$HERE/geneEXPLORER"
SSH=(gcloud compute ssh "$VM" --zone "$ZONE" --command)

case "${1:-}" in
create)
  gcloud compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE" \
    --provisioning-model SPOT --instance-termination-action STOP \
    --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
    --boot-disk-size 50GB --boot-disk-type pd-balanced ;;
start)
  gcloud compute instances start "$VM" --zone "$ZONE" ;;
setup)
  gcloud compute scp "$HERE/cloud/setup_vm.sh" "$VM:~/" --zone "$ZONE"
  "${SSH[@]}" "bash ~/setup_vm.sh" ;;
upload)
  # Code + annotation files + preprocessed data (skips the 13.7 GB preprocessing step on the VM)
  "${SSH[@]}" "mkdir -p ~/geneEXPLORER"
  gcloud compute scp --zone "$ZONE" \
    "$G"/*.r "$G"/hg19_promoter.txt "$G"/Homo_sapiens.gene_info "$G"/purity_CPE_BRCA.csv \
    "$G"/BRCA.data.Rdata "$G"/probe.per.promoter_BRCA.Rdata "$VM:~/geneEXPLORER/"
  # empty placeholders so the script's download step is skipped
  "${SSH[@]}" "cd ~/geneEXPLORER && touch HumanMethylation450_BRCA HiSeqV2_BRCA" ;;
run)
  M=function.study.name.download_files.SEQ_genome_trial_geneEXPLORE_save_train.r
  # setsid + </dev/null fully detach the job, so ssh returns at once and a dropped connection can't stop it
  # SPLITS picks which runs, one after another (default: both original runs); e.g. SPLITS=tumor ./cloud/gcp.sh run
  JOBS=""
  for s in ${SPLITS:-random purity}; do JOBS="$JOBS GENEEXPLORE_CORES=$CORES GENEEXPLORE_SPLIT=$s Rscript $M > run_full_$s.log 2>&1;"; done
  # AUTO_STOP=1 shuts the VM down when the runs end (stops compute billing; the disk and results are kept)
  [ "${AUTO_STOP:-0}" = 1 ] && JOBS="$JOBS sudo poweroff"
  "${SSH[@]}" "cd ~/geneEXPLORER && setsid nohup sh -c '$JOBS' < /dev/null > /dev/null 2>&1 &"
  echo "started; check with: $0 status" ;;
reset)
  # Remove chunk checkpoints, results and logs from a failed run so the next run starts fresh.
  # Uploaded code and data are kept. Lists everything and asks before deleting.
  "${SSH[@]}" "cd ~/geneEXPLORER && ls -d *.chunks *.train.models.Rdata run_full_*.log 2>/dev/null || echo '(nothing to remove)'"
  read -r -p "Delete the files listed above on the VM? [y/N] " ans
  [ "$ans" = y ] && "${SSH[@]}" "cd ~/geneEXPLORER && rm -rf *.chunks *.train.models.Rdata run_full_*.log && echo removed" || echo "nothing deleted" ;;
status)
  "${SSH[@]}" "cd ~/geneEXPLORER && pgrep -f '[s]ave_train.r' >/dev/null && echo RUNNING || echo 'not running'; for f in run_full_*.log; do [ -f \$f ] && echo \"\$f:\" && grep -E '^chunk|^finished|Error' \$f | tail -2; done; free -g | head -2" ;;
download)
  mkdir -p "$G/cloud_results"
  gcloud compute scp --zone "$ZONE" --recurse "$VM:~/geneEXPLORER/*.train.models.Rdata" "$VM:~/geneEXPLORER/run_full_*.log" "$G/cloud_results/"
  ls -l "$G/cloud_results" ;;
delete)
  gcloud compute instances delete "$VM" --zone "$ZONE" ;;
*)
  sed -n '2,12p' "$0"; exit 1 ;;
esac

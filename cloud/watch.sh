#!/usr/bin/env bash
# Live status dashboard for the geneEXPLORER Spot VM. Run from your Mac:
#   ./cloud/watch.sh            # refresh every 120 s
#   INTERVAL=60 ./cloud/watch.sh
# Shows VM state, a progress bar per run, memory/CPU, and pops a macOS notification
# when the VM stops (e.g. Spot preemption) or a run finishes/fails. Ctrl-C to quit.
VM="${VM:-geneexplorer}"
ZONE="${ZONE:-us-central1-a}"
INTERVAL="${INTERVAL:-120}"

B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'

notify() { osascript -e "display notification \"$1\" with title \"geneEXPLORER VM\" sound name \"Glass\"" 2>/dev/null; }

bar() {  # bar <done> <total>
  local done=$1 total=$2 width=30 filled pct
  [ "$total" -gt 0 ] || total=1
  filled=$(( done * width / total )); pct=$(( done * 100 / total ))
  printf '['; printf '%*s' "$filled" '' | tr ' ' '#'; printf '%*s' $(( width - filled )) '' | tr ' ' '.'
  printf '] %3d%%  (%d/%d chunks)' "$pct" "$done" "$total"
}

# Runs on the VM: prints one key=value line per fact
REMOTE='cd ~/geneEXPLORER 2>/dev/null || exit 0
pgrep -f "[s]ave_train.r" >/dev/null && echo "proc=running" || echo "proc=idle"   # [s] so pgrep never matches this ssh command itself
for run in random purity; do
  f=run_full_$run.log; [ -f $f ] || { echo "$run=absent"; continue; }
  total=$(grep -m1 "^training" $f | sed -E "s/.* in ([0-9]+) chunks.*/\1/")
  done=$(grep -cE "^chunk [0-9]+/[0-9]+ (saved|already saved)" $f)
  fin=$(grep -c "^finished" $f); err=$(grep -c "^Error" $f)
  failed=$(grep -E "^chunk .* saved:" $f | sed -E "s/.*genes, ([0-9]+) failed.*/\1/" | awk "{s+=\$1} END{print s+0}")
  last=$(grep -E "^chunk .* saved:" $f | tail -1 | sed -E "s/.*failed, //")
  echo "$run=${done:-0},${total:-0},$fin,$err,$failed,$last"
done
echo "mem=$(free -g | awk "/Mem:/{print \$3\"/\"\$2}")"
echo "load=$(awk "{print \$1}" /proc/loadavg) on $(nproc) vCPU"'

prev_state=""; prev_random=""; prev_purity=""   # plain vars: macOS bash 3.2 has no associative arrays
while true; do
  state=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)" 2>/dev/null)
  [ -n "$state" ] || state="NOT FOUND"
  clear
  printf "${B}geneEXPLORER on %s${N}  ${D}(%s, refresh %ss, %s)${N}\n\n" "$VM" "$ZONE" "$INTERVAL" "$(date +%T)"
  case "$state" in
    RUNNING) printf "VM:      ${G}● RUNNING${N}\n" ;;
    TERMINATED|STOPPED|SUSPENDED) printf "VM:      ${R}● %s${N}  -> ./cloud/gcp.sh start && ./cloud/gcp.sh run\n" "$state" ;;
    *) printf "VM:      ${Y}● %s${N}\n" "$state" ;;
  esac
  if [ -n "$prev_state" ] && [ "$prev_state" = RUNNING ] && [ "$state" != RUNNING ]; then
    notify "VM is now $state (Spot preemption?). Restart with gcp.sh start + run."
  fi
  prev_state=$state

  if [ "$state" = RUNNING ]; then
    out=$(gcloud compute ssh "$VM" --zone "$ZONE" --command "$REMOTE" 2>/dev/null)
    if [ -z "$out" ]; then
      printf "\n${Y}Could not reach the VM over SSH (still booting?)${N}\n"
    else
      proc=$(sed -n 's/^proc=//p' <<<"$out")
      [ "$proc" = running ] && printf "R:       ${G}training${N}\n" || printf "R:       ${D}idle${N}\n"
      printf "Memory:  %s GB used   Load: %s\n\n" "$(sed -n 's/^mem=//p' <<<"$out")" "$(sed -n 's/^load=//p' <<<"$out")"
      for run in random purity; do
        v=$(sed -n "s/^$run=//p" <<<"$out")
        printf "${B}%-7s${N}  " "$run"
        if [ "$v" = absent ] || [ -z "$v" ]; then printf "${D}not started${N}\n"; continue; fi
        IFS=, read -r done total fin err failed last <<<"$v"
        if [ "$err" -gt 0 ]; then status="${R}ERROR${N}"
        elif [ "$failed" -gt 0 ] && [ "$fin" -gt 0 ]; then status="${R}FAILED: $failed genes failed${N}"
        elif [ "$failed" -gt 0 ]; then status="${R}in progress, $failed genes failed so far${N}"
        elif [ "$fin" -gt 0 ]; then status="${G}finished, 0 failed${N}"
        else status="${Y}in progress${N}"; fi
        bar "$done" "$total"; printf "  %b" "$status"
        [ -n "$last" ] && printf "  ${D}last chunk %s${N}" "$last"
        printf "\n"
        key="$fin,$err,$([ "$failed" -gt 0 ] && echo f)"
        pv="prev_$run"
        if [ -n "${!pv}" ] && [ "${!pv}" != "$key" ]; then
          if [ "$err" -gt 0 ]; then notify "$run run hit an ERROR"
          elif [ "$failed" -gt 0 ]; then notify "$run run: $failed genes failed"
          elif [ "$fin" -gt 0 ]; then notify "$run run finished, 0 failed"; fi
        fi
        printf -v "$pv" '%s' "$key"
      done
    fi
  fi
  printf "\n${D}Ctrl-C to quit. Remember ./cloud/gcp.sh delete when done.${N}\n"
  sleep "$INTERVAL"
done

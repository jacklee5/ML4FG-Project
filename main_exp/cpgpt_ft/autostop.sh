#!/bin/bash
# VM side: power off after 30 consecutive idle minutes (no training/scoring job) or a 10 h hard cap.
cd ~/cpgpt/ft
end=$(( $(date +%s) + 10*3600 )); idle=0
while [ $(date +%s) -lt $end ] && [ $idle -lt 30 ]; do
  if pgrep -f "ft_cpgpt.py|score_ft.py|run_grid.sh" > /dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 60
done
echo "$(date) autostop (idle=$idle)" >> logs/autostop.log; sync; sudo poweroff

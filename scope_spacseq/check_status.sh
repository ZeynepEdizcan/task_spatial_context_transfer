#!/usr/bin/env bash
# Status of every guide in guides.txt. Run from ~/SCOPE:  bash check_status.sh
M="no_change technical_duplicate mean_shift ct_mean_shift ridge_expression cellina steamboat spatialprop"
LOG=log/run_all_guides.log
cur=$(grep "=====" "$LOG" 2>/dev/null | tail -1 | awk '{print $2}')
grep -q "ALL DONE" "$LOG" 2>/dev/null && cur=""
: > /tmp/scope_status.txt
while read -r g; do
  [ -z "$g" ] && continue
  d=results/scope_lm01/$g; note=""
  if [ "$g" = "$cur" ]; then
    s=running; note="now at: $(ls -t $d/logs/*.log 2>/dev/null | head -1 | xargs -r basename | sed 's/\.log$//')"
  elif [ ! -d "$d" ]; then
    s=pending
  elif [ ! -d "$d/solution.anndata.zarr" ]; then
    s=skipped; note="split: $(grep -h 'Error' $d/logs/process_dataset.log 2>/dev/null | tail -1 | cut -c1-70)"
  else
    miss=""; for m in $M; do [ -d "$d/pred_$m.anndata.zarr" ] || miss="$miss $m"; done
    if [ -z "$miss" ]; then s=done; else s=incomplete; note="missing:$miss"; fi
  fi
  printf "%-14s %-11s %s\n" "$g" "$s" "$note" | tee -a /tmp/scope_status.txt
done < guides.txt
echo; echo "summary:"; awk '{print $2}' /tmp/scope_status.txt | sort | uniq -c

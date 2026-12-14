#!/usr/bin/env bash
# Run the paper's runs listed in scripts/paper_runs.txt, one after the other.
#
#   bash scripts/run_all.sh                 # all 110 runs
#   bash scripts/run_all.sh main            # only the runs of one block: main, ablations, distillation,
#                                          # fdla-base, topologies, diagnostics or cost
#   bash scripts/run_all.sh "" cifar10      # every run whose line contains "cifar10"
#
# A run whose log already holds the final statistics is skipped, so the script can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
BLOCK="${1:-}"
FILTER="${2:-}"
PY="${PYTHON:-python}"

block=""
while read -r line; do
  case "$line" in
    "# block: "*) block="${line#\# block: }"; continue ;;
    ""|"#"*) continue ;;
  esac
  [ -n "$BLOCK" ] && [ "$block" != "$BLOCK" ] && continue
  [ -n "$FILTER" ] && [[ "$line" != *"$FILTER"* ]] && continue
  read -r method task alpha ratio seed variant <<< "$line"
  log="${OUT_ROOT:-runs}/${method}_${task}_a${alpha}_r${ratio}_s${seed}_${variant}/stdout.log"
  if [ -f "$log" ] && grep -q "= Statistics =" "$log"; then
    echo "done   $method $task $alpha $ratio $seed $variant"; continue
  fi
  echo "start  $method $task $alpha $ratio $seed $variant  ($(date '+%F %T'))"
  bash "scripts/run_${method}.sh" "$task" "$alpha" "$ratio" "$seed" "$variant" > /dev/null 2>&1 \
    || echo "FAILED $method $task $alpha $ratio $seed $variant (see $log)"
done < scripts/paper_runs.txt
"$PY" scripts/summarize.py

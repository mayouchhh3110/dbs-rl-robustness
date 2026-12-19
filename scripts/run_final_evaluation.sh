#!/usr/bin/env bash
# Final blind-seed evaluation. Do not inspect 101-103 until hyperparameters are frozen.
# Run from DBS-Gym root AFTER run_final_training.sh.
set -euo pipefail
RUNROOT='data/FINAL_BIOE70077'
LOGS="$RUNROOT/train_logs"
OUT="$RUNROOT/evaluation_logs"
mkdir -p "$OUT"
if [[ ! -f dbs_burst_loss_stable.py ]]; then echo 'ERROR: missing dbs_burst_loss_stable.py' >&2; exit 2; fi
for SEED in 20 21 22; do
  STANDARD=$(cat "$LOGS/standard_seed${SEED}_steps65536.path")
  ROBUST=$(cat "$LOGS/burst_seed${SEED}_steps65536.path")
  if [[ ! -f "$STANDARD" || ! -f "$ROBUST" ]]; then echo "ERROR: missing trained models for seed $SEED" >&2; exit 3; fi
  LOGFILE="$OUT/paired_trainseed${SEED}.log"
  DONEFILE="$OUT/paired_trainseed${SEED}.path"
  if [[ -f "$DONEFILE" ]] && [[ -f "$(cat "$DONEFILE")" ]]; then
    echo "SKIP finished train seed $SEED"; continue
  fi
  echo "=== EVALUATING independent training seed $SEED with unseen simulation seeds 101,102,103 ==="
  python -u dbs_burst_loss_stable.py --mode evaluate \
    --standard-model "$STANDARD" --robust-model "$ROBUST" \
    --eval-seeds 101 102 103 --eval-episode-units 900 \
    --drop-fraction 0.20 --burst-lengths 10 25 \
    2>&1 | tee -a "$LOGFILE"
  RESULT=$(grep '^EVALUATION_SAVED=' "$LOGFILE" | tail -n 1 | cut -d= -f2-)
  if [[ -z "$RESULT" || ! -f "$RESULT" ]]; then echo "ERROR: missing evaluation csv for seed $SEED" >&2; exit 4; fi
  echo "$RESULT" > "$DONEFILE"
done

echo "EVALUATION_COMPLETE: submit the three CSV paths below to ChatGPT for paired analysis."
for SEED in 20 21 22; do cat "$OUT/paired_trainseed${SEED}.path"; done

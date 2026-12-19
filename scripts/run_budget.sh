#!/usr/bin/env bash
# BIOE70077 - budget control: SAME frozen protocol, 4x the training budget (262,144 steps),
# both arms, training seeds 20-24. Resumable: just run it again if it stops.
#   bash run_budget.sh
# The two arms train in parallel (two CPU processes) to halve the wall-clock time.
set -uo pipefail

if [[ ! -f environment/env_configs/env0.py || ! -f dbs_burst_loss_stable.py || ! -f ext_common.py ]]; then
  echo 'ERROR: run from the DBS-Gym root, with ext_common.py and the updated dbs_burst_loss_stable.py.' >&2; exit 2
fi
grep -q -- '--checkpoint-freq' dbs_burst_loss_stable.py || { echo 'ERROR: copy the updated dbs_burst_loss_stable.py from the kit first.' >&2; exit 2; }
if command -v caffeinate >/dev/null 2>&1; then caffeinate -dimsu -w $$ & fi

RUNROOT='data/FINAL_BIOE70077'
LOGS="$RUNROOT/budget_logs"
mkdir -p "$LOGS" "$RUNROOT/extended"
MASTER="$LOGS/budget_master.log"
STEPS=262144
SEEDS="${SEEDS:-20 21 22 23 24}"
SEEDS_ALL="${SEEDS_ALL:-$SEEDS}"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER"; }

python dbs_burst_loss_stable.py --mode check >> "$MASTER"

train_stream() {   # $1 = variant; trains all seeds of one arm one after another
  local VARIANT=$1
  for SEED in $SEEDS; do
    local JOB="${VARIANT}_seed${SEED}_steps${STEPS}"
    local PATHFILE="$LOGS/$JOB.path" LOGFILE="$LOGS/$JOB.log"
    if [[ -f "$PATHFILE" ]] && [[ -f "$(cat "$PATHFILE")" ]]; then log "SKIP $JOB (done)"; continue; fi
    log "START $JOB"
    python -u dbs_burst_loss_stable.py --mode train \
      --variant "$VARIANT" --seed "$SEED" --timesteps "$STEPS" \
      --n-steps 512 --batch-size 128 --n-epochs 4 \
      --learning-rate 0.0001 --target-kl 0.02 \
      --train-drop-fraction 0.20 --train-burst-length 10 \
      --checkpoint-freq 32768 --output "$RUNROOT/budget_runs" >> "$LOGFILE" 2>&1
    local MODEL
    MODEL=$(grep '^MODEL_SAVED=' "$LOGFILE" | tail -n 1 | cut -d= -f2-)
    if [[ -n "$MODEL" && -f "$MODEL" ]] && python - "$MODEL" "$STEPS" <<'PY'
import sys, json
from pathlib import Path
c = json.loads((Path(sys.argv[1]).parent / 'config.json').read_text())
assert int(c.get('finished_steps', -1)) == int(sys.argv[2]) and not c.get('interrupted')
PY
    then echo "$MODEL" > "$PATHFILE"; log "FINISHED $JOB"
    else log "ERROR $JOB incomplete - run the script again to retrain it"; fi
  done
}

log "STEP 1/3 training (both arms in parallel, seeds $SEEDS, $STEPS steps)"
train_stream standard & P1=$!
train_stream burst & P2=$!
wait $P1 $P2
for SEED in $SEEDS; do for V in standard burst; do
  [[ -f "$LOGS/${V}_seed${SEED}_steps${STEPS}.path" ]] || { log "ERROR: ${V} seed ${SEED} missing. Run the script again."; exit 3; }
done; done

log "STEP 2/3 main paired evaluation (sim seeds 101-103, intact / 10 / 25-step bursts)"
for SEED in $SEEDS; do
  DONEFILE="$LOGS/paired_trainseed${SEED}.path"; LOGFILE="$LOGS/paired_trainseed${SEED}.log"
  if [[ -f "$DONEFILE" ]] && [[ -f "$(cat "$DONEFILE")" ]]; then log "SKIP eval seed $SEED"; continue; fi
  python -u dbs_burst_loss_stable.py --mode evaluate \
    --standard-model "$(cat "$LOGS/standard_seed${SEED}_steps${STEPS}.path")" \
    --robust-model "$(cat "$LOGS/burst_seed${SEED}_steps${STEPS}.path")" \
    --eval-seeds 101 102 103 --eval-episode-units 900 --drop-fraction 0.20 --burst-lengths 10 25 \
    --output "$RUNROOT/budget_evaluations" >> "$LOGFILE" 2>&1
  RESULT=$(grep '^EVALUATION_SAVED=' "$LOGFILE" | tail -n 1 | cut -d= -f2-)
  [[ -n "$RESULT" && -f "$RESULT" ]] || { log "ERROR evaluating seed $SEED - see $LOGFILE"; exit 4; }
  echo "$RESULT" > "$DONEFILE"; log "EVALUATED seed $SEED"
done

log "STEP 3/3 learning curves, action-hold and zero-imputation controls"
python -u budget_experiments.py --part all --train-seeds $SEEDS_ALL >> "$LOGS/budget_experiments.log" 2>&1 || { log "ERROR budget_experiments - see $LOGS/budget_experiments.log"; exit 5; }

log "ANALYSIS"
python -u analyze_all.py 2>&1 | tee -a "$MASTER"
ZIP="$HOME/Desktop/${ZIPNAME:-resultats_budget.zip}"; rm -f "$ZIP"
zip -qr "$ZIP" "$RUNROOT" -i "*.csv" "*.json" "*.log" "*.txt" "*.path" "*.pdf" "*.png" "*.md"
log "ALL DONE. Send this file: $ZIP ($(du -h "$ZIP" | cut -f1))"

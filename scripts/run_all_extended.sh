#!/usr/bin/env bash
# BIOE70077 - extended study, ONE command, resumable.
#   bash run_all_extended.sh
# Run from the DBS-Gym root with the dbs-gym conda env active.
# If it stops for any reason, just run the same command again: finished work is skipped.
#
# Steps (most important first):
#   1. train seeds 23-29, standard + burst, EXACT frozen protocol (65,536 steps)   ~7-9 h
#   2. main paired evaluation of seeds 23-29 on sim seeds 101-103                  ~2.5 h
#   3. mechanism controls: constant amplitudes, held random actions (no PPO)       ~40 min
#   4. zero vs LOCF imputation, all 20 agents                                      ~2 h
#   5. PPO action-repeat control, all 20 agents                                    ~2 h
#   6. learning curves from saved checkpoints                                      ~1.5 h
#   7. analysis: tables + figures                                                  ~1 min
set -uo pipefail

if [[ ! -f environment/env_configs/env0.py || ! -f dbs_burst_loss_stable.py || ! -f dbs_signal_loss.py ]]; then
  echo 'ERROR: run from the DBS-Gym root (dbs_burst_loss_stable.py and dbs_signal_loss.py must be here).' >&2
  exit 2
fi

# Keep the Mac awake for as long as this script runs (macOS only).
if command -v caffeinate >/dev/null 2>&1; then caffeinate -dimsu -w $$ & fi

RUNROOT='data/FINAL_BIOE70077'
LOGS="$RUNROOT/train_logs"
EVLOGS="$RUNROOT/evaluation_logs"
EXT="$RUNROOT/extended"
mkdir -p "$LOGS" "$EVLOGS" "$EXT"
MASTER="$EXT/master.log"
STEPS=65536
NEW_SEEDS="23 24 25 26 27 28 29"
ALL_SEEDS="20 21 22 $NEW_SEEDS"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER"; }

if [[ ! -f "$EXT/environment_snapshot.txt" ]]; then
  {
    echo "captured_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "python=$(python --version 2>&1)"
    echo "system=$(uname -a)"
    echo "cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
    echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  } > "$EXT/environment_snapshot.txt"
  python -m pip freeze > "$EXT/requirements_pinned.txt"
fi

python dbs_burst_loss_stable.py --mode check | tee -a "$MASTER"

# ---------------------------------------------------------------- 1. training
log "STEP 1/7 training seeds $NEW_SEEDS (frozen protocol, $STEPS steps)"
for SEED in $NEW_SEEDS; do
  for VARIANT in standard burst; do
    JOB="${VARIANT}_seed${SEED}_steps${STEPS}"
    PATHFILE="$LOGS/$JOB.path"; LOGFILE="$LOGS/$JOB.log"
    if [[ -f "$PATHFILE" ]] && [[ -f "$(cat "$PATHFILE")" ]]; then
      log "SKIP $JOB (done)"; continue
    fi
    log "START $JOB"
    python -u dbs_burst_loss_stable.py --mode train \
      --variant "$VARIANT" --seed "$SEED" --timesteps "$STEPS" \
      --n-steps 512 --batch-size 128 --n-epochs 4 \
      --learning-rate 0.0001 --target-kl 0.02 \
      --train-drop-fraction 0.20 --train-burst-length 10 \
      2>&1 | tee -a "$LOGFILE"
    MODEL=$(grep '^MODEL_SAVED=' "$LOGFILE" | tail -n 1 | cut -d= -f2-)
    if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then log "ERROR no model for $JOB - see $LOGFILE"; exit 3; fi
    if ! python - "$MODEL" "$STEPS" <<'PY'
import sys, json
from pathlib import Path
c = json.loads((Path(sys.argv[1]).parent / 'config.json').read_text())
assert int(c.get('finished_steps', -1)) == int(sys.argv[2]), 'partial run'
assert not c.get('interrupted'), 'interrupted run'
print('TRAINING_BUDGET_CONFIRMED', c['finished_steps'], 'elapsed_s', c.get('elapsed_seconds'))
PY
    then log "ERROR $JOB incomplete (interrupted?). Just run the script again: it will retrain this job."; exit 3; fi
    echo "$MODEL" > "$PATHFILE"
    log "FINISHED $JOB -> $MODEL"
  done
done

printf 'training_variant,seed,steps,model_path,log_path\n' > "$RUNROOT/model_manifest_all.csv"
for SEED in $ALL_SEEDS; do for VARIANT in standard burst; do
  P="$LOGS/${VARIANT}_seed${SEED}_steps${STEPS}.path"
  [[ -f "$P" ]] && printf '%s,%s,%s,%s,%s\n' "$VARIANT" "$SEED" "$STEPS" "$(cat "$P")" "$LOGS/${VARIANT}_seed${SEED}_steps${STEPS}.log" >> "$RUNROOT/model_manifest_all.csv"
done; done

# ------------------------------------------------------- 2. main evaluation
log "STEP 2/7 main paired evaluation of seeds $NEW_SEEDS"
for SEED in $NEW_SEEDS; do
  DONEFILE="$EVLOGS/paired_trainseed${SEED}.path"; LOGFILE="$EVLOGS/paired_trainseed${SEED}.log"
  if [[ -f "$DONEFILE" ]] && [[ -f "$(cat "$DONEFILE")" ]]; then log "SKIP eval seed $SEED (done)"; continue; fi
  STANDARD=$(cat "$LOGS/standard_seed${SEED}_steps${STEPS}.path")
  ROBUST=$(cat "$LOGS/burst_seed${SEED}_steps${STEPS}.path")
  log "EVAL training seed $SEED"
  python -u dbs_burst_loss_stable.py --mode evaluate \
    --standard-model "$STANDARD" --robust-model "$ROBUST" \
    --eval-seeds 101 102 103 --eval-episode-units 900 \
    --drop-fraction 0.20 --burst-lengths 10 25 \
    --output "$RUNROOT/evaluations" \
    2>&1 | tee -a "$LOGFILE"
  RESULT=$(grep '^EVALUATION_SAVED=' "$LOGFILE" | tail -n 1 | cut -d= -f2-)
  if [[ -z "$RESULT" || ! -f "$RESULT" ]]; then log "ERROR evaluation of seed $SEED"; exit 4; fi
  echo "$RESULT" > "$DONEFILE"
done

# ------------------------------------------------- 3-6. extended experiments
for PART in controls zeros repeat curves; do
  log "STEP extended part: $PART"
  python -u extended_experiments.py --part "$PART" --train-seeds $ALL_SEEDS 2>&1 | tee -a "$EXT/$PART.log"
  if [[ ${PIPESTATUS[0]} -ne 0 ]]; then log "ERROR in part $PART - see $EXT/$PART.log (rerun the script to resume)"; exit 5; fi
done

# ------------------------------------------------------------- 7. analysis
log "STEP 7/7 analysis"
python -u analyze_all.py 2>&1 | tee -a "$MASTER"

# Small archive of everything the analysis needs (no models, no LFP .npz).
ZIP="$HOME/Desktop/resultats_etendus.zip"
rm -f "$ZIP"
zip -qr "$ZIP" "$RUNROOT" -i "*.csv" "*.json" "*.log" "*.txt" "*.path" "*.pdf" "*.png"
log "ALL DONE. Send this file: $ZIP ($(du -h "$ZIP" | cut -f1))"

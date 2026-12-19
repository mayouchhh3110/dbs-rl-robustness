#!/usr/bin/env bash
# BIOE70077 final preregistered training batch: 3 independent seeds x 2 conditions.
# Run from DBS-Gym checkout: bash run_final_training.sh
set -euo pipefail

if [[ ! -f environment/env_configs/env0.py || ! -f dbs_burst_loss_stable.py || ! -f dbs_signal_loss.py || ! -f reproduce_env0_fast.py ]]; then
  echo 'ERROR: run from DBS-Gym root. Keep dbs_burst_loss_stable.py, dbs_signal_loss.py and reproduce_env0_fast.py there.' >&2
  exit 2
fi

RUNROOT='data/FINAL_BIOE70077'
LOGS="$RUNROOT/train_logs"
mkdir -p "$LOGS"
STEPS=65536

if [[ ! -f "$RUNROOT/repository_snapshot.txt" ]]; then
  {
    echo "captured_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "python=$(python --version 2>&1)"
    echo "system=$(uname -a)"
    echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo 'git_status_begin'; git status --short 2>/dev/null || true; echo 'git_status_end'
  } > "$RUNROOT/repository_snapshot.txt"
  python -m pip freeze > "$RUNROOT/requirements_pinned.txt"
fi

# Unit checks for the dropout model, no simulator startup required.
python dbs_burst_loss_stable.py --mode check

printf 'training_variant,seed,steps,model_path,log_path\n' > "$RUNROOT/model_manifest.csv"
for SEED in 20 21 22; do
  for VARIANT in standard burst; do
    JOB="${VARIANT}_seed${SEED}_steps${STEPS}"
    PATHFILE="$LOGS/$JOB.path"
    LOGFILE="$LOGS/$JOB.log"
    if [[ -f "$PATHFILE" ]] && [[ -f "$(cat "$PATHFILE")" ]]; then
      echo "SKIP completed $JOB: $(cat "$PATHFILE")"
    else
      echo "=== START $JOB ==="
      python -u dbs_burst_loss_stable.py --mode train \
        --variant "$VARIANT" --seed "$SEED" --timesteps "$STEPS" \
        --n-steps 512 --batch-size 128 --n-epochs 4 \
        --learning-rate 0.0001 --target-kl 0.02 \
        --train-drop-fraction 0.20 --train-burst-length 10 \
        2>&1 | tee -a "$LOGFILE"
      MODEL=$(grep '^MODEL_SAVED=' "$LOGFILE" | tail -n 1 | cut -d= -f2-)
      if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
        echo "ERROR: no confirmed model checkpoint from $JOB; inspect $LOGFILE" >&2
        exit 3
      fi
      python - "$MODEL" "$STEPS" <<'PY_CHECK'
import sys,json
from pathlib import Path
model_path=Path(sys.argv[1])
config=json.loads((model_path.parent/'config.json').read_text())
actual=int(config.get('finished_steps',-1))
assert actual == int(sys.argv[2]), f'Partial run ({actual} steps), not valid for final matched budget'
assert not config.get('interrupted'), 'Run interrupted; do not treat as completed'
print('TRAINING_BUDGET_CONFIRMED',actual)
PY_CHECK
      echo "$MODEL" > "$PATHFILE"
      echo "=== FINISHED $JOB: $MODEL ==="
    fi
    printf '%s,%s,%s,%s,%s\n' "$VARIANT" "$SEED" "$STEPS" "$(cat "$PATHFILE")" "$LOGFILE" >> "$RUNROOT/model_manifest.csv"
  done
done

echo "ALL_TRAININGS_COMPLETED=$RUNROOT/model_manifest.csv"
echo "NEXT: bash run_final_evaluation.sh"

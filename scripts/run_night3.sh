#!/usr/bin/env bash
# BIOE70077 - night 3. ONE command, resumable:
#   nohup bash run_night3.sh > run_night3.out 2>&1 &
# Part A (~3 h): persistence-aware PPO, 10 seeds, same 65,536 environment steps, + evaluation.
# Part B (~10 h): 4x-budget control extended from 5 to 10 seeds per arm (seeds 25-29), + evaluation,
#                 then the full analysis and resultats_nuit3.zip on the Desktop.
set -uo pipefail
if [[ ! -f environment/env_configs/env0.py || ! -f train_persistent.py || ! -f run_budget.sh ]]; then
  echo 'ERROR: run from the DBS-Gym root with the night-3 kit files copied there.' >&2; exit 2
fi
if command -v caffeinate >/dev/null 2>&1; then caffeinate -dimsu -w $$ & fi
RUNROOT='data/FINAL_BIOE70077'; PL="$RUNROOT/persistent_logs"; mkdir -p "$PL"
MASTER="$PL/night3_master.log"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER"; }

pstream() {   # trains the persistent agents for the seeds given as arguments, one after another
  for S in "$@"; do
    if [[ -f "$PL/repeat8_seed$S.path" ]] && [[ -f "$(cat "$PL/repeat8_seed$S.path")" ]]; then log "SKIP persistent seed $S"; continue; fi
    log "START persistent seed $S"
    python -u train_persistent.py --mode train --seed "$S" >> "$PL/repeat8_seed$S.log" 2>&1
    if [[ -f "$PL/repeat8_seed$S.path" ]]; then log "FINISHED persistent seed $S"; else log "ERROR persistent seed $S - run again"; fi
  done
}
log "PART A1: persistence-aware PPO training (two in parallel)"
pstream 20 22 24 26 28 & P1=$!
pstream 21 23 25 27 29 & P2=$!
wait $P1 $P2
log "PART A2: persistence-aware PPO evaluation"
python -u train_persistent.py --mode evaluate >> "$PL/persistent_eval.log" 2>&1 || { log "ERROR persistent evaluation - see $PL/persistent_eval.log"; exit 3; }
log "PART A done"

log "PART B: 4x budget, seeds 25-29 (then analysis + zip)"
SEEDS="25 26 27 28 29" SEEDS_ALL="20 21 22 23 24 25 26 27 28 29" ZIPNAME="resultats_nuit3.zip" bash run_budget.sh
log "NIGHT 3 FINISHED"

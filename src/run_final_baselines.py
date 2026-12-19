"""Independent final OFF, Random and HF-DBS controls, with raw data.
Run from DBS-Gym root after placing the protocol kit files there:
    python run_final_baselines.py
No reinforcement-learning training is performed.
"""
from __future__ import annotations
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from dbs_burst_loss_stable import evaluate_one

class RandomPolicy:
    """Reference: amplitude sampled U[-5,5] at every DBS action."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(int(seed))
    def predict(self, observation, deterministic=True):
        return np.array([self.rng.uniform(-1.0, 1.0)], dtype=np.float32), None

class HFPolicy:
    """Positive constant +5 physical DBS amplitude (normalised action 1)."""
    def predict(self, observation, deterministic=True):
        return np.array([1.0], dtype=np.float32), None

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--eval-seeds', nargs='+', type=int, default=[101,102,103])
    ap.add_argument('--eval-episode-units', type=float, default=900.0)
    ap.add_argument('--neurons', type=int, default=64)
    ap.add_argument('--output', type=Path, default=Path('data/FINAL_BIOE70077/baselines'))
    args=ap.parse_args()
    if args.eval_episode_units<=90: ap.error('Eval episode must be longer than 90 units.')
    args.output.mkdir(parents=True, exist_ok=True)
    out=args.output/f'{datetime.now():%Y%m%d_%H%M%S}_off_hf_random'
    out.mkdir(exist_ok=False)
    n_steps=int(args.eval_episode_units / .9)
    zeros=np.zeros(n_steps,dtype=bool)
    rows=[]
    for seed in args.eval_seeds:
        for name,policy in [
            ('OFF', None), ('Random',RandomPolicy(270000+seed)), ('HF-DBS',HFPolicy())]:
            rows.append(evaluate_one(seed, name, policy, zeros, args, out))
    by_seed={x['seed']:x['beta_power'] for x in rows if x['condition']=='OFF'}
    for x in rows:
        x['beta_percent_of_OFF'] = 100*x['beta_power']/by_seed[x['seed']]
    with (out/'evaluation.csv').open('w', newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)
    (out/'config.json').write_text(json.dumps({
        'conditions':['OFF','Random','HF-DBS'],
        'random_actions_physical':'uniform[-5,5] independently each step',
        'random_rng_seed':'270000 + evaluation seed',
        'eval_seeds':args.eval_seeds,'neurons':args.neurons,
        'eval_episode_units':args.eval_episode_units,
        'metrics':'Same evaluation_one physics, LFP and PSD calculation as matched PPO conditions.',
        'metric_caution':'Percentage normalization is paired to each OFF seed; original paper Table 1 uses a different normalization.'
    },indent=2),encoding='utf-8')
    for name in ['OFF','Random','HF-DBS']:
        sub=[x for x in rows if x['condition']==name]
        print(f'{name:<8}: beta%OFF={np.mean([x["beta_percent_of_OFF"] for x in sub]):.2f}%, '
              f'mean|u|={np.mean([x["mean_absolute_stimulation"] for x in sub]):.3f}',flush=True)
    print(f'BASELINE_SAVED={out / "evaluation.csv"}',flush=True)

if __name__=='__main__':
    main()

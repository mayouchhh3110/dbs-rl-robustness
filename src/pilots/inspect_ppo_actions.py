"""Inspect saved PPO stimulation traces from dbs_signal_loss.py (no simulator, no training).

Use:
  python inspect_ppo_actions.py --folder data/robustness/20261210_191537_467854_evaluation

It reads existing *loss*.npz files and prints stimulation variability and
paired differences between full-signal and packet-loss runs. Does not overwrite files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def summarize(path: Path):
    with np.load(path, allow_pickle=False) as arr:
        u = np.asarray(arr['physical_amplitudes'], dtype=float)
        drops = np.asarray(arr['drop_events'], dtype=int) if 'drop_events' in arr else None
    if u.size == 0:
        raise ValueError(f'No stimulation values in {path}')
    metrics = {
        'n': len(u), 'mean': np.mean(u), 'std': np.std(u),
        'min': np.min(u), 'max': np.max(u),
        'p10': np.percentile(u, 10), 'p90': np.percentile(u, 90),
        'near_max': 100*np.mean(u >= 4.5),
        'step_change': np.mean(np.abs(np.diff(u))) if len(u) > 1 else np.nan,
    }
    return u, drops, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    base = args.folder
    traces = {}
    print('SAVED-ACTION DIAGNOSTIC (no training, no simulation)')
    print(f'Folder: {base}')
    print('mean/std/min/max and 10-90% range are PHYSICAL DBS amplitudes (0 to 5).')
    print('near_max = fraction of actions with physical amplitude >= 4.5.')
    print()
    for kind in ('standard', 'robust'):
        for loss in (0, 20):
            f = base / f'seed{args.seed}_{kind}_loss{loss}.npz'
            if not f.exists():
                print(f'MISSING: {f}')
                continue
            u, dropped, m = summarize(f)
            traces[(kind, loss)] = u
            print(f'{kind:>8} loss={loss:2d}%: n={m["n"]:4d}, '
                  f'mean={m["mean"]:.3f}, std={m["std"]:.3f}, '
                  f'min={m["min"]:.3f}, max={m["max"]:.3f}, '
                  f'p10-p90=[{m["p10"]:.3f}, {m["p90"]:.3f}], '
                  f'near_max={m["near_max"]:.1f}%, '
                  f'mean_step_change={m["step_change"]:.3f}', flush=True)
            if dropped is not None and len(dropped):
                print(f'         observed packet drops={np.count_nonzero(dropped)}/{len(dropped)}')
    print()
    for kind in ('standard', 'robust'):
        if (kind,0) in traces and (kind,20) in traces:
            a, b = traces[(kind,0)], traces[(kind,20)]
            n = min(len(a),len(b))
            print(f'{kind:>8}: mean absolute action difference between 0% and 20% '
                  f'loss trajectories = {np.mean(np.abs(a[:n]-b[:n])):.3f} '
                  '(descriptive; neural trajectories can diverge).')
    print('\nINTERPRETATION: small action std, narrow p10-p90, and high near_max suggest '
          'near-constant stimulation. High variability alone does not prove that '
          'actions appropriately respond to beta dynamics.')


if __name__ == '__main__':
    main()

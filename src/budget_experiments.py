"""Budget control (post-hoc, declared as such): the same protocol with 4x the training budget.

Run from the DBS-Gym root after run_budget.sh has trained the agents (it calls this script):
  python budget_experiments.py --part curves    # checkpoints every 32,768 steps, intact, sim seed 101
  python budget_experiments.py --part repeat    # final agents, intact observations, action held 25 decisions
  python budget_experiments.py --part zeros     # final agents, 25-step bursts, zero imputation

Question: does PPO beat random stimulation with more training, and do the dropout,
persistence and imputation effects found at 65,536 steps hold for better-trained agents?
Both arms receive the same larger budget, so the comparison stays matched.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import ext_common as C

BUDGET = 262_144
CKPT_EVERY = 32_768
VARIANT_LABEL = {'standard': 'standard', 'burst': 'robust'}
LOGS = C.ROOT / 'budget_logs'
OUT = C.EXT / 'budget'


def model_path(variant: str, seed: int) -> Path:
    p = LOGS / f'{variant}_seed{seed}_steps{BUDGET}.path'
    if not p.exists():
        raise FileNotFoundError(f'{p} missing: train this seed first (bash run_budget.sh)')
    mp = Path(p.read_text().strip())
    if not mp.exists():
        raise FileNotFoundError(mp)
    return mp


def agents(seeds):
    for t in seeds:
        for v in ('standard', 'burst'):
            try:
                yield t, v, model_path(v, t)
            except FileNotFoundError as e:
                print(f'SKIP {v} seed {t}: {e}', flush=True)


def part_curves(args):
    folder = OUT / 'curves'
    C.write_config(folder, {'status': 'POST-HOC budget control: learning curve to 262,144 steps',
                            'checkpoint_every': CKPT_EVERY, 'observations': 'intact',
                            'eval_seeds': args.curve_seeds, 'train_seeds': args.train_seeds})
    intact = np.zeros(C.n_decisions(), dtype=bool)
    for t, v, final in agents(args.train_seeds):
        for steps in range(CKPT_EVERY, BUDGET + 1, CKPT_EVERY):
            ck = final if steps == BUDGET else final.parent / f'{v}_seed{t}_{steps}_steps.zip'
            if not ck.exists():
                print(f'  missing checkpoint {ck}; skipped', flush=True)
                continue
            model = None
            for s in args.curve_seeds:
                key = f'{VARIANT_LABEL[v]}_train{t}_step{steps}_seed{s}'
                if (folder / f'{key}.json').exists():
                    continue
                model = model or C.load_ppo(ck)
                pol = C.PPOPolicy(model)
                C.cached_episode(folder, key, {'family': 'budget_curve', 'method': VARIANT_LABEL[v],
                                               'train_seed': t, 'param': steps, 'sim_seed': s, 'checkpoint': str(ck)},
                                 lambda f, s=s, pol=pol: C.run_episode(s, pol, intact, 'locf', f))


def part_repeat(args):
    folder = OUT / 'repeat'
    C.write_config(folder, {'status': 'POST-HOC budget control: action held 25 decisions, intact observations',
                            'k': 25, 'eval_seeds': args.eval_seeds, 'train_seeds': args.train_seeds})
    intact = np.zeros(C.n_decisions(), dtype=bool)
    for t, v, final in agents(args.train_seeds):
        model = C.load_ppo(final)
        for s in args.eval_seeds:
            pol = C.RepeatAction(C.PPOPolicy(model), 25)
            C.cached_episode(folder, f'{VARIANT_LABEL[v]}_train{t}_repeat25_seed{s}',
                             {'family': 'budget_repeat', 'method': VARIANT_LABEL[v], 'train_seed': t,
                              'param': 25, 'sim_seed': s},
                             lambda f, s=s, pol=pol: C.run_episode(s, pol, intact, 'locf', f))


def part_zeros(args):
    from dbs_burst_loss_stable import schedule
    folder = OUT / 'zeros'
    C.write_config(folder, {'status': 'POST-HOC budget control: zero imputation, 25-step bursts',
                            'masks': 'identical to the main evaluation (schedule())',
                            'eval_seeds': args.eval_seeds, 'train_seeds': args.train_seeds})
    n = C.n_decisions()
    for t, v, final in agents(args.train_seeds):
        pol = C.PPOPolicy(C.load_ppo(final))
        for s in args.eval_seeds:
            mask = schedule(n, C.LOSS_FRACTION, 25, s)
            C.cached_episode(folder, f'{VARIANT_LABEL[v]}_train{t}_burst25_zeros_seed{s}',
                             {'family': 'budget_zeros', 'method': VARIANT_LABEL[v], 'train_seed': t,
                              'burst': 25, 'sim_seed': s},
                             lambda f, s=s, mask=mask: C.run_episode(s, pol, mask, 'zeros', f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', required=True, choices=['curves', 'repeat', 'zeros', 'all'])
    ap.add_argument('--train-seeds', type=int, nargs='+', default=list(range(20, 30)))
    ap.add_argument('--eval-seeds', type=int, nargs='+', default=C.EVAL_SEEDS)
    ap.add_argument('--curve-seeds', type=int, nargs='+', default=[101])
    args = ap.parse_args()
    if not Path('dbs_signal_loss.py').exists():
        ap.error('Run from the DBS-Gym root.')
    import torch
    torch.set_num_threads(1)
    for p in (['curves', 'repeat', 'zeros'] if args.part == 'all' else [args.part]):
        print(f'===== BUDGET PART {p} =====', flush=True)
        globals()[f'part_{p}'](args)


if __name__ == '__main__':
    main()

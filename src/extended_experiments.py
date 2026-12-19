"""Extended experiments (post-hoc, declared as such in the paper).

Run from the DBS-Gym root, inside the dbs-gym conda env. Every part is resumable.

  python extended_experiments.py --part controls   # constant amplitudes + held random actions (no PPO)
  python extended_experiments.py --part zeros      # zero vs LOCF imputation, all agents, all eval seeds
  python extended_experiments.py --part repeat     # PPO with intact observations but actions held k steps
  python extended_experiments.py --part curves     # learning curves from the saved training checkpoints
  python extended_experiments.py --part all

Questions answered (see paper, Section "Mechanism analysis"):
  Q1  Does temporal persistence of stimulation, by itself, lower beta power?   -> controls, repeat
  Q2  Is the paradoxical gain under observation loss specific to LOCF?        -> zeros
  Q3  Does the scaled PPO baseline learn above the Random reference, and when? -> curves
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import ext_common as C

CONSTANTS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]   # normalised; x5 = physical amplitude
HOLD_K = [1, 5, 10, 25, 50]                            # held-random re-draw period
REPEAT_K = [10, 25]                                    # PPO action-hold period (k=1 is the main 'intact' run)
CURVE_STEPS = [8192, 16384, 32768, 49152, 65536]
BURSTS = [10, 25]
VARIANT_LABEL = {'standard': 'standard', 'burst': 'robust'}   # training name -> evaluation name


def available_train_seeds(requested):
    ok = []
    for s in requested:
        try:
            C.model_path('standard', s); C.model_path('burst', s)
            ok.append(s)
        except FileNotFoundError as e:
            print(f'SKIP training seed {s}: {e}', flush=True)
    return ok


def part_controls(args):
    folder = C.EXT / 'controls'
    C.write_config(folder, {
        'status': 'POST-HOC mechanism control (no learning)',
        'question': 'Does temporally persistent stimulation lower beta independently of PPO?',
        'constant_normalised_amplitudes': CONSTANTS,
        'held_random_periods_k': HOLD_K,
        'held_random_rng_seed': '270000 + evaluation seed (k=1 reproduces the Random reference exactly)',
        'eval_seeds': args.eval_seeds, 'eval_units': C.EVAL_UNITS, 'neurons': C.NEURONS})
    n = C.n_decisions()
    intact = np.zeros(n, dtype=bool)
    for s in args.eval_seeds:
        print(f'CONTROLS sim seed {s}', flush=True)
        for a in CONSTANTS:
            C.cached_episode(folder, f'const_{a:+.2f}_seed{s}',
                             {'family': 'constant', 'param': a, 'sim_seed': s},
                             lambda f, a=a, s=s: C.run_episode(s, C.Constant(a), intact, 'locf', f))
        for k in HOLD_K:
            C.cached_episode(folder, f'heldrandom_k{k}_seed{s}',
                             {'family': 'held_random', 'param': k, 'sim_seed': s},
                             lambda f, k=k, s=s: C.run_episode(s, C.HeldRandom(k, 270000 + s), intact, 'locf', f))


def _ppo_loop(args, folder, per_model):
    from dbs_burst_loss_stable import schedule  # noqa: F401  (import check)
    for t in available_train_seeds(args.train_seeds):
        for variant in ('standard', 'burst'):
            model = C.load_ppo(C.model_path(variant, t))
            per_model(folder, t, VARIANT_LABEL[variant], model)


def part_zeros(args):
    from dbs_burst_loss_stable import schedule
    folder = C.EXT / 'zeros'
    C.write_config(folder, {
        'status': 'POST-HOC exploratory, extends the single-seed pilot to all agents and eval seeds',
        'question': 'Is the beta change under observation loss specific to LOCF imputation?',
        'imputation': 'all-zero window for every lost decision; LOCF counterpart = main evaluation',
        'masks': 'dbs_burst_loss_stable.schedule(): identical masks to the main evaluation',
        'burst_lengths': BURSTS, 'loss_fraction': C.LOSS_FRACTION,
        'train_seeds': args.train_seeds, 'eval_seeds': args.eval_seeds, 'model_weights_changed': False})
    n = C.n_decisions()

    def per_model(folder, t, label, model):
        pol = C.PPOPolicy(model)
        for s in args.eval_seeds:
            for L in BURSTS:
                mask = schedule(n, C.LOSS_FRACTION, L, s)
                C.cached_episode(folder, f'{label}_train{t}_burst{L}_zeros_seed{s}',
                                 {'family': 'zeros', 'method': label, 'train_seed': t,
                                  'burst': L, 'sim_seed': s},
                                 lambda f, s=s, mask=mask: C.run_episode(s, pol, mask, 'zeros', f))
    _ppo_loop(args, folder, per_model)


def part_repeat(args):
    folder = C.EXT / 'repeat'
    C.write_config(folder, {
        'status': 'POST-HOC mechanism control',
        'question': 'With INTACT observations, does holding the PPO action for k decisions reproduce '
                    'the effect of observation bursts?',
        'periods_k': REPEAT_K, 'note': 'k=1 equals the main intact evaluation',
        'train_seeds': args.train_seeds, 'eval_seeds': args.eval_seeds})
    n = C.n_decisions()
    intact = np.zeros(n, dtype=bool)

    def per_model(folder, t, label, model):
        for s in args.eval_seeds:
            for k in REPEAT_K:
                pol = C.RepeatAction(C.PPOPolicy(model), k)
                C.cached_episode(folder, f'{label}_train{t}_repeat{k}_seed{s}',
                                 {'family': 'repeat', 'method': label, 'train_seed': t,
                                  'param': k, 'sim_seed': s},
                                 lambda f, s=s, pol=pol: C.run_episode(s, pol, intact, 'locf', f))
    _ppo_loop(args, folder, per_model)


def part_curves(args):
    folder = C.EXT / 'curves'
    C.write_config(folder, {
        'status': 'POST-HOC learning-curve evaluation of checkpoints saved during the frozen training runs',
        'checkpoint_steps': CURVE_STEPS, 'observations': 'intact',
        'eval_seeds': args.curve_seeds,
        'note': '65536 = final model (ppo_last.zip); doubles as a determinism check against the main evaluation'})
    n = C.n_decisions()
    intact = np.zeros(n, dtype=bool)
    for t in available_train_seeds(args.train_seeds):
        for variant in ('standard', 'burst'):
            final = C.model_path(variant, t)
            for steps in CURVE_STEPS:
                ck = final if steps == 65536 else final.parent / f'{variant}_seed{t}_{steps}_steps.zip'
                if not ck.exists():
                    print(f'  missing checkpoint {ck}; skipped', flush=True)
                    continue
                model = None
                for s in args.curve_seeds:
                    key = f'{VARIANT_LABEL[variant]}_train{t}_step{steps}_seed{s}'
                    if (folder / f'{key}.json').exists():
                        continue
                    model = model or C.load_ppo(ck)
                    pol = C.PPOPolicy(model)
                    C.cached_episode(folder, key,
                                     {'family': 'curve', 'method': VARIANT_LABEL[variant], 'train_seed': t,
                                      'param': steps, 'sim_seed': s, 'checkpoint': str(ck)},
                                     lambda f, s=s, pol=pol: C.run_episode(s, pol, intact, 'locf', f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', required=True, choices=['controls', 'zeros', 'repeat', 'curves', 'all'])
    ap.add_argument('--train-seeds', type=int, nargs='+', default=list(range(20, 30)))
    ap.add_argument('--eval-seeds', type=int, nargs='+', default=C.EVAL_SEEDS)
    ap.add_argument('--curve-seeds', type=int, nargs='+', default=[101])
    ap.add_argument('--torch-threads', type=int, default=1)
    args = ap.parse_args()
    if not Path('environment/env_configs/env0.py').exists() or not Path('dbs_signal_loss.py').exists():
        ap.error('Run from the DBS-Gym root (next to dbs_signal_loss.py and dbs_burst_loss_stable.py).')
    import torch
    torch.set_num_threads(args.torch_threads)
    parts = ['controls', 'zeros', 'repeat', 'curves'] if args.part == 'all' else [args.part]
    for p in parts:
        print(f'===== PART {p} =====', flush=True)
        globals()[f'part_{p}'](args)
        print(f'===== DONE {p} =====', flush=True)


if __name__ == '__main__':
    main()

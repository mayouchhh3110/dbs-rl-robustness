"""Persistence-aware PPO (post-hoc, exploratory): build action persistence into the controller.

Motivation (from our own results): holding a trained policy's action for many decisions lowered
beta power far more than the policy achieved on its own. Here the policy CHOOSES an amplitude only
every k decisions and it is held in between, during training and evaluation (action repeat /
frame skip). Everything else is the frozen protocol: same environment, reward, PPO settings and
the SAME number of environment steps (65,536), so the comparison with standard PPO is matched in
interaction and compute. Each PPO "step" is one choice = k environment decisions; the reward of a
choice is the MEAN of its k step rewards, so the reward scale per PPO step is unchanged.

Run from the DBS-Gym root (dbs-gym env):
  python train_persistent.py --mode train --seed 20            # one agent (about 14 CPU minutes)
  python train_persistent.py --mode evaluate --seeds 20 21 ... # held-out patients 101-103
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

K = 8                      # decisions per choice; 65,536 / 8 = 8,192 PPO steps = 16 rollouts of 512
ENV_STEPS = 65_536
ROOT = Path('data/FINAL_BIOE70077')
LOGS = ROOT / 'persistent_logs'


def make_action_repeat(env, k):
    import gymnasium as gym

    class ActionRepeat(gym.Wrapper):
        """Apply the chosen action for k decisions; return the mean reward and the last observation."""
        def __init__(self, env, k):
            super().__init__(env)
            self.k = int(k)

        def step(self, action):
            total, n = 0.0, 0
            for _ in range(self.k):
                obs, r, terminated, truncated, info = self.env.step(action)
                total += float(r)
                n += 1
                if terminated or truncated:
                    break
            return obs, total / n, terminated, truncated, info

    return ActionRepeat(env, k)


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from dbs_signal_loss import make_env, ScaleReward
    torch.set_num_threads(1)
    LOGS.mkdir(parents=True, exist_ok=True)
    out = ROOT / 'persistent_runs' / f'{datetime.now():%Y%m%d_%H%M%S_%f}_repeat{K}_seed{args.seed}'
    out.mkdir(parents=True)
    ppo_steps = ENV_STEPS // K
    cfg = {'variant': f'persistent_repeat{K}', 'seed': args.seed, 'env_steps_budget': ENV_STEPS,
           'ppo_steps': ppo_steps, 'action_repeat_k': K, 'reward_per_choice': 'mean of the k step rewards',
           'neurons': 64, 'episode_units': 5000.0, 'reward_scale': 1e-4,
           'n_steps': 512, 'batch_size': 128, 'n_epochs': 4, 'learning_rate': 1e-4,
           'target_kl': 0.02, 'clip_range': 0.2, 'status': 'POST-HOC exploratory'}
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    print(f'OUTPUT_FOLDER={out}', flush=True)
    t0 = time.perf_counter()
    env = ScaleReward(make_action_repeat(make_env(64, args.seed, 5000.0), K), 1e-4)
    model = PPO('MlpPolicy', env, n_steps=512, batch_size=128, n_epochs=4, learning_rate=1e-4,
                target_kl=0.02, clip_range=0.2, verbose=1, device='cpu', seed=args.seed)
    cb = CheckpointCallback(save_freq=1024, save_path=str(out), name_prefix=f'repeat{K}_seed{args.seed}')
    interrupted = False
    try:
        model.learn(total_timesteps=ppo_steps, callback=cb)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        model.save(str(out / 'ppo_last'))
        env.close()
    cfg.update({'finished_ppo_steps': model.num_timesteps, 'interrupted': interrupted,
                'elapsed_seconds': round(time.perf_counter() - t0, 2)})
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    print(f'MODEL_SAVED={out / "ppo_last.zip"}', flush=True)
    if not interrupted and model.num_timesteps == ppo_steps:
        (LOGS / f'repeat{K}_seed{args.seed}.path').write_text(str(out / 'ppo_last.zip'))
        print('TRAINING_BUDGET_CONFIRMED', model.num_timesteps * K, 'env steps', flush=True)


def evaluate(args):
    import ext_common as C
    from dbs_burst_loss_stable import schedule
    folder = C.EXT / 'persistent'
    C.write_config(folder, {'status': 'POST-HOC exploratory: persistence-aware PPO',
                            'k': K, 'eval_seeds': C.EVAL_SEEDS,
                            'conditions': {'persistent_intact': 'trained k=8 policy, intact obs.',
                                           'persistent_burst25': 'same, 20% loss in 25-step bursts, LOCF',
                                           'standard_hold8': 'standard 65,536-step policy, intact obs., action held 8 decisions'}})
    n = C.n_decisions()
    intact = np.zeros(n, dtype=bool)
    for t in args.seeds:
        p = LOGS / f'repeat{K}_seed{t}.path'
        if not p.exists():
            print(f'SKIP seed {t}: not trained', flush=True)
            continue
        pers = C.load_ppo(Path(p.read_text().strip()))
        std = C.load_ppo(C.model_path('standard', t))
        for s in C.EVAL_SEEDS:
            mask = schedule(n, C.LOSS_FRACTION, 25, s)
            jobs = [('persistent_intact', pers, intact), ('persistent_burst25', pers, mask),
                    ('standard_hold8', std, intact)]
            for name, model, m in jobs:
                pol = C.RepeatAction(C.PPOPolicy(model), K)
                C.cached_episode(folder, f'{name}_train{t}_seed{s}',
                                 {'family': 'persistent', 'condition': name, 'train_seed': t, 'sim_seed': s},
                                 lambda f, s=s, pol=pol, m=m: C.run_episode(s, pol, m, 'locf', f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['train', 'evaluate'], required=True)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20, 30)))
    args = ap.parse_args()
    if not Path('dbs_signal_loss.py').exists():
        ap.error('Run from the DBS-Gym root.')
    if args.mode == 'train':
        if args.seed is None:
            ap.error('--seed is required for training')
        train(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()

"""Resume a short DBS-Gym PPO *diagnostic* from saved policy weights.

Run in DBS-Gym root with reproduce_env0_fast.py in the same directory.
Example:
  python continue_ppo.py \
    --model data/reproduction_env0/20261210_153642_412506_train/ppo_seed10.zip \
    --more-steps 2048

This does NOT recreate the original environment trajectory or optimizer rollouts
exactly; it reloads trained parameters and continues with a fresh training env.
Never treat this as an exact paper reproduction.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from reproduce_env0_fast import make_env


class TrainingRewardScale(gym.RewardWrapper):
    """Training-only reward scaling; do not use it during evaluation."""
    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return float(reward) * self.scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Existing PPO .zip path')
    parser.add_argument('--more-steps', type=int, default=2048,
                        help='ADDITIONAL environment steps (SB3 rounds to full rollouts)')
    parser.add_argument('--neurons', type=int, choices=[64, 512], default=64)
    parser.add_argument('--episode-units', type=float, default=180.)
    parser.add_argument('--train-seed', type=int, default=10)
    parser.add_argument('--reward-scale', type=float, default=1e-4)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path('data/reproduction_env0'))
    args = parser.parse_args()
    if args.more_steps <= 0 or args.reward_scale <= 0 or args.episode_units <= 0:
        parser.error('more-steps, reward-scale, and episode-units must be > 0')
    if not args.model.is_file():
        parser.error(f'Model not found: {args.model}')
    if not Path('environment/env_configs/env0.py').is_file():
        parser.error('Run from the DBS-Gym root directory')
    # Check known run metadata to catch accidental incompatible continuation.
    parent_config = args.model.parent / 'config.json'
    parent_meta = {}
    if parent_config.exists():
        parent_meta = json.loads(parent_config.read_text(encoding='utf-8'))
        for key, current in [
            ('neurons', args.neurons), ('episode_units', args.episode_units),
            ('train_seed', args.train_seed), ('training_only_reward_scale', args.reward_scale),
        ]:
            if key in parent_meta and parent_meta[key] != current:
                parser.error(f'Incompatible original run: {key} was {parent_meta[key]!r}, got {current!r}')
    else:
        parser.error('Original config.json not found next to the model. Cannot verify matching training settings.')

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f'{datetime.now():%Y%m%d_%H%M%S_%f}_continued_train'
    out.mkdir(exist_ok=False)
    torch.set_num_threads(args.torch_threads)
    base = make_env(args.neurons, args.train_seed, args.episode_units)
    env = TrainingRewardScale(base, args.reward_scale)
    model = None
    interrupted = False
    start = time.perf_counter()
    try:
        model = PPO.load(str(args.model), env=env, device='cpu')
        previous_steps = int(model.num_timesteps)
        print(f'Loaded PPO after {previous_steps} steps (saved weights).', flush=True)
        print(f'Continuing for {args.more_steps} additional steps.', flush=True)
        checkpoints = CheckpointCallback(
            save_freq=512,
            save_path=str(out),
            name_prefix='ppo_continued_checkpoint',
        )
        try:
            model.learn(total_timesteps=args.more_steps, callback=checkpoints,
                        reset_num_timesteps=False)
        except KeyboardInterrupt:
            interrupted = True
            print('Interrupted: saving current model.', flush=True)
        finally:
            model.save(str(out / 'ppo_continued'))
            print(f'Saved {out / "ppo_continued.zip"}', flush=True)
        metadata = dict(
            source_model=str(args.model), source_training_steps=previous_steps,
            cumulative_training_steps=int(model.num_timesteps),
            additional_steps_requested=args.more_steps,
            training_reward_scale=args.reward_scale,
            neurons=args.neurons, episode_units=args.episode_units,
            train_seed=args.train_seed, torch_threads=args.torch_threads,
            elapsed_seconds=round(time.perf_counter() - start, 1),
            interrupted=interrupted, platform=platform.platform(),
            note='Diagnostic continuation from weights in a newly reset env; not an exact trajectory resume.',
        )
        (out / 'continuation_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(f'Training summary saved in {out / "continuation_config.json"}', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()

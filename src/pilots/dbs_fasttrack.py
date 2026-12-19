"""DBS-Gym fast-track: diagnose episode reset cost before more PPO training.

Place beside reproduce_env0_fast.py in the ROOT of the original DBS-Gym
repository. Use the existing conda environment `dbs-gym`.

FIRST RUN (no training, one environment reset only):
    python dbs_fasttrack.py --mode benchmark

ONLY IF BENCHMARK SHOWS A REASONABLE STEP RATE:
    python dbs_fasttrack.py --mode train --timesteps 8192

Optional: continue from a previously saved PPO, preserving its step count:
    python dbs_fasttrack.py --mode train --timesteps 8192 --from-model PATH/ppo.zip

Evaluate a *saved* model with the prior 180-unit/3-seed protocol:
    python dbs_fasttrack.py --mode evaluate --model PATH/ppo.zip

This is a diagnostic, not yet a paper-faithful PPO reproduction. The experimental
change is longer training episodes (5000 simulated units vs our earlier 180),
which avoids repeated expensive transient initialization. We have deliberately
kept the observation window (130) and transient length (200) unchanged.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from reproduce_env0_fast import make_env, evaluate


class ScaleTrainingReward(gym.RewardWrapper):
    """Scale ONLY the reward reported to PPO, not the evaluation metric."""
    def __init__(self, env, factor: float):
        super().__init__(env)
        self.factor = factor

    def reward(self, reward):
        return float(reward) * self.factor


def output_dir(base: Path, mode: str) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{mode}_fasttrack"
    out.mkdir(exist_ok=False)
    return out


def benchmark(args):
    if args.bench_steps >= int(args.episode_units / 0.9):
        raise SystemExit('For benchmarking, choose --bench-steps smaller than one complete episode.')
    print('BENCHMARK ONLY: no PPO training and no model modification.', flush=True)
    print(f'Environment: {args.neurons} neurons, {args.episode_units} episode units, '
          '130 observation counts and 200 transient units.', flush=True)
    print('Timing first environment creation (includes its initial transient)...', flush=True)
    start = time.perf_counter()
    env = make_env(args.neurons, args.seed, args.episode_units)
    init_seconds = time.perf_counter() - start
    print(f'INITIALISATION_SECONDS={init_seconds:.2f}', flush=True)
    try:
        # The original SpatialKuramoto constructor has ALREADY done the reset.
        # Do not reset again: that would incur another costly transient.
        action = np.array([0.0], dtype=np.float32)
        t0 = time.perf_counter()
        rewards = []
        for i in range(args.bench_steps):
            _, r, done, truncated, _ = env.step(action)
            rewards.append(float(r))
            if done or truncated:
                raise RuntimeError('Episode finished early; rerun with fewer --bench-steps.')
        step_seconds = time.perf_counter() - t0
        print(f'STEP_SECONDS_FOR_{args.bench_steps}={step_seconds:.2f}', flush=True)
        print(f'STEPS_PER_SECOND_WITHOUT_RESETS={args.bench_steps / step_seconds:.1f}', flush=True)
        print(f'AVG_RAW_REWARD={np.mean(rewards):.3f}', flush=True)
        out = output_dir(args.output, 'benchmark')
        measured = {
            'mode': 'single_initialisation_no_training_benchmark',
            'neurons': args.neurons,
            'episode_units': args.episode_units,
            'transient_units': 200,
            'observation_counts': 130,
            'seed': args.seed,
            'initialisation_seconds': round(init_seconds, 3),
            'steps_sampled': args.bench_steps,
            'step_seconds': round(step_seconds, 3),
            'steps_per_second_without_resets': round(args.bench_steps / step_seconds, 3),
            'mean_raw_reward': round(float(np.mean(rewards)), 4),
            'note': 'Benchmarks simulator stepping with fixed zero stimulation; does not benchmark PPO training.'
        }
        (out / 'benchmark.json').write_text(json.dumps(measured, indent=2), encoding='utf-8')
        print(f'BENCHMARK_SAVED={out / "benchmark.json"}', flush=True)
        print('Note: PPO neural-network optimisation may reduce the final training FPS.', flush=True)
        print('If initialization dominates, using longer episodes should reduce resets.', flush=True)
    finally:
        env.close()


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    torch.set_num_threads(args.torch_threads)
    out = output_dir(args.output, 'train')
    metadata = {
        'experiment_type': 'long_episode_ppo_diagnostic',
        'reason': 'Testing whether repeating a 200-unit transient every 200 actions dominates runtime',
        'neurons': args.neurons,
        'original_neurons': 512,
        'episode_units': args.episode_units,
        'previous_diagnostic_episode_units': 180,
        'upstream_episode_units': 5000,
        'observe_wind_counts': 130,
        'transient_state_len': 200,
        'training_reward_scale': args.reward_scale,
        'training_seed': args.seed,
        'timesteps_requested_this_run': args.timesteps,
        'resume_model': str(args.from_model) if args.from_model else None,
        'cpu_threads': args.torch_threads,
        'platform': platform.platform(),
        'caution': 'PPO results from this training horizon are not directly a reproduction of the original 512-neuron 500k-step result.'
    }
    print(f'Results: {out}', flush=True)
    print('Training with LONG episodes to reduce expensive transient resets.', flush=True)
    env = ScaleTrainingReward(make_env(args.neurons, args.seed, args.episode_units), args.reward_scale)
    model = None
    interrupted = False
    start = time.perf_counter()
    try:
        if args.from_model:
            if not args.from_model.is_file():
                raise SystemExit(f'Cannot find model: {args.from_model}')
            model = PPO.load(str(args.from_model), env=env, device='cpu')
            print(f'Continuing model with {model.num_timesteps} prior steps; '
                  'episode length is now explicitly changed.', flush=True)
        else:
            model = PPO('MlpPolicy', env, n_steps=128, verbose=1,
                        device='cpu', seed=args.seed)
            print('Starting clean PPO training run with matching scale and standard n_steps=128.', flush=True)
        checkpoint = CheckpointCallback(save_freq=2048, save_path=str(out),
                                        name_prefix='ppo_checkpoint')
        try:
            model.learn(total_timesteps=args.timesteps, callback=checkpoint,
                        reset_num_timesteps=(args.from_model is None))
        except KeyboardInterrupt:
            interrupted = True
            print('Keyboard interrupt received. Saving latest PPO parameters.', flush=True)
        finally:
            # Even if interrupted, make a named snapshot whenever a model exists.
            model.save(str(out / 'ppo_last'))
            print(f'MODEL_SAVED={out / "ppo_last.zip"}', flush=True)
    finally:
        env.close()
        metadata['elapsed_seconds'] = round(time.perf_counter() - start, 2)
        metadata['interrupted'] = interrupted
        if model is not None:
            metadata['cumulative_timesteps'] = int(model.num_timesteps)
        (out / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(f'CONFIG_SAVED={out / "config.json"}', flush=True)
    print('Important: optimisation logs are not sufficient to prove PPO controls beta power.', flush=True)
    print('Use --mode evaluate --model PATH/ppo_last.zip for actual OFF/HF/PPO comparisons.', flush=True)


def evaluate_saved(args):
    from stable_baselines3 import PPO
    if args.model is None or not args.model.is_file():
        raise SystemExit('Please provide an existing .zip file with --model PATH/ppo_last.zip')
    torch.set_num_threads(args.torch_threads)
    out = output_dir(args.output, 'evaluate')
    policy = PPO.load(str(args.model), device='cpu')
    # The imported evaluate method uses args.neurons, args.seeds,
    # args.episode_units and writes genuine episode-level data to the output folder.
    args.seeds = args.eval_seeds
    args.episode_units = args.eval_episode_units
    print(f'Paired evaluation at {args.eval_episode_units} episode units '
          f'for seeds {args.eval_seeds}.', flush=True)
    evaluate(args, out, policy=policy)
    (out / 'evaluation_metadata.json').write_text(json.dumps({
        'model_file': str(args.model), 'seeds': args.eval_seeds,
        'evaluation_episode_units': args.eval_episode_units,
        'model_neurons': args.neurons, 'evaluation_note': 'Diagnostic, not validated published Table 1 reproduction.'
    }, indent=2), encoding='utf-8')
    print(f'EVALUATION_SAVED={out / "evaluation.csv"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['benchmark', 'train', 'evaluate'], default='benchmark')
    p.add_argument('--neurons', type=int, choices=[64, 512], default=64)
    p.add_argument('--episode-units', type=float, default=5000)
    p.add_argument('--bench-steps', type=int, default=256)
    p.add_argument('--seed', type=int, default=10)
    p.add_argument('--timesteps', type=int, default=8192,
                   help='Additional steps when resuming, or total from scratch.')
    p.add_argument('--reward-scale', type=float, default=1e-4)
    p.add_argument('--torch-threads', type=int, default=1)
    p.add_argument('--from-model', type=Path)
    p.add_argument('--model', type=Path)
    p.add_argument('--eval-episode-units', type=float, default=180)
    p.add_argument('--eval-seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--output', type=Path, default=Path('data/reproduction_env0'))
    args = p.parse_args()
    if not Path('environment/env_configs/env0.py').is_file():
        p.error('Open the terminal from the ROOT of DBS-Gym.')
    if args.episode_units <= 0 or args.bench_steps <= 0 or args.timesteps <= 0:
        p.error('The episode length, benchmark steps and training steps must be positive.')
    if args.reward_scale <= 0 or args.torch_threads <= 0:
        p.error('Reward scale and CPU threads must be positive.')
    {'benchmark': benchmark, 'train': train, 'evaluate': evaluate_saved}[args.mode](args)


if __name__ == '__main__':
    main()

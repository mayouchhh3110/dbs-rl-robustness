"""Fast, training-free PPO critic diagnostic for the 64-neuron DBS-Gym project.

Run from the ORIGINAL DBS-Gym repository root (dbs-gym conda environment):

python diagnose_ppo_critic.py --model data/reproduction_env0/20261210_180756_925257_train_fasttrack/ppo_last.zip

ONE expensive simulator initialization; 128 steps; NO PPO optimization; original
model and experiment folders are left untouched. New CSV and JSON are saved.

Method: replicate SB3's on-policy 128-step generalized advantage estimation
(GAE-Lambda) on a fresh seeded rollout, using the SAME reward scaling as the
training experiment. This measures whether the critic's value estimates explain
its actual 128-step return targets. This is an exploratory new rollout, NOT a
historical recreation of the values in the preceding TensorBoard logs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from reproduce_env0_fast import make_env


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Same definition as stable_baselines3.common.utils.explained_variance."""
    var_y = float(np.var(y_true))
    if var_y == 0:
        return float("nan")
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def gae_targets(rewards: np.ndarray, values: np.ndarray, last_value: float,
                gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    """GAE for one continuous rollout, matching SB3 RolloutBuffer algorithm."""
    adv = np.zeros_like(rewards, dtype=np.float64)
    gae = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        next_value = last_value if i == len(rewards) - 1 else values[i + 1]
        delta = rewards[i] + gamma * next_value - values[i]
        gae = delta + gamma * gae_lambda * gae
        adv[i] = gae
    return adv, adv + values


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path, help='Saved PPO .zip file')
    p.add_argument('--steps', type=int, default=128, help='One PPO rollout: default n_steps=128')
    p.add_argument('--seed', type=int, default=11, help='Diagnostic seed, distinct from train/eval')
    p.add_argument('--neurons', type=int, choices=[64, 512], default=64)
    p.add_argument('--episode-units', type=float, default=5000.0)
    p.add_argument('--reward-scale', type=float, default=1e-4,
                   help='Training reward multiplier; NOT applied to scientific evaluation metrics')
    p.add_argument('--output', type=Path, default=Path('data/reproduction_env0'))
    args = p.parse_args()

    if not args.model.is_file():
        p.error(f'Model not found: {args.model}')
    if not Path('environment/env_configs/env0.py').is_file():
        p.error('Run this command from the DBS-Gym repository root.')
    if args.steps <= 1 or args.reward_scale <= 0 or args.episode_units <= 0:
        p.error('Need steps > 1 and positive reward scale and episode length.')
    max_steps = int(args.episode_units / 0.9)
    if args.steps >= max_steps:
        p.error(f'--steps must be smaller than one episode ({max_steps} actions), to avoid resets.')

    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = PPO.load(str(args.model), device='cpu')
    if tuple(model.observation_space.shape) != (1, 2340):
        p.error(f'Unexpected observation shape {model.observation_space.shape}; expected (1,2340).')

    metadata_path = args.model.parent / 'config.json'
    source_config = {}
    if metadata_path.exists():
        source_config = json.loads(metadata_path.read_text(encoding='utf-8'))
        if source_config.get('training_reward_scale', args.reward_scale) != args.reward_scale:
            p.error('Reward scale differs from model config; pass the model training scale with --reward-scale.')
        if source_config.get('neurons', args.neurons) != args.neurons:
            p.error('Neuron count differs from model config. Change --neurons.')

    print('DIAGNOSTIC ONLY: no training and no existing files modified.', flush=True)
    print(f'Loaded PPO: {args.model} | steps={model.num_timesteps} | '
          f'gamma={model.gamma} | gae_lambda={model.gae_lambda}', flush=True)
    print('Initializing one seeded 5000-unit environment...', flush=True)
    start = time.perf_counter()
    env = make_env(args.neurons, args.seed, args.episode_units)
    rewards, values, amplitudes, actions = [], [], [], []
    try:
        # SpatialKuramoto.__init__ already calls reset()! Avoid a second expensive reset.
        obs = np.asarray(env.theta_state, dtype=np.float32).copy()
        model.policy.set_training_mode(False)
        for i in range(args.steps):
            # SB3's PPO training uses a stochastic policy (not deterministic predict).
            obs_t = torch.as_tensor(obs[np.newaxis, ...], device=model.device)
            with torch.no_grad():
                sampled_action, v, _log_prob = model.policy(obs_t)
            a = float(np.asarray(sampled_action.cpu().numpy()).reshape(-1)[0])
            a = float(np.clip(a, env.action_space.low[0], env.action_space.high[0]))
            obs, r, terminated, truncated, _info = env.step(np.array([a], dtype=np.float32))
            if terminated or truncated:
                raise RuntimeError('Episode ended unexpectedly; choose fewer --steps.')
            rewards.append(float(r) * args.reward_scale)
            values.append(float(v.cpu().numpy().reshape(-1)[0]))
            amplitudes.append(float(env.u[0]))
            actions.append(a)
        with torch.no_grad():
            last_v = float(model.policy.predict_values(torch.as_tensor(
                np.asarray(obs, dtype=np.float32)[np.newaxis, ...],
                device=model.device)).cpu().numpy().reshape(-1)[0])
    finally:
        env.close()

    rew = np.asarray(rewards, dtype=np.float64)
    val = np.asarray(values, dtype=np.float64)
    advantages, targets = gae_targets(rew, val, last_v,
                                      float(model.gamma), float(model.gae_lambda))
    ev = explained_variance(val, targets)
    target_std = float(np.std(targets))
    value_std = float(np.std(val))
    mae = float(np.mean(np.abs(val - targets)))
    rmse = float(np.sqrt(np.mean((val-targets)**2)))
    print(f'EXPLAINED_VARIANCE={ev:.5f}', flush=True)
    print(f'VALUE_TARGET_STD={target_std:.6g}', flush=True)
    print(f'PREDICTED_VALUE_STD={value_std:.6g}', flush=True)
    print(f'VALUE_TARGET_MAE={mae:.6g}', flush=True)
    print(f'VALUE_TARGET_RMSE={rmse:.6g}', flush=True)
    print(f'SCALED_REWARD_MEAN={np.mean(rew):.6g}', flush=True)
    print(f'SCALED_REWARD_STD={np.std(rew):.6g}', flush=True)
    print(f'ACTUAL_AMPLITUDE_MEAN={np.mean(np.abs(amplitudes)):.4f}', flush=True)
    print(f'ROLLOUT_STEPS={args.steps}', flush=True)
    print(f'ELAPSED_SECONDS={time.perf_counter()-start:.2f}', flush=True)

    out = args.output / f'{datetime.now():%Y%m%d_%H%M%S_%f}_critic_diagnostic'
    out.mkdir(parents=True, exist_ok=False)
    metrics = {
        'source_model': str(args.model), 'source_config': source_config,
        'diagnostic_seed': args.seed, 'neurons': args.neurons,
        'episode_units': args.episode_units, 'rollout_steps': args.steps,
        'training_reward_scale': args.reward_scale,
        'gamma': float(model.gamma), 'gae_lambda': float(model.gae_lambda),
        'mean_reward_scaled': float(np.mean(rew)), 'std_reward_scaled': float(np.std(rew)),
        'mean_physical_amplitude': float(np.mean(np.abs(amplitudes))),
        'explained_variance': ev if math.isfinite(ev) else None,
        'value_targets_std': target_std, 'predicted_values_std': value_std,
        'critic_mae': mae, 'critic_rmse': rmse,
        'interpretation': 'A new 128-step sampled rollout, not the exact earlier training log. Negative EV can be amplified when target variance is small. Does NOT prove improved beta control.'
    }
    (out / 'critic_diagnostic.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with (out / 'critic_rollout.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['step', 'scaled_reward', 'predicted_value', 'gae_return_target',
                    'advantage', 'normalized_action', 'physical_amplitude'])
        for i in range(args.steps):
            w.writerow([i, rewards[i], values[i], targets[i], advantages[i],
                        actions[i], amplitudes[i]])
    print(f'DIAGNOSTIC_SAVED={out / "critic_diagnostic.json"}', flush=True)
    print('NEXT: share the metrics above; no additional PPO training is needed yet.', flush=True)


if __name__ == '__main__':
    run()

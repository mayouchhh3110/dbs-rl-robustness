"""DBS-Gym: paired pilot comparing PPO trained with/without LFP telemetry loss.

Put this file beside ``reproduce_env0_fast.py`` in your DBS-Gym repository.
Use your existing (dbs-gym) conda environment.

Quick check (no simulation or training):
    python dbs_signal_loss.py --mode check

Train a dropout-robust PPO matched to the earlier 8,192-step standard PPO:
    python dbs_signal_loss.py --mode train --variant robust --seed 10 --timesteps 8192

Evaluate BOTH saved PPOs with 0% and 20% missing observation packets:
    python dbs_signal_loss.py --mode evaluate --standard-model PATH/standard.zip \\
        --robust-model PATH/robust.zip --eval-seeds 42

IMPORTANT: This is a *pilot*, NOT a completed original-paper reproduction or
multiple-independent-training-seed comparison. No original data are overwritten.

Loss model: on each control step, with probability p, the entire new observation
window is unavailable. The controller receives the LAST successfully observed
window, or zeros if there has never been a successful packet. The simulated brain
and reward ALWAYS use uncorrupted signals. Packet-loss masks for paired agents
share a seed, so conditions use the same drop schedule.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from scipy.signal import filtfilt

from reproduce_env0_fast import (
    BETA_LOW_HZ, BETA_HIGH_HZ, make_env, params_dict_train,
    band_pass_envelope, calc_beta_band_power, units2sec,
)


class PacketLossStream:
    """Independent RNG; do not change DBS-Gym global RNG / neural physics."""

    def __init__(self, probability: float, seed: int):
        if not 0.0 <= probability <= 1.0:
            raise ValueError('Packet-loss probability must be between 0 and 1.')
        self.probability = float(probability)
        self.rng = np.random.default_rng(seed)
        self.last_good: np.ndarray | None = None
        self.missed = 0
        self.seen = 0

    def reset_state(self):
        # The RNG stream intentionally continues across training episodes,
        # but the held measurement must not leak across independent episodes.
        self.last_good = None

    def observe(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        self.seen += 1
        if self.rng.random() < self.probability:
            self.missed += 1
            if self.last_good is None:
                return np.zeros_like(obs)
            return self.last_good.copy()
        self.last_good = obs.copy()
        return obs.copy()


class DropObservation(gym.ObservationWrapper):
    """Changes ONLY policy observations, not stimulation/reward/true LFP."""

    def __init__(self, env: gym.Env, probability: float, seed: int):
        super().__init__(env)
        self.channel = PacketLossStream(probability, seed)

    def reset(self, **kwargs):
        self.channel.reset_state()
        return super().reset(**kwargs)

    def observation(self, observation):
        return self.channel.observe(observation)


class ScaleReward(gym.RewardWrapper):
    def __init__(self, env: gym.Env, factor: float):
        super().__init__(env)
        if factor <= 0:
            raise ValueError('Reward multiplier must be positive.')
        self.factor = float(factor)

    def reward(self, reward):
        return float(reward) * self.factor


def create_folder(root: Path, mode: str, variant: str = '') -> Path:
    root.mkdir(parents=True, exist_ok=True)
    name = f'{datetime.now():%Y%m%d_%H%M%S_%f}_{mode}'
    if variant:
        name += f'_{variant}'
    out = root / name
    out.mkdir(exist_ok=False)
    return out


def quick_check() -> None:
    # No DBS-Gym environment creation; this check finishes quickly.
    good = np.arange(8, dtype=np.float32).reshape((1, 8))
    changed = np.ones((1, 8), dtype=np.float32) * 100
    always_drop = PacketLossStream(1.0, 123)
    assert np.array_equal(always_drop.observe(good), np.zeros_like(good))
    assert np.array_equal(always_drop.observe(changed), np.zeros_like(good))
    never_drop = PacketLossStream(0.0, 123)
    assert np.array_equal(never_drop.observe(good), good)
    assert np.array_equal(never_drop.observe(changed), changed)
    pkt = PacketLossStream(0.2, 45)
    for _ in range(1000):
        assert pkt.observe(good).shape == good.shape
    assert 140 < pkt.missed < 260, pkt.missed
    print('CHECK_OK: observation shape preserved; 0% and 100% boundary cases correct.', flush=True)
    print(f'CHECK_20_PERCENT: {pkt.missed}/1000 packets dropped with independent RNG.', flush=True)
    print('No DBS simulation, no PPO training, no existing model modified.', flush=True)


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    torch.set_num_threads(args.torch_threads)
    out = create_folder(args.output, 'train', args.variant)
    p_drop = args.train_dropout if args.variant == 'robust' else 0.0
    metadata = {
        'mode': 'pilot_training', 'variant': args.variant,
        'training_seed': args.seed, 'training_steps_requested': args.timesteps,
        'training_packet_loss_probability': p_drop,
        'neurons': args.neurons, 'episode_units': args.episode_units,
        'observation_window_counts': 130, 'transient_units': 200,
        'ppo_n_steps': 128, 'ppo_learning_rate': 0.0003,
        'training_reward_scale': args.reward_scale,
        'packet_loss_definition': 'whole-window observation packet, hold-last, initial zeros',
        'packet_loss_rng_seed': args.seed + 700000,
        'note': 'Pilot 64-neuron DBS-Gym, not a full published reproduction.',
    }
    (out / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'TRAINING_VARIANT={args.variant}; DROP_PROBABILITY={p_drop}; TIMESTEPS={args.timesteps}', flush=True)
    print(f'OUTPUT_FOLDER={out}', flush=True)
    print('Initializing DBS-Gym once; a fresh training environment may take ~50 seconds.', flush=True)
    t0 = time.perf_counter()
    env = ScaleReward(
        DropObservation(make_env(args.neurons, args.seed, args.episode_units),
                        probability=p_drop, seed=args.seed + 700000),
        args.reward_scale,
    )
    model = None
    interrupted = False
    try:
        model = PPO('MlpPolicy', env, n_steps=128, verbose=1, device='cpu', seed=args.seed,
                    learning_rate=0.0003)
        cb = CheckpointCallback(save_freq=2048, save_path=str(out),
                                name_prefix=f'{args.variant}_seed{args.seed}')
        try:
            model.learn(total_timesteps=args.timesteps, callback=cb)
        except KeyboardInterrupt:
            interrupted = True
            print('Interrupted: saving partial PPO model.', flush=True)
        finally:
            model.save(str(out / 'ppo_last'))
            print(f'MODEL_SAVED={out / "ppo_last.zip"}', flush=True)
    finally:
        env.close()
        metadata.update({
            'elapsed_seconds': round(time.perf_counter() - t0, 2),
            'interrupted': interrupted,
            'timesteps_finished': int(model.num_timesteps) if model else None,
        })
        (out / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('This model must be evaluated against an equally trained standard PPO.', flush=True)


def choose_action(model, observation: np.ndarray, channel: PacketLossStream):
    corrupted = channel.observe(observation)
    action, _ = model.predict(corrupted, deterministic=True)
    return np.asarray(action, dtype=np.float32).reshape((1,))


def episode(args, seed: int, method: str, model, probability: float, out: Path) -> dict:
    # IMPORTANT: SpatialKuramoto.__init__ already calls reset() and initializes
    # the complete transient and observation window. Avoid a redundant reset.
    env = make_env(args.neurons, seed, args.eval_episode_units)
    ch = PacketLossStream(probability, 100000 + 2718*seed + int(probability*10000))
    obs = np.asarray(env.theta_state, dtype=np.float32).copy()
    amplitudes, rewards, lfp_chunks, packet_mask = [], [], [], []
    started = time.perf_counter()
    try:
        terminated = truncated = False
        while not (terminated or truncated):
            if method == 'OFF':
                action = np.array([0.0], dtype=np.float32)
            elif method == 'HF-DBS':
                action = np.array([1.0], dtype=np.float32)
            else:
                action = choose_action(model, obs, ch)
                packet_mask.append(ch.missed)
            obs, r, terminated, truncated, _ = env.step(action)
            amplitudes.append(float(env.u[0]))
            rewards.append(float(r))
            lfp_chunks.append(np.asarray(env.theta_mean, dtype=np.float64).copy())
    finally:
        env.close()

    lfp = np.concatenate(lfp_chunks)
    dt = units2sec(params_dict_train['verbose_dt'])
    beta_raw = float(calc_beta_band_power(lfp, dt, BETA_LOW_HZ, BETA_HIGH_HZ))
    # Match spectral metric used in reproduce_env0_fast.py and the KDD repo.
    filtered, _ = band_pass_envelope(lfp, 1.0/dt, order=2)
    spectrum = np.abs(np.fft.rfft(filtered)/len(filtered))**2 * 2
    freqs = np.fft.rfftfreq(len(filtered), dt)
    spectrum = filtfilt([1.0]*12, 5, spectrum)
    band = (freqs > BETA_LOW_HZ) & (freqs < BETA_HIGH_HZ)
    beta = float(np.sum(spectrum[band]))

    np.savez_compressed(out / f'seed{seed}_{method}_loss{int(round(probability*100))}.npz',
                        true_lfp=lfp, physical_amplitudes=amplitudes,
                        rewards_raw=rewards, drop_events=np.diff([0]+packet_mask).astype(int),
                        time_step_seconds=dt)
    return {
        'seed': seed, 'method': method,
        'drop_probability': probability,
        'actual_drop_fraction': ch.missed/ch.seen if ch.seen else 0.0,
        'steps': len(rewards), 'beta_power': beta,
        'beta_power_unfiltered': beta_raw,
        'raw_reward_total': float(np.sum(rewards)),
        'mean_absolute_stimulation': float(np.mean(np.abs(amplitudes))),
        'sum_absolute_stimulation': float(np.sum(np.abs(amplitudes))),
        'seconds_after_init': round(time.perf_counter()-started,2),
    }


def evaluate(args):
    from stable_baselines3 import PPO

    torch.set_num_threads(args.torch_threads)
    out = create_folder(args.output, 'evaluation')
    standard = PPO.load(str(args.standard_model), device='cpu')
    robust = PPO.load(str(args.robust_model), device='cpu')
    for tag, model in [('standard', standard), ('robust', robust)]:
        if tuple(model.observation_space.shape) != (1, 2340):
            raise RuntimeError(f'{tag}: unexpected observation shape: {model.observation_space.shape}')
    print(f'OUTPUT_FOLDER={out}', flush=True)
    print('Paired evaluation: physical LFP/reward NEVER corrupt; packet losses only affect PPO observations.', flush=True)
    results = []
    for seed in args.eval_seeds:
        print(f'Evaluating seed {seed}', flush=True)
        off = episode(args, seed, 'OFF', None, 0.0, out)
        hf = episode(args, seed, 'HF-DBS', None, 0.0, out)
        results.extend([off, hf])
        print(f'  OFF beta={off["beta_power"]:.6g}; HF-DBS beta={hf["beta_power"]:.6g}', flush=True)
        for p_drop in args.eval_dropout:
            for tag, model in [('standard', standard), ('robust', robust)]:
                result = episode(args, seed, tag, model, p_drop, out)
                results.append(result)
                print(f'  {tag} loss={p_drop:.0%}: beta={result["beta_power"]:.6g}; '
                      f'amplitude={result["mean_absolute_stimulation"]:.3f}; '
                      f'actual_loss={result["actual_drop_fraction"]:.1%}', flush=True)

    off_by_seed = {r['seed']: r['beta_power'] for r in results if r['method'] == 'OFF'}
    for r in results:
        d = off_by_seed[r['seed']]
        r['beta_percent_of_OFF'] = 100 * r['beta_power']/d if d > 0 else math.nan
        r['beta_reduction_percent'] = 100 - r['beta_percent_of_OFF']
    with (out / 'evaluation.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    (out / 'evaluation_config.json').write_text(json.dumps({
        'standard_model': str(args.standard_model), 'robust_model': str(args.robust_model),
        'neurons': args.neurons, 'episode_units': args.eval_episode_units,
        'seeds': args.eval_seeds, 'missing_probabilities': args.eval_dropout,
        'method': 'paired seeded simulation with hold-last packet-loss model',
        'caution': 'Short pilot; requires multiple independent training seeds, full baseline and additional loss conditions.'
    }, indent=2), encoding='utf-8')
    print('\nCOMPARISON (% beta relative to OFF; lower is better):', flush=True)
    for p_drop in args.eval_dropout:
        for tag in ('standard','robust'):
            rr=[r for r in results if r['method']==tag and r['drop_probability']==p_drop]
            print(f'  {tag:<8} loss={p_drop:>4.0%} : '
                  f'{np.mean([r["beta_percent_of_OFF"] for r in rr]):6.2f}% beta of OFF '
                  f'| amplitude {np.mean([r["mean_absolute_stimulation"] for r in rr]):.3f}', flush=True)
    print(f'EVALUATION_SAVED={out / "evaluation.csv"}', flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['check','train','evaluate'], default='check')
    ap.add_argument('--variant', choices=['standard','robust'], default='robust')
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--timesteps', type=int, default=8192)
    ap.add_argument('--train-dropout', type=float, default=0.2)
    ap.add_argument('--reward-scale', type=float, default=1e-4)
    ap.add_argument('--neurons', choices=[64,512], type=int, default=64)
    ap.add_argument('--episode-units', type=float, default=5000.0)
    ap.add_argument('--eval-episode-units', type=float, default=180.0)
    ap.add_argument('--eval-seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--eval-dropout', type=float, nargs='+', default=[0.0,0.2])
    ap.add_argument('--standard-model', type=Path)
    ap.add_argument('--robust-model', type=Path)
    ap.add_argument('--torch-threads', type=int, default=1)
    ap.add_argument('--output', type=Path, default=Path('data/robustness'))
    args=ap.parse_args()
    if args.timesteps < 128 or args.timesteps % 128 or args.reward_scale<=0 or args.torch_threads<1:
        ap.error('--timesteps must be a positive multiple of 128 (>=128); reward-scale >0; threads >=1.')
    if not (0<=args.train_dropout<=1) or any(p<0 or p>1 for p in args.eval_dropout):
        ap.error('Drop probabilities must be between 0 and 1.')
    if args.mode != 'check' and not Path('environment/env_configs/env0.py').is_file():
        ap.error('Open the DBS-Gym root folder before running this script.')
    if args.mode == 'check':
        quick_check()
    elif args.mode == 'train':
        train(args)
    else:
        if not args.standard_model or not args.standard_model.is_file():
            ap.error('--standard-model must reference a saved standard PPO .zip')
        if not args.robust_model or not args.robust_model.is_file():
            ap.error('--robust-model must reference a saved robust PPO .zip')
        evaluate(args)


if __name__=='__main__':
    main()

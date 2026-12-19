"""DBS-Gym: sustained LFP observation dropouts (conservative PPO training).

Put this script next to dbs_signal_loss.py and reproduce_env0_fast.py
inside the DBS-Gym root directory. Requires the existing dbs-gym conda env.

FIRST: quick consistency test, NO simulator and NO training:
    python dbs_burst_loss_stable.py --mode check

EVALUATE the existing 8192-step standard and IID-dropout-trained PPO agents
at baseline and with *bursts* of ten or twenty-five missed observations:
    python dbs_burst_loss_stable.py --mode evaluate \\
      --standard-model data/reproduction_env0/20261210_180756_925257_train_fasttrack/ppo_last.zip \\
      --robust-model data/robustness/20261210_190044_934171_train_robust/ppo_last.zip \\
      --eval-seeds 42 --eval-episode-units 900

For fair training, train both standard and burst-trained models from scratch
with the SAME stabilized settings (LR 1e-4, 512 rollout, 4 epochs, KL guard):
    python dbs_burst_loss_stable.py --mode train --variant standard --seed 10 --timesteps 32768
    python dbs_burst_loss_stable.py --mode train --variant burst --seed 10 --timesteps 32768 \\
      --train-burst-length 10

Why these training settings: the earlier 32768-step standard run used
LR=3e-4, n_steps=128, n_epochs=10 and no target_kl, ending with KL~0.51,
clip_fraction~0.47 and explained_variance~-2.79. These changes limit updates
and use longer rollouts; they do NOT guarantee better reward or value learning.
Both agents MUST be trained with these settings to ensure fair comparisons.

Scientific cautions:
- This preliminary evaluation compares a no-dropout PPO and an IID-dropout PPO.
  The second agent was NOT trained specifically on bursts. The training mode
  can create that third variant, but does not do so in evaluation mode.
- Both existing models were trained only 8192 steps. Their Critic and policy
  are not validated, and this pilot does not reproduce the full source paper.
- Drops affect ONLY the PPO's observation stream. True neuronal dynamics,
  evaluation LFP and reward are always uncorrupted.
- For each seed and burst length, the very same mask is used for both agents.
- Loss fraction is matched across burst lengths as closely as the integer
  number of fixed-size bursts allows; the ACTUAL drop count is reported.
- Results from a single evaluation seed are descriptive, not proof of robustness.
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


def burst_mask(n_observations: int, fraction: float, burst_length: int, seed: int) -> np.ndarray:
    """Create reproducible, nonoverlapping *contiguous* losses.

    Each burst is exactly burst_length observations. We choose a number of
    bursts near fraction*n/burst_length, and randomly distribute the remaining
    good-observation intervals with >=1 successful packet between bursts.
    This is a fixed-count controlled test rather than an IID drop process.
    """
    if n_observations <= 0:
        raise ValueError('n_observations must be > 0')
    if not 0 <= fraction <= 1:
        raise ValueError('fraction must lie in [0,1]')
    if burst_length < 1:
        raise ValueError('burst_length must be >= 1')
    if fraction == 0:
        return np.zeros(n_observations, dtype=bool)
    if burst_length > n_observations:
        raise ValueError('Burst longer than evaluation episode')

    n_bursts = max(1, int(np.floor(fraction * n_observations / burst_length + 0.5)))
    # With 1 good observation between each burst, this is the capacity.
    max_bursts = (n_observations + 1) // (burst_length + 1)
    n_bursts = min(n_bursts, max_bursts)
    total_dropped = n_bursts * burst_length
    required_good_between = n_bursts - 1
    if total_dropped + required_good_between > n_observations:
        raise ValueError('Impossible burst configuration')

    remaining_good = n_observations - total_dropped - required_good_between
    rng = np.random.default_rng(int(seed))
    # Random gap proportions add irregular spacing without changing drop total.
    proportions = rng.dirichlet(np.ones(n_bursts + 1))
    optional_gaps = rng.multinomial(remaining_good, proportions)
    mask = np.zeros(n_observations, dtype=bool)
    i = int(optional_gaps[0])
    for j in range(n_bursts):
        mask[i:i + burst_length] = True
        i += burst_length
        if j < n_bursts - 1:
            i += int(optional_gaps[j + 1]) + 1
        else:
            i += int(optional_gaps[j + 1])
    assert i == n_observations, (i, n_observations)
    assert int(mask.sum()) == total_dropped
    return mask


class ObservationChannel:
    """Hold last *received* complete LFP window during telemetry blackout."""

    def __init__(self, mask: np.ndarray):
        self.mask = np.asarray(mask, dtype=bool).copy()
        self.index = 0
        self.last_good = None

    def observe(self, raw_obs: np.ndarray) -> np.ndarray:
        o = np.asarray(raw_obs, dtype=np.float32)
        if self.index >= len(self.mask):
            raise RuntimeError('Dropout schedule exhausted; increase its horizon.')
        missed = bool(self.mask[self.index])
        self.index += 1
        if missed:
            return np.zeros_like(o) if self.last_good is None else self.last_good.copy()
        self.last_good = o.copy()
        return o.copy()


def count_runs(mask: np.ndarray):
    x = np.asarray(mask, dtype=np.int8)
    starts = np.where(np.diff(np.r_[0, x, 0]) == 1)[0]
    ends = np.where(np.diff(np.r_[0, x, 0]) == -1)[0]
    return (ends - starts).tolist()


def check() -> None:
    m10 = burst_mask(1000, 0.2, 10, seed=2718)
    m25 = burst_mask(1000, 0.2, 25, seed=2718)
    assert m10.sum() == m25.sum() == 200
    assert count_runs(m10) == [10] * 20
    assert count_runs(m25) == [25] * 8
    assert np.array_equal(m10, burst_mask(1000, 0.2, 10, seed=2718))
    assert not np.array_equal(m10, burst_mask(1000, 0.2, 10, seed=2719))
    assert not burst_mask(1000, 0.0, 10, seed=2718).any()
    assert burst_mask(5556, 0.2, 10, seed=2718).shape == (5556,)
    # Check hold-last even if the first observation is missing.
    chan = ObservationChannel([True, False, True, True, False])
    a = np.array([[2., 3.]], dtype=np.float32)
    b = np.array([[9., 7.]], dtype=np.float32)
    assert np.array_equal(chan.observe(a), np.zeros_like(a))
    assert np.array_equal(chan.observe(a), a)
    assert np.array_equal(chan.observe(b), a)
    assert np.array_equal(chan.observe(b), a)
    assert np.array_equal(chan.observe(b), b)
    print('CHECK_OK: reproducible masks, equal 20% losses, contiguous 10/25 steps, hold-last behavior.', flush=True)
    print('BURST_10: 20 bursts of 10 observations / 1000 = 20%.', flush=True)
    print('BURST_25: 8 bursts of 25 observations / 1000 = 20%.', flush=True)
    print('No DBS simulation or PPO training performed.', flush=True)


def make_folder(base: Path, mode: str, variant: str = '') -> Path:
    base.mkdir(parents=True, exist_ok=True)
    suffix = f'_{variant}' if variant else ''
    d = base / f'{datetime.now():%Y%m%d_%H%M%S_%f}_{mode}{suffix}'
    d.mkdir(exist_ok=False)
    return d


def schedule(n_steps: int, p: float, length: int, sim_seed: int) -> np.ndarray:
    # The mask seed depends only on simulation seed + length + loss rate,
    # NOT on the PPO method. This is important for paired comparisons.
    mask_seed = 1_020_037 + int(sim_seed) * 10_007 + length * 113 + round(p * 1000)
    return burst_mask(n_steps, p, length, mask_seed)


def evaluate_one(seed: int, name: str, model, mask: np.ndarray, args, out: Path):
    # Lazy import: --mode check requires no installed DBS-Gym dependencies.
    from scipy.signal import filtfilt
    from dbs_signal_loss import (
        make_env, params_dict_train, band_pass_envelope,
        calc_beta_band_power, units2sec, BETA_LOW_HZ, BETA_HIGH_HZ,
    )

    t0 = time.perf_counter()
    env = make_env(args.neurons, seed, args.eval_episode_units)
    # DBS-Gym constructor already executes the costly transient/reset.
    obs = np.asarray(env.theta_state, dtype=np.float32).copy()
    channel = ObservationChannel(mask)
    u, r_raw, neural_lfp = [], [], []
    try:
        done = truncated = False
        while not (done or truncated):
            if model is None:
                a = np.array([0.0], dtype=np.float32)  # OFF baseline
            else:
                received = channel.observe(obs)
                a, _ = model.predict(received, deterministic=True)
                a = np.asarray(a, dtype=np.float32).reshape((1,))
            obs, r, done, truncated, _ = env.step(a)
            u.append(float(env.u[0]))
            r_raw.append(float(r))
            neural_lfp.append(np.asarray(env.theta_mean, dtype=np.float64).copy())
    finally:
        env.close()

    n_steps = len(u)
    if n_steps != len(mask):
        raise RuntimeError(f'Expected {len(mask)} evaluation actions, got {n_steps}')
    lfp = np.concatenate(neural_lfp)
    dt = units2sec(params_dict_train['verbose_dt'])
    beta_raw = float(calc_beta_band_power(lfp, dt, BETA_LOW_HZ, BETA_HIGH_HZ))
    # SAME spectral metric and physical LFP extraction as the previous
    # dbs_signal_loss.py evaluations, for comparability.
    filtered, _ = band_pass_envelope(lfp, 1.0 / dt, order=2)
    power = np.abs(np.fft.rfft(filtered) / len(filtered)) ** 2 * 2
    frequencies = np.fft.rfftfreq(len(filtered), dt)
    power = filtfilt([1.0] * 12, 5, power)
    beta = float(np.sum(power[(frequencies > BETA_LOW_HZ) &
                              (frequencies < BETA_HIGH_HZ)]))

    label = 'off' if model is None else name
    np.savez_compressed(out / f'seed{seed}_{label}.npz',
        true_lfp=lfp, physical_amplitudes=np.asarray(u),
        rewards_raw=np.asarray(r_raw), drop_mask=mask.astype(np.uint8),
        dt_seconds=np.array(dt))
    result = {
        'seed': seed, 'condition': name, 'steps': n_steps,
        'packet_losses': int(mask.sum()) if model is not None else 0,
        'actual_loss_fraction': float(mask.mean()) if model is not None else 0.0,
        'beta_power': beta, 'beta_power_unfiltered': beta_raw,
        'reward_raw_total': float(np.sum(r_raw)),
        'mean_absolute_stimulation': float(np.mean(np.abs(u))),
        'mean_signed_stimulation': float(np.mean(u)),
        'stimulation_std': float(np.std(u)),
        'seconds_elapsed': round(time.perf_counter() - t0, 2),
    }
    print(f'  {name:<19} beta={beta:.6g} | mean|u|={result["mean_absolute_stimulation"]:.3f}'
          f' | loss={result["actual_loss_fraction"]:.1%} | steps={n_steps}', flush=True)
    return result


def evaluate(args) -> None:
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(args.torch_threads)
    if not args.standard_model or not args.standard_model.is_file():
        raise SystemExit(f'Missing standard PPO file: {args.standard_model}')
    if not args.robust_model or not args.robust_model.is_file():
        raise SystemExit(f'Missing robust PPO file: {args.robust_model}')

    standard = PPO.load(str(args.standard_model), device='cpu')
    robust = PPO.load(str(args.robust_model), device='cpu')
    for tag, m in [('standard', standard), ('robust', robust)]:
        if tuple(m.observation_space.shape) != (1, 2340):
            raise ValueError(f'{tag}: expected LFP observation (1,2340); got {m.observation_space.shape}')

    n_steps = int(args.eval_episode_units / 0.9)
    if n_steps < 100:
        raise SystemExit('Use --eval-episode-units >= 90 for a meaningful beta PSD.')
    out = make_folder(args.output, 'evaluation')
    configuration = {
        'goal': 'Check whether contiguous telemetry blackouts cause different beta outcomes',
        'standard_model': str(args.standard_model),
        'robust_model': str(args.robust_model),
        'robust_model_training': 'User-selected robust checkpoint; use its training config to verify the dropout training regime',
        'seeds': args.eval_seeds, 'neurons': args.neurons,
        'eval_episode_units': args.eval_episode_units,
        'eval_action_steps': n_steps,
        'loss_fraction_target': args.drop_fraction,
        'burst_lengths': args.burst_lengths,
        'drop_definition': 'consecutive entirely missing LFP packets, hold last successfully received window',
        'paired_masks': 'same seed+burst length => exact same mask for both models',
        'reward_true_neural_signals': True,
        'warning': 'Each CSV contains one training-seed pair; aggregate at least 3 independent training seeds. This is a scaled study.',
    }
    (out / 'config.json').write_text(json.dumps(configuration, indent=2), encoding='utf-8')
    print(f'OUTPUT_FOLDER={out}', flush=True)
    print('Compare clean-trained and selected dropout-trained PPO under BURST outages (see checkpoint configs).', flush=True)
    print(f'Action steps per trial={n_steps}; target lost fraction={args.drop_fraction:.0%}.', flush=True)
    print('This does NOT train new PPO models. Initializing each simulator is expensive.', flush=True)
    rows=[]
    for seed in args.eval_seeds:
        print(f'SEED={seed}', flush=True)
        no_loss = np.zeros(n_steps, dtype=bool)
        rows.append(evaluate_one(seed, 'OFF', None, no_loss, args, out))
        for tag, model in [('standard', standard), ('robust', robust)]:
            rows.append(evaluate_one(seed, f'{tag}_intact', model, no_loss, args, out))
        for length in args.burst_lengths:
            mask = schedule(n_steps, args.drop_fraction, length, seed)
            print(f'  BURST_LENGTH={length} | lost={mask.sum()}/{n_steps}'
                  f' ({mask.mean():.1%}) | full_blackouts={len(count_runs(mask))}', flush=True)
            for tag, model in [('standard', standard), ('robust', robust)]:
                rows.append(evaluate_one(seed, f'{tag}_burst{length}', model, mask, args, out))

    off_by_seed = {r['seed']:r['beta_power'] for r in rows if r['condition']=='OFF'}
    for r in rows:
        base = off_by_seed[r['seed']]
        r['beta_percent_of_OFF'] = 100*r['beta_power']/base if base>0 else float('nan')
        r['beta_reduction_percent'] = 100-r['beta_percent_of_OFF']

    with (out / 'evaluation.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    conditions=['standard_intact','robust_intact']
    for L in args.burst_lengths:
        conditions.extend([f'standard_burst{L}',f'robust_burst{L}'])
    print('\nCOMPARISON (beta as % of same-seed OFF; LOWER better):', flush=True)
    for c in conditions:
        x=[r for r in rows if r['condition']==c]
        print(f'  {c:<21} beta={np.mean([r["beta_percent_of_OFF"] for r in x]):6.2f}% of OFF'
              f' | mean|u|={np.mean([r["mean_absolute_stimulation"] for r in x]):.3f}'
              f' | dropped={np.mean([r["actual_loss_fraction"] for r in x]):.1%}', flush=True)
    print(f'EVALUATION_SAVED={out / "evaluation.csv"}', flush=True)
    print('Interpret only as a pilot; paired evaluation seeds alone do NOT replace independent training seeds.', flush=True)


def train(args) -> None:
    """Optional future independent training; identical budgets between variants."""
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from dbs_signal_loss import make_env, ScaleReward

    class BurstObservation(gym.ObservationWrapper):
        def __init__(self, env, p: float, L: int, seed: int):
            super().__init__(env)
            self.p = p
            self.L = L
            self.rng = np.random.default_rng(seed)
            self.horizon = int(env.unwrapped.total_episode_counts) + 1
            self.channel = None

        def reset(self, **kwargs):
            local_seed = int(self.rng.integers(0, 2_000_000_000))
            self.channel = ObservationChannel(burst_mask(self.horizon, self.p, self.L, local_seed))
            return super().reset(**kwargs)

        def observation(self, observation):
            if self.channel is None:
                raise RuntimeError('Observation before env.reset')
            return self.channel.observe(observation)

    torch.set_num_threads(args.torch_threads)
    p = args.train_drop_fraction if args.variant=='burst' else 0.0
    out = make_folder(args.output, 'train', args.variant)
    config={
        'variant':args.variant,'seed':args.seed,'num_steps_requested':args.timesteps,
        'neurons':args.neurons,'episode_units':args.episode_units,
        'reward_scaling':args.reward_scale,
        'n_steps':args.n_steps, 'batch_size':args.batch_size,
        'n_epochs':args.n_epochs, 'learning_rate':args.learning_rate,
        'target_kl':args.target_kl, 'clip_range':args.clip_range,
        'dropout_probability_or_fraction':p,'fixed_burst_length':args.train_burst_length,
        'dropout_seed':args.seed+700000,
        'checkpoint_freq':args.checkpoint_freq,
        'warning':'Repeat at multiple independent TRAINING seeds for the paper.',
    }
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'TRAIN_VARIANT={args.variant} | STEPS={args.timesteps} | LOSS={p:.0%}'
          f' | BURST_LENGTH={args.train_burst_length} | LR={args.learning_rate}'
          f' | N_STEPS={args.n_steps} | N_EPOCHS={args.n_epochs}'
          f' | TARGET_KL={args.target_kl}',flush=True)
    print(f'OUTPUT_FOLDER={out}', flush=True)
    t0=time.perf_counter()
    raw_env=make_env(args.neurons,args.seed,args.episode_units)
    env=ScaleReward(BurstObservation(raw_env,p,args.train_burst_length,args.seed+700000), args.reward_scale)
    model=None
    interrupted=False
    try:
        model=PPO(
            'MlpPolicy', env, n_steps=args.n_steps,
            batch_size=args.batch_size, n_epochs=args.n_epochs,
            learning_rate=args.learning_rate, target_kl=args.target_kl,
            clip_range=args.clip_range, verbose=1,
            device='cpu', seed=args.seed,
        )
        cb=CheckpointCallback(save_freq=args.checkpoint_freq,save_path=str(out),name_prefix=f'{args.variant}_seed{args.seed}')
        try:
            model.learn(total_timesteps=args.timesteps,callback=cb)
        except KeyboardInterrupt:
            interrupted=True
            print('Interrupted by user; saving partial model.',flush=True)
        finally:
            model.save(str(out/'ppo_last'))
            print(f'MODEL_SAVED={out / "ppo_last.zip"}',flush=True)
    finally:
        env.close()
        config['interrupted']=interrupted
        config['finished_steps']=model.num_timesteps if model is not None else 0
        config['elapsed_seconds']=round(time.perf_counter()-t0,2)
        (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Match standard and burst training steps/seeds; evaluate on independent simulation seeds.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode',choices=['check','evaluate','train'],default='check')
    parser.add_argument('--output',type=Path,default=Path('data/robustness_bursts'))
    parser.add_argument('--standard-model',type=Path)
    parser.add_argument('--robust-model',type=Path)
    parser.add_argument('--neurons',type=int,choices=[64,512],default=64)
    parser.add_argument('--eval-seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--eval-episode-units',type=float,default=900.0)
    parser.add_argument('--drop-fraction',type=float,default=0.2)
    parser.add_argument('--burst-lengths',type=int,nargs='+',default=[10,25])
    parser.add_argument('--variant',choices=['standard','burst'],default='burst')
    parser.add_argument('--seed',type=int,default=10)
    parser.add_argument('--timesteps',type=int,default=32768)
    # Conservative PPO updates: original pilot's KL reached 0.51-0.69,
    # clip_fraction ~0.5 and actor std collapsed to 0.31. The old training
    # had n_steps=128, 10 epochs, LR=3e-4 and no KL guard.
    parser.add_argument('--n-steps',type=int,default=512)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--n-epochs',type=int,default=4)
    parser.add_argument('--learning-rate',type=float,default=1e-4)
    parser.add_argument('--target-kl',type=float,default=0.02)
    parser.add_argument('--clip-range',type=float,default=0.2)
    parser.add_argument('--episode-units',type=float,default=5000.0)
    parser.add_argument('--reward-scale',type=float,default=1e-4)
    parser.add_argument('--train-drop-fraction',type=float,default=0.2)
    parser.add_argument('--train-burst-length',type=int,default=10)
    parser.add_argument('--torch-threads',type=int,default=1)
    # Added 18 Dec 2026 for the budget control; the default keeps the frozen behaviour.
    parser.add_argument('--checkpoint-freq',type=int,default=4096)
    args=parser.parse_args()
    if not (0<=args.drop_fraction<1) or not (0<=args.train_drop_fraction<1):
        parser.error('Drop fractions must lie in [0, 1).')
    if any(i<1 for i in args.burst_lengths) or args.train_burst_length<1:
        parser.error('Burst lengths must be >= 1.')
    if (args.torch_threads<1 or args.n_steps<2 or args.timesteps<args.n_steps
            or args.timesteps%args.n_steps!=0 or args.reward_scale<=0
            or args.batch_size<2 or args.n_steps%args.batch_size!=0
            or args.n_epochs<1 or args.learning_rate<=0 or args.target_kl<=0
            or not (0<args.clip_range<1)):
        parser.error('Check positive hyperparameters; timesteps multiple of n-steps; n-steps divisible by batch-size.')
    if args.mode=='check':
        check()
        return
    if not Path('environment/env_configs/env0.py').exists() or not Path('dbs_signal_loss.py').exists():
        parser.error('Run from DBS-Gym root; keep dbs_signal_loss.py beside this script.')
    if args.mode=='evaluate':
        evaluate(args)
    else:
        train(args)


if __name__=='__main__':
    main()

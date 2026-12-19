"""Shared helpers for the extended BIOE70077 experiments.

Every episode here is measured with EXACTLY the same simulator construction,
first observation, true-LFP extraction and beta-PSD estimator as
`dbs_burst_loss_stable.evaluate_one`, so new numbers are directly comparable
with the frozen main evaluation. The only additions are:
  * a choice of imputation rule for missing observations (LOCF or zeros);
  * policies other than a trained PPO (constants, held random actions,
    PPO with periodic action repetition);
  * extra per-episode descriptors of the stimulation time course
    (signed mean, lag-1 autocorrelation, fraction of repeated actions).

Each episode is cached as one JSON (+ raw .npz) file, so every script can be
re-run after an interruption and will skip what is already done.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path('data/FINAL_BIOE70077')
EXT = ROOT / 'extended'
EVAL_SEEDS = [101, 102, 103]
EVAL_UNITS = 900.0          # -> 1000 decisions, identical to the main protocol
NEURONS = 64
LOSS_FRACTION = 0.20


# ----------------------------------------------------------------- policies
class PPOPolicy:
    """Deterministic SB3 policy (same call as the main evaluation)."""
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def act(self, obs, t):
        a, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape((1,))


class RepeatAction:
    """Query the wrapped policy every k decisions and hold its action in between.

    Observations stay intact; only the *action* is held. k=1 is the unmodified
    policy. This isolates temporal persistence of stimulation from information loss.
    """
    def __init__(self, inner, k: int):
        self.inner, self.k, self.last = inner, int(k), None

    def reset(self):
        self.inner.reset()
        self.last = None

    def act(self, obs, t):
        if self.last is None or t % self.k == 0:
            self.last = self.inner.act(obs, t)
        return self.last


class HeldRandom:
    """Uniform random normalised amplitude in [-1, 1], re-drawn every k decisions.

    k=1 reproduces the Random-DBS reference of run_final_baselines.py.
    """
    def __init__(self, k: int, seed: int):
        self.k, self.seed = int(k), int(seed)
        self.rng, self.last = None, None

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.last = None

    def act(self, obs, t):
        if self.last is None or t % self.k == 0:
            self.last = np.array([self.rng.uniform(-1.0, 1.0)], dtype=np.float32)
        return self.last


class Constant:
    """Fixed normalised amplitude a in [-1, 1] (a=1 is the HF-DBS reference)."""
    def __init__(self, a: float):
        self.a = np.array([float(a)], dtype=np.float32)

    def reset(self):
        pass

    def act(self, obs, t):
        return self.a


# ------------------------------------------------------- observation channel
class Channel:
    """Delivers the observation, or an imputed one when the mask says it is lost.

    'locf'  : last successfully received window (identical to ObservationChannel);
    'zeros' : an all-zero window.
    Before any window has been received, both rules deliver zeros (as in the main study).
    """
    def __init__(self, mask, rule: str):
        if rule not in ('locf', 'zeros'):
            raise ValueError(rule)
        self.mask = np.asarray(mask, dtype=bool)
        self.rule, self.i, self.last_good = rule, 0, None

    def observe(self, raw):
        o = np.asarray(raw, dtype=np.float32)
        missed = bool(self.mask[self.i])
        self.i += 1
        if not missed:
            self.last_good = o.copy()
            return o.copy()
        if self.rule == 'zeros' or self.last_good is None:
            return np.zeros_like(o)
        return self.last_good.copy()


# --------------------------------------------------------------- one episode
def n_decisions(units: float = EVAL_UNITS) -> int:
    return int(units / 0.9)


def action_descriptors(u: np.ndarray) -> dict:
    u = np.asarray(u, dtype=float)
    du = np.diff(u)
    if u.std() > 0:
        ac1 = float(np.corrcoef(u[:-1], u[1:])[0, 1])
    else:
        ac1 = 1.0
    return {
        'mean_absolute_stimulation': float(np.mean(np.abs(u))),
        'mean_signed_stimulation': float(np.mean(u)),
        'mean_squared_stimulation': float(np.mean(u * u)),
        'stimulation_std': float(np.std(u)),
        'action_lag1_autocorr': ac1,
        'fraction_repeated_actions': float(np.mean(np.isclose(du, 0.0, atol=1e-6))),
        'mean_abs_action_change': float(np.mean(np.abs(du))),
    }


def run_episode(seed: int, policy, mask, rule: str = 'locf', save_npz: Path | None = None) -> dict:
    """Simulate one evaluation episode; mirrors evaluate_one() line for line."""
    from scipy.signal import filtfilt
    from dbs_signal_loss import (make_env, params_dict_train, band_pass_envelope,
                                 calc_beta_band_power, units2sec, BETA_LOW_HZ, BETA_HIGH_HZ)
    t0 = time.perf_counter()
    env = make_env(NEURONS, seed, EVAL_UNITS)
    obs = np.asarray(env.theta_state, dtype=np.float32).copy()   # as in evaluate_one
    channel = Channel(mask, rule)
    policy.reset()
    u, r_raw, lfp_chunks = [], [], []
    t = 0
    try:
        done = truncated = False
        while not (done or truncated):
            received = channel.observe(obs)
            a = np.asarray(policy.act(received, t), dtype=np.float32).reshape((1,))
            obs, r, done, truncated, _ = env.step(a)
            u.append(float(env.u[0]))
            r_raw.append(float(r))
            lfp_chunks.append(np.asarray(env.theta_mean, dtype=np.float64).copy())
            t += 1
    finally:
        env.close()
    if len(u) != len(mask):
        raise RuntimeError(f'Expected {len(mask)} decisions, got {len(u)}')
    lfp = np.concatenate(lfp_chunks)
    dt = units2sec(params_dict_train['verbose_dt'])
    beta_raw = float(calc_beta_band_power(lfp, dt, BETA_LOW_HZ, BETA_HIGH_HZ))
    filtered, _ = band_pass_envelope(lfp, 1.0 / dt, order=2)
    power = np.abs(np.fft.rfft(filtered) / len(filtered)) ** 2 * 2
    freqs = np.fft.rfftfreq(len(filtered), dt)
    power = filtfilt([1.0] * 12, 5, power)
    beta = float(np.sum(power[(freqs > BETA_LOW_HZ) & (freqs < BETA_HIGH_HZ)]))
    u = np.asarray(u)
    if save_npz is not None:
        np.savez_compressed(save_npz, true_lfp=lfp, physical_amplitudes=u,
                            rewards_raw=np.asarray(r_raw), drop_mask=np.asarray(mask, dtype=np.uint8),
                            dt_seconds=np.array(dt))
    out = {'seed': seed, 'steps': len(u), 'imputation': rule,
           'loss_fraction': float(np.mean(mask)),
           'beta_power': beta, 'beta_power_unfiltered': beta_raw,
           'reward_raw_total': float(np.sum(r_raw)),
           'seconds_elapsed': round(time.perf_counter() - t0, 2)}
    out.update(action_descriptors(u))
    return out


# -------------------------------------------------------------- bookkeeping
def cached_episode(folder: Path, key: str, meta: dict, fn) -> dict:
    """Run fn() once per key; store JSON + npz; skip if already present."""
    folder.mkdir(parents=True, exist_ok=True)
    js = folder / f'{key}.json'
    if js.exists():
        return json.loads(js.read_text())
    res = fn(folder / f'{key}.npz')
    res.update(meta)
    res['key'] = key
    tmp = js.with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, js)
    print(f"  {key:<55} beta={res['beta_power']:.4g} |u|={res['mean_absolute_stimulation']:.2f} "
          f"({res['seconds_elapsed']:.0f}s)", flush=True)
    return res


def model_path(variant: str, train_seed: int) -> Path:
    """variant: 'standard' or 'burst' (training names). Reads the frozen .path file."""
    p = ROOT / 'train_logs' / f'{variant}_seed{train_seed}_steps65536.path'
    if not p.exists():
        raise FileNotFoundError(f'{p} missing: train this seed first')
    mp = Path(p.read_text().strip())
    if not mp.exists():
        raise FileNotFoundError(mp)
    return mp


def load_ppo(path: Path):
    from stable_baselines3 import PPO
    m = PPO.load(str(path), device='cpu')
    if tuple(m.observation_space.shape) != (1, 2340):
        raise ValueError(f'unexpected observation space {m.observation_space.shape} in {path}')
    return m


def write_config(folder: Path, cfg: dict):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg)
    cfg['written_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    (folder / 'config.json').write_text(json.dumps(cfg, indent=2))

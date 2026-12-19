"""DBS-Gym / Imperial BIOE70077: reduced-scale PPO training diagnostic.

Run from the ROOT of the original NevVerVer/DBS-Gym checkout, with the
conda environment `dbs-gym` activated.

Examples:
    python /path/to/reproduce_env0.py --mode baselines
    python /path/to/reproduce_env0_fast.py --mode train --timesteps 1024
    python /path/to/reproduce_env0.py --mode evaluate --model data/reproduction_env0/<run>/ppo_seed10.zip

This diagnostic uses reward scaling and PyTorch CPU thread tuning. It is NOT
a like-for-like reproduction of the original PPO training settings.
No existing experiment directories are deleted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import filtfilt
from environment.env import SpatialKuramoto
from environment.env_configs.env0 import params_dict_train
from environment.utils import (band_pass_envelope, calc_beta_band_power,
                               generate_w0_with_locus, units2sec)


BETA_LOW_HZ = 12.5
BETA_HIGH_HZ = 21.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baselines", "train", "evaluate"), default="baselines")
    parser.add_argument("--neurons", type=int, choices=(64, 512), default=64)
    parser.add_argument("--episode-units", type=float, default=180.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Evaluation seeds")
    parser.add_argument("--train-seed", type=int, default=10)
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument("--reward-scale", type=float, default=1e-4,
                        help="Multiply TRAINING rewards only (raw rewards used for evaluation)")
    parser.add_argument("--torch-threads", type=int, default=1,
                        help="PyTorch CPU threads; one is often faster for small PPO networks")
    parser.add_argument("--model", type=str, default=None, help="Model zip for --mode evaluate")
    parser.add_argument("--output", type=Path, default=Path("data/reproduction_env0"))
    args = parser.parse_args()
    if args.reward_scale <= 0 or args.torch_threads < 1:
        parser.error("--reward-scale must be > 0 and --torch-threads must be >= 1")
    if args.episode_units <= 0 or args.timesteps <= 0:
        parser.error("--episode-units and --timesteps must be positive")
    if args.mode == "evaluate" and not args.model:
        parser.error("--mode evaluate requires --model /path/to/model.zip")
    return args


def environment_parameters(neurons: int, seed: int, episode_units: float):
    """Original env0 settings, with explicitly declared reduced-scale changes."""
    p = deepcopy(params_dict_train)
    if neurons == 64:
        # Preserve the same 3-D geometry proportions as the original 8x8x8 model.
        p.update({
            "num_oscillators": 64,
            "grid_size": [4, 4, 4],
            "locus_center": [2, 2, 2],
            "elec_coords": [[2, 1, 2]],
            "rec_coords": [[1, 1, 1]],
        })
    else:
        # Original 512-neuron env0 configuration is preserved.
        p["num_oscillators"] = 512

    # IMPORTANT: Do NOT shorten the original observation window (130 counts)
    # or transient (200 units). The earlier pilot shortened them and is NOT
    # a credible paper reproduction.
    p["observe_wind_counts"] = 130
    p["transient_state_len"] = 200.0
    p["total_episode_len"] = float(episode_units)  # 5000 in the paper's env0 config
    p["reward_func"] = "bbpow_action"
    p["rand_seed"] = int(seed)
    p["verbose"] = 0
    p["save_events"] = False
    p["log_path"] = None

    # Same generated oscillator frequencies and beta-locus distribution
    # for different stimulation policies at a given evaluation seed.
    np.random.seed(seed)
    w0, coords, grid, w0_base, locus, mask = generate_w0_with_locus(
        neurons,
        p["grid_size"],
        p["coord_modif"],
        locus_center=p["locus_center"],
        locus_size=p["locus_size"],
        wmuL=p["wmuL"],
        wsdL=p["wsdL"],
        show=False,
    )
    p.update({
        "w0": w0,
        "w0_without_locus": w0_base,
        "locus_without_w0": locus,
        "locus_mask": mask,
        "neur_coords": coords,
        "neur_grid": grid,
    })
    return p


def make_env(neurons, seed, episode_units):
    return SpatialKuramoto(params_dict=environment_parameters(neurons, seed, episode_units))


def get_version(module_name):
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return "not installed"


def git_sha():
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=True, timeout=5)
        return p.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def new_output_directory(base, mode):
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = base / f"{timestamp}_{mode}"
    out.mkdir(parents=False, exist_ok=False)
    return out


def save_run_config(out, args):
    config = {
        "source_paper": "Kuzmina et al., KDD 2025, DOI 10.1145/3711896.3737397",
        "source_repository": "https://github.com/NevVerVer/DBS-Gym",
        "upstream_git_commit": git_sha(),
        "mode": args.mode,
        "neurons": args.neurons,
        "original_neurons": 512,
        "original_grid_size": [8, 8, 8],
        "new_grid_size": [4, 4, 4] if args.neurons == 64 else [8, 8, 8],
        "original_total_episode_len": 5000,
        "episode_units": args.episode_units,
        "observation_window_counts": 130,
        "transient_units": 200.0,
        "evaluation_seeds": args.seeds,
        "train_seed": args.train_seed,
        "training_timesteps": args.timesteps,
        "training_only_reward_scale": args.reward_scale,
        "pytorch_cpu_threads": args.torch_threads,
        "training_checkpoint_frequency_env_steps": 512,
        "beta_frequency_band_hz": [BETA_LOW_HZ, BETA_HIGH_HZ],
        "beta_method": "Original aDBS_RL/evaluate_HF_DBS.py spectral estimator, and raw check",
        "energy_method": "sum absolute applied amplitudes, analogous to original evaluator",
        "physical_action_bounds": [-5, 5],
        "note": "Reduced-scale diagnostic, not an exact published-score reproduction."
                " HF-DBS is modeled as action=+1 at every environment step.",
        "hardware": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version,
        "numpy": np.__version__,
        "jax": get_version("jax"),
        "gymnasium": get_version("gymnasium"),
        "stable_baselines3": get_version("stable_baselines3"),
        "torch": get_version("torch"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def one_episode(neurons, seed, episode_units, condition, policy, out):
    """Paired evaluation: each condition re-generates identical neural params."""
    env = make_env(neurons, seed, episode_units)
    obs, _ = env.reset(seed=seed)
    rewards = []
    physical_amplitudes = []
    normalized_actions = []
    lfp_chunks = []
    t0 = time.perf_counter()
    terminated = truncated = False
    try:
        while not (terminated or truncated):
            if policy is None:
                # OFF: normalized 0, so physical amplitude 0.
                action = np.array([0.0], dtype=np.float32)
            elif isinstance(policy, (float, int)):
                # HF-DBS: normalized +1, so physical amplitude +5.
                action = np.array([float(policy)], dtype=np.float32)
            else:
                action, _ = policy.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32).reshape((1,))
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            normalized_actions.append(float(action[0]))
            physical_amplitudes.append(float(env.u[0]))
            # The original evaluation code uses the true population LFP.
            lfp_chunks.append(np.asarray(env.theta_mean, dtype=np.float64).copy())
    finally:
        env.close()

    # Full-episode spectral power, unlike the earlier pilot's average of
    # short-window powers. First calculate the direct, unfiltered estimate.
    lfp = np.concatenate(lfp_chunks)
    dt_seconds = units2sec(params_dict_train["verbose_dt"])
    beta_power_raw = float(calc_beta_band_power(lfp, dt_seconds,
                                                BETA_LOW_HZ, BETA_HIGH_HZ))

    # Reproduce the published repository's evaluation method, from
    # aDBS_RL/evaluate_HF_DBS.py::calc_psd_for_simple_eval. This deliberately
    # includes its band-pass and its unusual smoothing procedure, so we can
    # compare against its reported beta-power metric. We retain the raw
    # estimate above as an independent sensitivity check.
    lfp_filtered, _ = band_pass_envelope(lfp, 1.0 / dt_seconds, order=2)
    spectrum = np.abs(np.fft.rfft(lfp_filtered) / len(lfp_filtered))**2 * 2
    freqs = np.fft.rfftfreq(len(lfp_filtered), dt_seconds)
    spectrum = filtfilt([1.0] * 12, 5, spectrum)
    band = (freqs > BETA_LOW_HZ) & (freqs < BETA_HIGH_HZ)
    beta_power = float(np.sum(spectrum[band]))
    np.savez_compressed(out / f"lfp_{condition.replace(' ', '_')}_seed{seed}.npz",
                        true_lfp=lfp, normalized_actions=normalized_actions,
                        physical_amplitudes=physical_amplitudes, rewards=rewards,
                        sample_dt_seconds=dt_seconds)
    return {
        "seed": seed,
        "condition": condition,
        "n_steps": len(rewards),
        "beta_power": beta_power,
        "beta_power_unfiltered": beta_power_raw,
        "reward_total": float(np.sum(rewards)),
        "stim_sum_abs": float(np.sum(np.abs(physical_amplitudes))),
        "stim_mean_abs": float(np.mean(np.abs(physical_amplitudes))),
        "run_seconds": round(time.perf_counter() - t0, 2),
    }


def write_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(args, out, policy=None):
    conditions = [("OFF", None), ("HF-DBS", 1.0)]
    if policy is not None:
        conditions.append(("PPO", policy))
    records = []
    for seed in args.seeds:
        for label, controller in conditions:
            print(f"Running {label}, seed {seed}...", flush=True)
            record = one_episode(args.neurons, seed, args.episode_units,
                                 label, controller, out)
            records.append(record)
            print(f"  beta={record['beta_power']:.6g}, "
                  f"reward={record['reward_total']:.1f}, "
                  f"amplitude={record['stim_mean_abs']:.3f}", flush=True)

    off_by_seed = {r["seed"]: r for r in records if r["condition"] == "OFF"}
    for rec in records:
        denominator = off_by_seed[rec["seed"]]["beta_power"]
        rec["beta_percent_of_OFF"] = 100 * rec["beta_power"] / denominator if denominator > 0 else float("nan")
        rec["beta_reduction_percent"] = 100 - rec["beta_percent_of_OFF"]
    write_csv(out / "evaluation.csv", records)
    print("\nPaired evaluation (lower beta % of OFF is better):")
    for label, _ in conditions:
        subset = [x for x in records if x["condition"] == label]
        print(f"{label:6s} beta % of OFF = {np.mean([x['beta_percent_of_OFF'] for x in subset]):.2f}%"
              f" | mean physical amplitude = {np.mean([x['stim_mean_abs'] for x in subset]):.3f}")
    return records


def main():
    args = parse_args()
    if not (Path("environment") / "env_configs" / "env0.py").exists():
        raise SystemExit("ERROR: run this from inside the original DBS-Gym folder.")
    out = new_output_directory(args.output, args.mode)
    save_run_config(out, args)
    print(f"Results directory: {out}")
    print("Original env0: 512 neurons, 130 observation counts, 200 transient units,")
    print("5000 episode units. Changed-scale settings are saved in config.json.\n")

    if args.mode == "baselines":
        evaluate(args, out)
    elif args.mode == "train":
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback

        # This controls *PyTorch optimisation* only, not the neural simulation.
        # SB3 recommends trying one CPU thread when PPO becomes very slow.
        torch.set_num_threads(args.torch_threads)

        class TrainingRewardScale(gym.RewardWrapper):
            """Rescale PPO's training rewards without changing the env's physics."""
            def __init__(self, env, reward_scale):
                super().__init__(env)
                self.reward_scale = reward_scale

            def reward(self, reward):
                return float(reward) * self.reward_scale

        # Scaling rewards is a *diagnostic training modification*, not part of
        # the original DBS-Gym reproduction. The evaluated rewards stay raw.
        original_train_env = make_env(args.neurons, args.train_seed, args.episode_units)
        train_env = TrainingRewardScale(original_train_env, args.reward_scale)
        model = PPO("MlpPolicy", train_env, n_steps=128, verbose=1,
                    device="cpu", seed=args.train_seed)
        checkpoint = CheckpointCallback(
            save_freq=512,
            save_path=str(out),
            name_prefix=f"ppo_seed{args.train_seed}_checkpoint",
        )
        start = time.perf_counter()
        model_file = out / f"ppo_seed{args.train_seed}"
        interrupted = False
        try:
            model.learn(total_timesteps=args.timesteps, callback=checkpoint)
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted by user. Saving current PPO model...", flush=True)
        finally:
            model.save(str(model_file))
            train_env.close()
            print(f"PPO training elapsed: {time.perf_counter() - start:.1f} seconds")
            print(f"Saved model (possibly incomplete): {model_file}.zip")
        if not interrupted:
            evaluate(args, out, policy=model)
        else:
            print("Incomplete diagnostic training: evaluation intentionally skipped.")
    elif args.mode == "evaluate":
        from stable_baselines3 import PPO
        policy = PPO.load(args.model, device="cpu")
        evaluate(args, out, policy=policy)
    print(f"\nSaved all results under: {out}")
    print("This is reduced-scale evidence, NOT a validated reproduction of paper Table 1 yet.")


if __name__ == "__main__":
    main()

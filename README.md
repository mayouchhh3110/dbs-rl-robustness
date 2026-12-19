# Observation Dropouts as Hidden Action Persistence: A Controlled Study of PPO-Based Adaptive Deep Brain Stimulation

BIOE70077 Reinforcement Learning for Bioengineers, Imperial College London, 2026-27.
Author: May Tazi Mezalek (CID 02500919).
Repository: https://github.com/mayouchhh3110/dbs-rl-robustness (this submission is tag `v1.2`).

## Coursework task

Adaptive deep brain stimulation (aDBS) relies on continuous local field potential (LFP) sensing, but
implanted sensing drops out in bursts. The question this project answers is:

> Does training a PPO controller with sustained bursts of lost LFP observations make it more robust
> to such losses than standard PPO, in the DBS-Gym spatial Kuramoto benchmark (Env0)?

Pre-registered hypothesis (protocol frozen 10 Dec 2026, `docs/FINAL_RESEARCH_PROTOCOL.md`): the
dropout-aware agent loses less beta suppression than the standard agent when 20% of observations
are lost in 10- or 25-step bursts and filled by last-observation-carried-forward (LOCF), tested by
a paired difference-in-differences over training seeds.

Headline results (all in the paper and in `results/raw/data/FINAL_BIOE70077/analysis/paper_numbers.md`):
the hypothesis was not supported at either training budget; observation loss *lowered* beta power
because, under LOCF, a deterministic policy holds its action through a burst; deliberately holding
actions reproduced the effect and zero imputation removed it.

## Source paper and repository

- Paper: E. Kuzmina, D. Kriukov, M. Lebedev and D. V. Dylov, "DBS-Gym: Benchmarking reinforcement
  learning for adaptive deep brain stimulation", KDD 2025, doi:10.1145/3711896.3737397,
  arXiv:2505.09624.
- Repository: https://github.com/NevVerVer/DBS-Gym, commit
  `aa0b10b9502e4f62dea755ce6468da024235c319` (the repository has no tags or releases), MIT licence.
  No tracked file of DBS-Gym was modified (see `results/raw/data/FINAL_BIOE70077/repository_snapshot.txt`).
- PPO implementation: Stable-Baselines3 2.7.0 (MIT licence).

## Your contribution

Inherited, not mine: the DBS-Gym simulator and Env0 configuration (`environment/` in DBS-Gym), and
the PPO algorithm from Stable-Baselines3. DBS-Gym is not copied into this repository; it is
cloned at the commit above by `scripts/setup_dbsgym.sh`.

Mine (everything in `src/`, `scripts/` and `configs/`):

- a scaled reproduction of the DBS-Gym Env0 result (64 instead of 512 oscillators, 65,536 and
  262,144 instead of 2.4M training steps) with OFF, random and high-frequency (HF) references
  (`src/reproduce_env0_fast.py`, `src/dbs_signal_loss.py`, `src/run_final_baselines.py`);
- the burst observation-loss model and wrapper (`src/dbs_burst_loss_stable.py`: `burst_mask`,
  `ObservationChannel`, `BurstObservation`, `schedule`, with LOCF and zero imputation);
- the pre-registered paired experiment: standard vs dropout-aware PPO, matched budgets, 10 training
  seeds per arm, held-out simulated patients 101-103 (`scripts/run_final_training.sh`,
  `scripts/run_final_evaluation.sh`, `scripts/run_all_extended.sh`);
- post-hoc mechanism analyses: held random actions, constant amplitudes, intact-observation action
  holding, zero vs LOCF imputation, learning curves (`src/ext_common.py`,
  `src/extended_experiments.py`);
- a 4x training-budget control (`src/budget_experiments.py`, `scripts/run_budget.sh`) and an
  exploratory persistence-aware PPO with action repeat (`src/train_persistent.py`,
  `scripts/run_night3.sh`);
- the statistical analysis (training seed as the unit, 95% t-intervals, bootstrap, paired
  difference-in-differences) and all figures and tables (`scripts/analyze_all.py`).

Development and pilot scripts that are not used for any reported result are kept in
`src/pilots/` for transparency; pilot runs are documented in `results/pilots/`.

## Installation

Measured on macOS 15 (Darwin 24.0.0), Apple M2, CPU only. Exact versions are in `requirements.txt`
(`pip freeze` of the environment used for every run).

```bash
conda create -n dbs-gym python=3.10 -y      # runs used Python 3.10.22
conda activate dbs-gym
pip install -r requirements.txt             # stable_baselines3==2.7.0, torch==2.14.1, jax==0.5.3, gymnasium==1.1.1, ...
```

## Data and environment setup

There is no dataset: data come from interaction with the open-source DBS-Gym simulator.

```bash
bash scripts/setup_dbsgym.sh   # clones DBS-Gym at commit aa0b10b into ./DBS-Gym and copies src/ and scripts/ into it
cd DBS-Gym                     # every command below is run from the DBS-Gym root
```

`setup_dbsgym.sh` also copies `results/raw/data/` into `DBS-Gym/data/`, so the analysis can be
rerun without retraining. Per-episode action traces (`seed*_*.npz`: stimulation amplitudes, loss mask and rewards for every decision) are included next to each main and 4x-budget evaluation CSV; the full LFP traces were left out for size.

Trained models (50 final agents: 20 at 65,536 steps, 20 at 262,144 steps, 10 persistence-aware)
are attached to the v1.2 release:
https://github.com/mayouchhh3110/dbs-rl-robustness/releases/tag/v1.2 (`trained_models_v1.0.zip`).
Unzip it in the DBS-Gym root: it restores each `ppo_last.zip` at the path recorded in the
`*.path` files. Intermediate checkpoints are not included because of their size.

## Running the experiments

Fixed settings for every PPO agent (also in each run's `config.json` in `configs/`):
64 oscillators (4x4x4 grid), Stable-Baselines3 PPO, `MlpPolicy` 64-64, learning rate 1e-4,
`n_steps` 512, batch 128, 4 epochs, `target_kl` 0.02, clip 0.2, gamma 0.99, GAE lambda 0.95,
reward r = -1e4 * P_beta - 1e-2 * |u| scaled by 1e-4 for training, u = 5a with a in [-1, 1],
training episode 5000 time units, evaluation episode 900 units (1000 decisions), deterministic
evaluation policy.

Seeds: training seeds 20-22 (pre-registered) and 23-29 (added before any evaluation of them);
held-out evaluation patients (simulation seeds) 101, 102, 103; pilot evaluation seeds 42-44 were
used only during development and never for reported results. Burst masks are seeded by
`1_020_037 + sim_seed * 10_007 + L * 113 + round(p * 1000)`, so both arms see identical losses.
Dropout-aware training: 20% of observations lost in 10-step bursts, LOCF. Evaluation: intact,
20% loss in 10-step bursts and 20% loss in 25-step bursts.

```bash
# Baseline references (OFF, random U[-5,5] every decision, HF constant +5)
python run_final_baselines.py --eval-seeds 101 102 103 --eval-episode-units 900

# Main experiment, one agent (VARIANT = standard | burst), 65,536 steps
python -u dbs_burst_loss_stable.py --mode train --variant standard --seed 20 --timesteps 65536 \
  --n-steps 512 --batch-size 128 --n-epochs 4 --learning-rate 0.0001 --target-kl 0.02 \
  --train-drop-fraction 0.20 --train-burst-length 10

# Paired evaluation of one training seed on the held-out patients
python -u dbs_burst_loss_stable.py --mode evaluate --standard-model <standard ppo_last.zip> \
  --robust-model <burst ppo_last.zip> --eval-seeds 101 102 103 --eval-episode-units 900 \
  --drop-fraction 0.20 --burst-lengths 10 25

# The same, end to end, as actually run (resumable; finished jobs are skipped)
bash run_final_training.sh && bash run_final_evaluation.sh   # seeds 20-22 (pre-registered)
bash run_all_extended.sh                                      # seeds 23-29 + mechanism analyses
SEEDS="20 21 22 23 24 25 26 27 28 29" bash run_budget.sh      # 4x budget (262,144 steps, checkpoints every 32,768)
bash run_night3.sh                                            # persistence-aware PPO (k = 8) + budget seeds 25-29
```

Post-hoc analyses only (no training): `python extended_experiments.py --part {controls,zeros,repeat,curves}`,
`python budget_experiments.py --part {curves,repeat,zeros}`, `python train_persistent.py --mode evaluate`.
Each run writes a `config.json` with every setting, its log and its raw per-episode results.

## Expected runtime

On a MacBook Air (Apple M2, CPU only, one process per agent unless stated):

| Job | Time |
|---|---|
| One agent, 65,536 steps | 14.1-15.3 min (median 14.2); 20 agents 4.8 h |
| One agent, 262,144 steps (two trained in parallel) | 61-85 min; 20 agents 23.6 h of CPU time |
| One persistence-aware agent (65,536 environment steps) | 16-20 min; 10 agents 3.0 h |
| One evaluation episode (1000 decisions) | about 55 s |
| Paired evaluation of one training seed (18 episodes) | about 17 min |
| Post-hoc analyses (746 episodes) | 11.4 h |
| `analyze_all.py` | about 1 min |
| Whole study | about 50 CPU hours |

## Regenerating figures and tables

From the DBS-Gym root after `setup_dbsgym.sh` (no simulator or training needed):

```bash
python analyze_all.py
```

It reads the raw logs and per-episode results in `data/FINAL_BIOE70077/` and writes every table,
every number quoted in the paper (`analysis/paper_numbers.md`) and every figure
(`analysis/figures/*.pdf`). Paper figure to file:

| Paper | File |
|---|---|
| Table III (reproduction) and in-text statistics | `analysis/paper_numbers.md`, `table_main_summary.csv`, `table_budget_summary.csv` |
| Fig. 1, learning curves | `fig_budget_learning_curves.pdf` |
| Fig. 2, main comparison | `fig_main_beta.pdf` |
| Fig. 3, net drive at 4x budget | `fig_budget_net_drive.pdf` |
| Fig. 4, held random and constant stimulation | `fig_mechanism_controls.pdf` |
| Fig. 5, action holding vs LOCF | `fig_action_hold_vs_locf.pdf` |
| Fig. 6, imputation | `fig_imputation.pdf` |

`figures/` holds the PDFs exactly as they appear in the paper. Re-evaluating the saved models gives
identical results (checked: 0 difference over 20 agents).

## Known limitations

- Scaled reproduction: 64 instead of 512 oscillators and at most 262,144 instead of 2.4M training
  steps, so absolute numbers are not comparable with the source paper and the network responds
  more strongly to constant stimulation.
- Most policies are still far from the best achievable beta suppression; fully trained or
  differently tuned controllers could behave differently.
- Memoryless MLP policies only; a recurrent or stale-aware policy could use the missing-data
  pattern.
- One simulated network (Env0), three held-out simulated patients, one loss rate (20%) and two
  burst lengths; no real sensor-failure data.
- The mechanism analyses, the 4x-budget control and the persistence-aware PPO are post hoc. The
  persistence-aware PPO was matched in environment steps, so it received eight times fewer policy
  updates; its failure to learn reflects that budget.
- Simulation only: nothing here shows that losing LFP data would help a patient.

## Generative AI acknowledgement and collaboration

I used GPT-6 (OpenAI, https://chatgpt.com) to help me choose between candidate topics and design
the study, and for coding help (training, evaluation and plotting scripts) and drafting.
I used Claude (Opus 5.5, Anthropic, https://claude.ai), with web search and browsing, to review my
work against the coursework brief, help analyse my logged results, write analysis scripts, verify
references, and draft and edit text. All experiments were run on my own computer. I confirm that
the submitted work is my own and that every reported result comes from my own logged runs.

No collaboration with other students.

## Citation and licence

- DBS-Gym: Kuzmina et al., KDD 2025 (citation above), https://github.com/NevVerVer/DBS-Gym,
  MIT licence; its licence text is reproduced in `licenses/DBS-Gym_LICENSE` when available.
- Stable-Baselines3: A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning
  implementations", JMLR 22(268), 2021, MIT licence.
- PPO: J. Schulman et al., "Proximal policy optimization algorithms", arXiv:1707.06347, 2017.
- Other dependencies (JAX, PyTorch, Gymnasium, NumPy, SciPy, pandas, Matplotlib) under their own
  licences, versions in `requirements.txt`.
- This repository's own code: MIT licence, see `LICENSE`. See `NOTICE.md` for attribution.

## Repository layout

```
README.md            this file
LICENSE, NOTICE.md   licence of this code, attribution for reused material; licenses/ third-party texts
requirements.txt     exact package versions (pip freeze)
docs/                pre-registered protocol (frozen 10 Dec 2026)
src/                 experiment code (copied into the DBS-Gym root to run); src/pilots/ development scripts
scripts/             run scripts, setup_dbsgym.sh, analyze_all.py, plot_final_results.py
configs/             config.json of every training run and evaluation reported in the paper (see configs/INDEX.csv)
results/raw/data/    raw logs, per-episode results and analysis outputs, same layout as in DBS-Gym/data/
results/pilots/      configs and summaries of pilot runs not used for reported results
figures/             figures as they appear in the paper
```

# BIOE70077 — three-day evidence-first final protocol

**Frozen decision (10 December 2026).** Study Parkinson's disease aDBS with Kuzmina et al.'s DBS-Gym and SB3 PPO. Research task: **How do contiguous LFP observation dropouts affect PPO-based aDBS, and does dropout-aware training mitigate their impact?** No assumption of improvement. The official coursework deadline shown in the uploaded brief is **Monday 11 January 2027 (time in Canvas)**; the student has requested completion within **three days**, so use that stricter working deadline.

## 1. Mandatory guidance read

Primary source: *Coursework Brief — Research Paper 2026-27 Version 1.0*, issued for Imperial College London BIOE70077, sections 1–15. Supporting sources: Dr Faraz Janan's one-page *Research workflow* and *BIOE70077 project workbook.xlsx*. The interactive Coursework support page listed in the PDF was not accessible from the browsing tool; the brief explicitly takes precedence. Nothing in this protocol replaces Canvas instructions or a later version of the brief.

Five equal assessment criteria (20 marks each): **(1)** testable task + distinct contribution; **(2)** correct RL methodology + organized and verified literature; **(3)** credible reproduction and fair multi-seed controlled comparison; **(4)** uncertainty, analysis, competing explanations, limitations; **(5)** clear paper and completely reproducible code/results. A missing mandatory task requirement places its related criterion into the lowest band. A distinction-level mark (70%+) requires exceptional quality across categories, not merely valid code. Do not promise a particular mark.

Non-negotiable requirements: published source paper and code version; working baseline; credible/full or explained scaled reproduction of *published RL results*, including evidence above random; testable hypothesis; original well-delimited modification; matched budgets and multiple seeds; measurable outcomes, uncertainty and explicit limitations; source code with recorded config + raw logs; PDF + supplementary ZIP + public code repo; accurate literature and explicit generative-AI disclosure. User must check the actual Canvas deadline/time.

## 2. Why keep this direction

The original scientific source (Kuzmina, Kriukov, Lebedev & Dylov, KDD 2025, doi:10.1145/3711896.3737397) reports **Env0 PPO low-beta power 66.4±15.2% of OFF; Random DBS 85.8±19.4%; HF-DBS 19.8±1.9%**, at **512 neurons and ~2.4 million online steps** (article Table 1 and Section 4.1). Original source: https://arxiv.org/abs/2505.09624 ; repo: https://github.com/NevVerVer/DBS-Gym . Our first 8,192-step PPO reached about 75% of OFF on simulation seeds 42–44 but had one training seed and no Random comparison, so it is **a pilot, not a verified reproduction**. Its results are promising but not a completed paper claim.

Authors already model noise, drift, and spatial partial observability. Our specific *contiguous missing full LFP windows and training exposure* is a narrower question, not a claim to be the first ever sensor-robust RL controller. The paper itself does not appear to report the exact sustained missing-window comparison; related literature must be checked and cited.

The prior 32,768-step PPO (seed 10, learning rate 3e-4, n_steps128, 10 epochs) ended with approx_kl around 0.51, clip_fraction about .47 and explained_variance -2.79: inappropriate to use as clean final baseline without explicit caveat. The 8,192-step robust models were trained on **IID packet drops**, not sustained bursts; comparisons of those pilots DO NOT validate a burst-trained agent. Do not discard their raw files; archive under `exploratory/` and label them as pilots in the README.

## 3. Hypothesis and contribution

**Independent variables:** policy training (clean LFP vs 20% randomly placed **10-step contiguous** missing LFP windows); evaluation condition (intact, 20% lost as 10-step bursts, 20% lost as 25-step bursts). This is a two-by-three comparison. Fix all other parameters.

**Primary hypothesis:** in held-out simulation seeds, burst-trained PPO has a **smaller increase in beta-band power from intact to interrupted observations** than clean-trained PPO. It is falsified if no reproducible advantage is observed. The 25-step condition is a predeclared out-of-distribution stress test, not selected post-hoc as a positive result.

**Implementation:** a Gymnasium observation wrapper replaces missed entire LFP windows with the most recent valid window (LOCF), without modifying neural dynamics, reward, or the true LFP used for evaluation. Both trained policies face IDENTICAL masks and stimulation dynamics per simulation seed. No clinical efficacy claims: this is an in-silico study.

**Secondary outcomes:** (a) absolute beta-band power compared with same-seed DBS OFF and Random DBS; (b) mean absolute physical stimulation `mean(|u|)`; (c) mean squared amplitude `mean(u²)` as an *uncalibrated proxy*, not verified physical battery energy; (d) full original raw return and optional PPO learning diagnostics. Use a single PSD estimator consistently for all methods; provide the alternative estimator as sensitivity analysis if time. Do not infer better neural control from KL or explained variance alone.

## 4. Precommitted final experiments

| Choice | Frozen plan | Reason |
|---|---|---|
| Environment | DBS-Gym Env0, 64 oscillators (4³) | 512-oscillator original is too expensive; disclose smaller sensor/electrode geometry and effects |
| Learning method | Stable-Baselines3 PPO (`MlpPolicy`) | Same algorithm both arms; original tested PPO |
| Training seeds | **20, 21, 22**, independently trained in each arm | Pilot used seed 10, so final seeds are new |
| Final evaluation seeds | **101, 102, 103**, used for all agents | Pilot seeds 42–44 have already informed method choices |
| Budget | **65,536 environment steps per model** | 3 train seeds × 2 methods, equal budgets |
| PPO hyperparams | `n_steps=512`, `batch_size=128`, `n_epochs=4`, `learning_rate=1e-4`, `target_kl=0.02`, `clip_range=0.2` | Conservative update recipe fixed using development runs; not claimed to match authors |
| Reward | Authors' `bbpow_action` reward scaled by `1e-4` to optimizer only; physical raw reward recorded | Same optimization rescaling on both arms; report as departure from authors |
| Training episode | 5,000 simulation units (~5,555 steps) | Avoid costly repeated environment reset; same episode as original config |
| Evaluation episode | 900 simulation units (~1,000 steps) | Cost-controlled protocol; shorter than source's 1,500-step evaluations; disclose |
| Dropout during training | clean: 0; robust: fixed-count 20%, bursts of 10 | Single manipulated condition |
| Dropout during evaluation | 0%, 20%-burst10, 20%-burst25 | Identical evaluation masks across agents for same seed |
| Non-learning baselines | OFF, Random uniform amplitude [-5,5], HF-DBS at +5 | Critical: reproduced PPO should be compared with Random as in source paper |
| Statistical reporting | Treat 3 **training seeds** as independent units; average each over the 3 evaluation seeds, report mean ± SD, individual points and paired differences; no p-value overclaim | 9 episodes per method are not 9 independent training replications |

**STOP RULE:** these are the final 6 training runs. Do not change hyperparams based on final evaluation seeds. If the PPO is weak, report it transparently, compare with Random, and frame the article as a controlled failure/robustness study. The same hypothesis and two conditions stay in the paper; no further ad hoc tuning runs. Do not claim reproduced original PPO performance if matched random beats it or qualitative behavior fails.

## 5. Execute exactly once (three days)

### Day 1 — reproducibility and training (start now)

1. Place the kit files at the **root of the existing `DBS-Gym` checkout**. Activate your existing `(dbs-gym)` conda environment. Back up any existing files before replacing.
2. `bash run_final_training.sh` — trains six policies sequentially with independent seeds (20/21/22; standard/burst), records stdout/stderr, checkpoints, full JSON configs, Git snapshot, package versions, and an index of model paths. Resumes completed runs on rerun.
3. While the training is running, draft Introduction, Related Work, Methodology, Experimental Design and Limitations. Do not wait for results to start writing.
4. Check final `ALL_TRAININGS_COMPLETED=` and ensure `model_manifest.csv` has 6 completed models.

### Day 2 — final independent evaluation + figures

1. `bash run_final_evaluation.sh` — evaluates each training-seed pair on unseen 101/102/103 with intact/10/25 burst masks; exact source-data `.npz`, `evaluation.csv`, and config files saved automatically.
2. `python run_final_baselines.py` — independently evaluates OFF, Random DBS and HF-DBS on the SAME final evaluation seeds.
3. `python plot_final_results.py` — regenerates paired PPO figures and a paper-ready summary CSV **from genuine raw runs**. Inspect individual training seeds and check beta changes against amplitude/energy proxies.
4. Write Results and Discussion without cherry-picking favorable conditions. State whether hypothesis was supported, unsupported or inconclusive; discuss alternative explanations: more stimulation, strong action saturation, stochasticity, weak PPO critic, scaled geometry, LOCF imputation, short runs.

### Day 3 — paper and reproducibility audit

1. Finish **8–10 pages two-column** (allowed 6–12 including references) with all 15 required elements IN ORDER: title; name/CID/repository; 150–250-word abstract; 4–6 keywords; introduction with numbered contributions; related work; methodology; experimental design; results; discussion; limitations; conclusion; code/data availability; AI acknowledgements; references.
2. Prepare public GitHub repository with original commit/version, scripts, configs, source attribution/license, links to large checkpoints if shared. Do not put the paper publicly before marking.
3. Supplementary ZIP: `README.md`, `src/`, `configs/`, `scripts/`, `results/raw/`, `figures/`, `requirements_pinned.txt` or `environment.yml`, reuse and AI acknowledgments; README with exact run commands and computer/runtime, source commit, expected outputs, figure recreation.
4. Check every sentence with a factual number against `evaluation.csv` or the source paper. Cite all external papers; NEVER fabricate, estimate or embellish results. Ensure every figure has self-contained caption, axis, units and an explicit reference in the body.
5. Create `FirstName_LastName.pdf` and `FirstName_LastName_supplementary.zip` and upload both to Canvas. The official brief lists 11 January 2027; confirm Canvas and obey user's nearer personal deadline.

## 6. Direct mapping from mark scheme to the evidence

| Criterion /20 | Deliverable strongest for that criterion |
|---|---|
| Coursework task & contribution | Sharp missing-window hypothesis, falsifiable, original burst wrapper, literature positioning, clear own-vs-inherited separation. |
| Method & literature | Explain Kuramoto model, LFP/PSD observation, action scaling, full original reward, actor-critic PPO/GAE/clipping/gamma, paper assumptions and domain limits; themed references. |
| Baseline & experimental design | Exact source version, transparent scaled reproduction, Random/HF/OFF references, 6 matched training runs, 3 held-out evaluation seeds, no tuning on test. |
| Results & critical analysis | Beta response, paired robustness differences, stimulation proxy, mean±SD across training seeds, failure modes, honest negative results, comparison with source. |
| Writing & reproducibility | 15-part research paper, exact first-page code URL and CID, 6–12 pages two columns, code+ZIP+README+logs+figures regenerable, AI disclosure. |

**Top-band warning:** The professor writes that 70%+ requires an exceptional submission and asks whether it would resemble a strong workshop accept. A reproducible, rigorous project is necessary but not sufficient for 85–90%; the final data and strength of the scientific discussion determine the ceiling.

## 7. Article structure (target 9 pages)

Page 1 — title, CID, GitHub link, abstract (write LAST after results), keywords, Introduction and numbered contributions.

Pages 2–3 — structured Related Work (aDBS, DBS-Gym, sensor dropout/robust RL) and Methodology (Kuramoto environment; PPO; low beta; reward, actions; clean/robust wrappers).

Page 4 — Experimental Design (Table 1 configurations; source-vs-scaled table; seed design, protocols, metrics, limitations in advance).

Pages 5–6 — Results (Fig 1: beta vs outage; Fig 2: paired differences; Fig 3: stimulation burden; published-vs-scaled baseline table; individual seed points).

Pages 7–8 — Discussion (hypothesis and competing explanations; honest baseline gap, reward-scale and geometry confounds), Limitations, Conclusion.

Page 9 (adjust as needed) — code/data availability, AI acknowledgment, full accurate References. **All elements, including references, count within 12 pages.**

## 8. Sources and verification

- The **official BIOE70077 coursework PDF** and professor's one-page *Research workflow* (user-supplied).
- Kuzmina et al. (2025), *Neurophysiologically Realistic Environment for Comparing Adaptive Deep Brain Stimulation Algorithms in Parkinson's Disease*, KDD. https://arxiv.org/abs/2505.09624 ; https://doi.org/10.1145/3711896.3737397 ; https://github.com/NevVerVer/DBS-Gym .
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*. https://arxiv.org/abs/1707.06347 .
- Raffin et al. (2021), *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. https://jmlr.org/papers/v22/20-1364.html .

**Current evidence limitation:** the final training/evaluation protocols are code-reviewed and syntax-checked, but not executed in this container (the DBS-Gym JAX environment and 3-day Mac runs are on the student's machine). Do not treat any expected output here as experimental data.

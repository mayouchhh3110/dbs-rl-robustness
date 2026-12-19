"""Regenerate EVERY table, number and figure of the paper from logged raw results.

Run from the DBS-Gym root:   python analyze_all.py
Inputs (read-only): data/FINAL_BIOE70077/{evaluation_logs, baselines, train_logs, extended}
Outputs:            data/FINAL_BIOE70077/analysis/   (CSV tables, paper_numbers.md, figures/*.pdf|png)

Statistics: the independent unit is the TRAINING seed. Each agent's score is first averaged over
the held-out simulation seeds; we then report the mean over training seeds with a 95% percentile
bootstrap CI (10,000 resamples, fixed RNG) and, for comparison, a t-interval. Paired contrasts
(e.g. dropout-aware minus standard) are formed within training-seed identifiers before averaging.
Parts that have not been run yet are skipped with a message.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('data/FINAL_BIOE70077')
OUT = ROOT / 'analysis'
FIG = OUT / 'figures'
EXT = ROOT / 'extended'
TRAIN_SEEDS = list(range(20, 30))
METHODS = ['standard', 'robust']
METHOD_NAME = {'standard': 'Standard PPO', 'robust': 'Dropout-aware PPO'}
CONDS = ['intact', 'burst10', 'burst25']
COND_NAME = {'intact': 'Intact', 'burst10': '10-step bursts', 'burst25': '25-step bursts'}
# Validated categorical slots 1-2 (dataviz reference palette, light mode) + neutral references.
COL = {'standard': '#257de0', 'robust': '#f47230'}
REF = '#666666'
INK = '#191919'
RNG_SEED = 20261217
NBOOT = 10_000

LINES: list[str] = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


# --------------------------------------------------------------- statistics
def boot_ci(x, nboot=NBOOT, seed=RNG_SEED):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(nboot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def t_ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float('nan'), float('nan'))
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def describe(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    b, t = boot_ci(x), t_ci(x)
    return {'n': len(x), 'mean': float(x.mean()) if len(x) else float('nan'),
            'sd': float(x.std(ddof=1)) if len(x) > 1 else float('nan'),
            'boot_lo': b[0], 'boot_hi': b[1], 't_lo': t[0], 't_hi': t[1],
            'n_negative': int((x < 0).sum()), 'n_positive': int((x > 0).sum())}


def fmt(d, unit=' pp'):
    return (f"{d['mean']:+.2f}{unit} [95% t-CI {d['t_lo']:+.2f}, {d['t_hi']:+.2f}; bootstrap {d['boot_lo']:+.2f}, "
            f"{d['boot_hi']:+.2f}], n={d['n']} ({d['n_negative']} negative / {d['n_positive']} positive)")


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def action_desc(u):
    from ext_common import action_descriptors
    return action_descriptors(u)


# ------------------------------------------------------------------ loading
def load_main():
    rows, off = [], {}
    for t in TRAIN_SEEDS:
        ref = ROOT / 'evaluation_logs' / f'paired_trainseed{t}.path'
        if not ref.exists():
            continue
        csvp = Path(ref.read_text().strip())
        if not csvp.exists():
            say(f'WARNING: {csvp} listed but missing')
            continue
        for r in read_csv(csvp):
            s = int(r['seed'])
            if r['condition'] == 'OFF':
                off.setdefault(s, []).append(float(r['beta_power']))
                continue
            method, cond = r['condition'].split('_', 1)
            row = {'train_seed': t, 'sim_seed': s, 'method': method, 'condition': cond,
                   'beta_power': float(r['beta_power']), 'beta_pct_off': float(r['beta_percent_of_OFF']),
                   'reward_raw_total': float(r['reward_raw_total'])}
            npz = csvp.parent / f"seed{s}_{r['condition']}.npz"
            if npz.exists():
                with np.load(npz) as z:
                    u = z['physical_amplitudes'].astype(float)
                    mask = z['drop_mask'].astype(bool)
                row.update(action_desc(u))
                row['_u'], row['_mask'] = u, mask
            else:
                row['mean_absolute_stimulation'] = float(r['mean_absolute_stimulation'])
                row['mean_signed_stimulation'] = float(r.get('mean_signed_stimulation', 'nan'))
            rows.append(row)
    return rows, off


def load_baselines():
    cands = sorted((ROOT / 'baselines').glob('*/evaluation.csv'))
    if not cands:
        return {}
    res = {}
    for r in read_csv(cands[-1]):
        res.setdefault(r['condition'], {})[int(r['seed'])] = {
            'beta_pct_off': float(r['beta_percent_of_OFF']), 'beta_power': float(r['beta_power']),
            'mean_abs': float(r['mean_absolute_stimulation']), 'reward': float(r['reward_raw_total'])}
    return res


def load_ext(part):
    folder = EXT / part
    if not folder.exists():
        return []
    rows = []
    for js in sorted(folder.glob('*.json')):
        if js.name == 'config.json':
            continue
        rows.append(json.loads(js.read_text()))
    return rows


# ------------------------------------------------------------------ figures
def plt_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.edgecolor': '#999999',
        'axes.labelcolor': INK, 'xtick.color': '#555555', 'ytick.color': '#555555',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
        'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'lines.linewidth': 2,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.bbox': 'tight', 'savefig.dpi': 300})
    return plt


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'{name}.{ext}')
    import matplotlib.pyplot as plt
    plt.close(fig)
    say(f'  figure: {FIG / name}.pdf')


def seed_points(ax, x, values, color, jitter=0.06, seed=0):
    rng = np.random.default_rng(seed)
    xs = x + rng.uniform(-jitter, jitter, len(values))
    ax.scatter(xs, values, s=10, color=color, alpha=0.45, linewidths=0, zorder=2)


def mean_ci(ax, x, values, color, label=None, marker='o'):
    d = describe(values)
    ax.errorbar([x], [d['mean']], yerr=[[d['mean'] - d['t_lo']], [d['t_hi'] - d['mean']]],
                fmt=marker, color=color, ms=5, capsize=2.5, elinewidth=1.4, zorder=3, label=label,
                mec='white', mew=0.8)
    return d


# =============================================================== persistent
def persistent_section(B, offmap, rand_mean, plt):
    """Persistence-aware PPO (action repeat k=8 in training and evaluation), 65,536 env steps."""
    ep = load_ext('persistent')
    if not ep:
        return
    P = {}
    for r in ep:
        P.setdefault((r['train_seed'], r['condition']), []).append(100 * r['beta_power'] / offmap[r['sim_seed']])
    P = {k: float(np.mean(v)) for k, v in P.items()}
    U = {}
    for r in ep:
        U.setdefault(r['condition'], []).append(r['mean_absolute_stimulation'])
    write_csv(OUT / 'episodes_persistent.csv', ep)
    seeds = sorted({k[0] for k in P if (k[0], 'persistent_intact') in P})
    say(f'\n## Persistence-aware PPO (action repeat k=8, 65,536 environment steps), training seeds {seeds}')
    for c in ('persistent_intact', 'persistent_burst25', 'standard_hold8'):
        ts = [t for t in seeds if (t, c) in P]
        d = describe([P[t, c] for t in ts])
        say(f"{c:<20} {d['mean']:6.2f}% [t-CI {d['t_lo']:.2f}, {d['t_hi']:.2f}] (n={d['n']}); mean|u| {np.mean(U[c]):.2f}")
    ts = [t for t in seeds if (t, 'standard', 'intact') in B]
    say('Persistent minus standard PPO (both intact, same seeds): ' + fmt(describe([P[t, 'persistent_intact'] - B[t, 'standard', 'intact'] for t in ts])))
    say('Persistent minus standard PPO with imposed 8-step hold: ' + fmt(describe([P[t, 'persistent_intact'] - P[t, 'standard_hold8'] for t in ts if (t, 'standard_hold8') in P])))
    if not math.isnan(rand_mean):
        x = np.array([P[t, 'persistent_intact'] for t in seeds])
        say(f'Persistent PPO below Random in {(x < rand_mean).sum()}/{len(x)}; minus Random: {fmt(describe(x - rand_mean))}')
    say('Persistent PPO: LOCF 25-step bursts minus intact: ' + fmt(describe([P[t, 'persistent_burst25'] - P[t, 'persistent_intact'] for t in seeds if (t, 'persistent_burst25') in P])))
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    cats = [('Standard PPO\n(k=1)', [B[t, 'standard', 'intact'] for t in ts], COL['standard']),
            ('Standard PPO,\nheld k=8', [P[t, 'standard_hold8'] for t in ts if (t, 'standard_hold8') in P], COL['standard']),
            ('Persistence-aware\nPPO (k=8)', [P[t, 'persistent_intact'] for t in seeds], INK),
            ('Persistence-aware,\nLOCF 25-step', [P[t, 'persistent_burst25'] for t in seeds if (t, 'persistent_burst25') in P], INK)]
    for i, (lab, vals, col) in enumerate(cats):
        seed_points(ax, i, vals, col, seed=i)
        mean_ci(ax, i, vals, col)
    if not math.isnan(rand_mean):
        ax.axhline(rand_mean, color=REF, ls='--', lw=1, zorder=1)
        ax.text(3.45, rand_mean, 'Random DBS', color=REF, fontsize=7, va='bottom', ha='right')
    ax.set_xticks(range(len(cats)), [c[0] for c in cats], fontsize=6.5)
    ax.set_ylabel('Low-beta power (% of OFF)')
    save(fig, 'fig_persistent')


# =================================================================== budget
def budget_section(B, offmap, base, rand_mean, plt):
    """4x-budget control (seeds 20-24, both arms). Skipped if not run."""
    BL = ROOT / 'budget_logs'
    rows = []
    for t in TRAIN_SEEDS:
        ref = BL / f'paired_trainseed{t}.path'
        if not ref.exists():
            continue
        for r in read_csv(Path(ref.read_text().strip())):
            if r['condition'] == 'OFF':
                continue
            m, c = r['condition'].split('_', 1)
            rows.append({'train_seed': t, 'sim_seed': int(r['seed']), 'method': m, 'condition': c,
                         'beta_pct_off': float(r['beta_percent_of_OFF']),
                         'mean_absolute_stimulation': float(r['mean_absolute_stimulation']),
                         'mean_signed_stimulation': float(r['mean_signed_stimulation'])})
    if not rows:
        return
    write_csv(OUT / 'episodes_budget_main.csv', rows)
    seeds = sorted({r['train_seed'] for r in rows})
    B2 = {}
    for r in rows:
        B2.setdefault((r['train_seed'], r['method'], r['condition']), []).append(r['beta_pct_off'])
    B2 = {k: float(np.mean(v)) for k, v in B2.items()}
    say(f'\n## Budget control: 262,144 steps (4x), training seeds {seeds}, both arms')
    tab = []
    for c in CONDS:
        for m in METHODS:
            x = [B2[t, m, c] for t in seeds if (t, m, c) in B2]
            d = describe(x)
            tab.append({'condition': c, 'method': m, **d})
            say(f"{COND_NAME[c]:<15} {METHOD_NAME[m]:<18} {d['mean']:6.2f}% [t-CI {d['t_lo']:.2f}, {d['t_hi']:.2f}] (n={d['n']})")
    write_csv(OUT / 'table_budget_summary.csv', tab)
    if not math.isnan(rand_mean):
        for m in METHODS:
            x = np.array([B2[t, m, 'intact'] for t in seeds])
            say(f'{METHOD_NAME[m]} @262k intact below Random in {(x < rand_mean).sum()}/{len(x)}; minus Random: {fmt(describe(x - rand_mean))}')
    for m in METHODS:
        say(f'{METHOD_NAME[m]}: 262k minus 65k, intact (same seeds): '
            f'{fmt(describe([B2[t, m, "intact"] - B[t, m, "intact"] for t in seeds if (t, m, "intact") in B]))}')
        for c in ('burst10', 'burst25'):
            say(f'{METHOD_NAME[m]} @262k: {COND_NAME[c]} minus intact: {fmt(describe([B2[t, m, c] - B2[t, m, "intact"] for t in seeds]))}')
    for c in ('burst10', 'burst25'):
        say(f'DiD @262k {COND_NAME[c]}: ' + fmt(describe(
            [(B2[t, 'robust', c] - B2[t, 'robust', 'intact']) - (B2[t, 'standard', c] - B2[t, 'standard', 'intact'])
             for t in seeds])))
    # net (signed) drive vs beta, per agent: intact and 25-step LOCF bursts
    G = {}
    for r in rows:
        G.setdefault((r['train_seed'], r['method'], r['condition']), []).append((r['beta_pct_off'], r['mean_signed_stimulation'], r['mean_absolute_stimulation']))
    say('Per-agent net drive @262k (intact; mean signed amplitude, mean |u|, beta):')
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for m in METHODS:
        for t in seeds:
            if (t, m, 'intact') not in G or (t, m, 'burst25') not in G:
                continue
            bi, si, ui = np.mean(G[t, m, 'intact'], axis=0)
            bb, sb, ub = np.mean(G[t, m, 'burst25'], axis=0)
            say(f'  {m:<8} seed {t}: signed {si:+.2f}, |u| {ui:.2f}, beta {bi:.1f}% -> bursts {bb:.1f}%')
            ax.annotate('', xy=(abs(sb), bb), xytext=(abs(si), bi),
                        arrowprops=dict(arrowstyle='->', color=COL[m], lw=0.8, alpha=0.7))
            ax.scatter([abs(si)], [bi], s=18, color=COL[m], zorder=3, linewidths=0)
    for m in METHODS:
        ax.scatter([], [], s=18, color=COL[m], label=METHOD_NAME[m])
    if not math.isnan(rand_mean):
        ax.axhline(rand_mean, color=REF, ls='--', lw=1, zorder=1)
    ax.set_xlabel('|Mean signed amplitude| (net drive, simulator units)')
    ax.set_ylabel('Low-beta power (% of OFF)')
    ax.legend(frameon=False, loc='lower left', fontsize=6.5)
    save(fig, 'fig_budget_net_drive')
    for part, key in (('repeat', 'repeat k=25 (intact obs.)'), ('zeros', 'zero imputation, 25-step bursts')):
        ep = load_ext(f'budget/{part}')
        if not ep:
            continue
        Z = {}
        for r in ep:
            Z.setdefault((r['train_seed'], r['method']), []).append(100 * r['beta_power'] / offmap[r['sim_seed']])
        for m in METHODS:
            ts = [t for t in seeds if (t, m) in Z]
            say(f'{METHOD_NAME[m]} @262k {key}: {np.mean([np.mean(Z[t, m]) for t in ts]):.2f}%; minus intact '
                f'{fmt(describe([np.mean(Z[t, m]) - B2[t, m, "intact"] for t in ts]))}')
            if part == 'zeros':
                say(f'   zeros minus LOCF 25-step: {fmt(describe([np.mean(Z[t, m]) - B2[t, m, "burst25"] for t in ts]))}')
    # learning curve across both campaigns (sim seed 101)
    cv = [r for r in load_ext('curves') if r['train_seed'] in seeds] + load_ext('budget/curves')
    if cv:
        pts = {}
        for r in cv:
            if r['sim_seed'] != 101:
                continue
            pts.setdefault((r['method'], r['param'], r['family']), {})[r['train_seed']] = 100 * r['beta_power'] / offmap[101]
        dev = [abs(pts[m, 65536, 'budget_curve'][t] - pts[m, 65536, 'curve'][t])
               for m in METHODS if (m, 65536, 'budget_curve') in pts and (m, 65536, 'curve') in pts
               for t in pts[m, 65536, 'budget_curve'] if t in pts[m, 65536, 'curve']]
        if dev:
            say(f'Reproducibility check: 65,536-step checkpoint of the long run vs the original 65,536-step agent, '
                f'max |difference| {max(dev):.3g} pp (n={len(dev)})')
        rr = base['Random'][101]['beta_pct_off'] if 'Random' in base else float('nan')
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for m in METHODS:
            steps = sorted({k[1] for k in pts if k[0] == m})
            mu, lo, hi = [], [], []
            for st in steps:
                v = pts.get((m, st, 'budget_curve')) or pts.get((m, st, 'curve'))
                d = describe(list(v.values()))
                mu.append(d['mean']); lo.append(d['t_lo']); hi.append(d['t_hi'])
            ax.plot(steps, mu, color=COL[m], marker='o', ms=3, label=METHOD_NAME[m])
            ax.fill_between(steps, lo, hi, color=COL[m], alpha=0.15, linewidth=0)
            say(f'{METHOD_NAME[m]} curve (sim seed 101): ' + ', '.join(f'{st // 1024}k {v:.1f}%' for st, v in zip(steps, mu)))
        if not math.isnan(rr):
            ax.axhline(rr, color=REF, ls='--', lw=1)
            ax.text(262144, rr, 'Random DBS', color=REF, fontsize=7, va='bottom', ha='right')
        ax.axvline(65536, color=REF, lw=0.8, ls=':')
        ax.set_xlabel('Training environment steps')
        ax.set_ylabel('Low-beta power (% of OFF)')
        ax.legend(frameon=False, loc='lower left')
        save(fig, 'fig_budget_learning_curves')


# ===================================================================== main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt = plt_setup()
    rows, off = load_main()
    base = load_baselines()
    if not rows:
        raise SystemExit('No main evaluation found (evaluation_logs/paired_trainseed*.path).')
    seeds = sorted({r['train_seed'] for r in rows})
    sims = sorted({r['sim_seed'] for r in rows})
    say('# Paper numbers (auto-generated by analyze_all.py)')
    say('Error bars and CIs: 95% t-interval over training seeds (bootstrap percentile CI given for comparison).\n')
    say(f'Training seeds analysed: {seeds} (n={len(seeds)} per method); simulation seeds: {sims}')

    # OFF consistency (deterministic simulator => identical OFF power across evaluation runs)
    for s, v in off.items():
        spread = (max(v) - min(v)) / np.mean(v) * 100
        say(f'OFF beta, sim seed {s}: {np.mean(v):.6g} over {len(v)} runs (max relative spread {spread:.2e}%)')

    write_csv(OUT / 'episodes_main.csv', [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows])

    # ---- per training-seed aggregates
    def agg(rowset, key):
        out = {}
        for r in rowset:
            out.setdefault((r['train_seed'], r['method'], r['condition']), []).append(r[key])
        return {k: float(np.mean(v)) for k, v in out.items()}
    B = agg(rows, 'beta_pct_off')
    U = agg(rows, 'mean_absolute_stimulation')
    AC = agg(rows, 'action_lag1_autocorr') if 'action_lag1_autocorr' in rows[0] else {}
    per_seed = []
    for t in seeds:
        for m in METHODS:
            for c in CONDS:
                if (t, m, c) in B:
                    per_seed.append({'train_seed': t, 'method': m, 'condition': c, 'beta_pct_off': B[t, m, c],
                                     'mean_abs_u': U[t, m, c], 'lag1_autocorr_u': AC.get((t, m, c), float('nan'))})
    write_csv(OUT / 'per_training_seed.csv', per_seed)

    # ---- baselines
    say('\n## Reference controllers (sim seeds averaged)')
    for name in ('Random', 'HF-DBS'):
        if name in base:
            v = [base[name][s]['beta_pct_off'] for s in sims if s in base[name]]
            u = [base[name][s]['mean_abs'] for s in sims if s in base[name]]
            say(f'{name}: beta {np.mean(v):.2f}% of OFF (range {min(v):.2f}-{max(v):.2f}); mean|u| {np.mean(u):.2f}')
    rand_mean = np.mean([base['Random'][s]['beta_pct_off'] for s in sims]) if 'Random' in base else float('nan')

    # ---- main summary table
    say('\n## Main result: beta (% of OFF), mean over training seeds [95% t-CI]')
    summary = []
    for c in CONDS:
        for m in METHODS:
            x = [B[t, m, c] for t in seeds if (t, m, c) in B]
            u = [U[t, m, c] for t in seeds if (t, m, c) in U]
            d = describe(x)
            du = describe(u)
            summary.append({'condition': c, 'method': m, **{f'beta_{k}': v for k, v in d.items()},
                            **{f'absu_{k}': v for k, v in du.items()}})
            say(f"{COND_NAME[c]:<15} {METHOD_NAME[m]:<18} {d['mean']:6.2f}% [t-CI {d['t_lo']:.2f}, {d['t_hi']:.2f}]"
                f"  SD {d['sd']:.2f} | mean|u| {du['mean']:.2f} [{du['t_lo']:.2f}, {du['t_hi']:.2f}]")
    write_csv(OUT / 'table_main_summary.csv', summary)
    if not math.isnan(rand_mean):
        for m in METHODS:
            x = np.array([B[t, m, 'intact'] for t in seeds])
            say(f'{METHOD_NAME[m]} intact below Random ({rand_mean:.2f}%) in {(x < rand_mean).sum()}/{len(x)} training seeds; '
                f'difference to Random: {fmt(describe(x - rand_mean))}')

    # ---- contrasts
    say('\n## Contrasts (paired within training seed; negative = lower beta)')
    contrasts = []

    def contrast(name, vals):
        d = describe(vals)
        contrasts.append({'contrast': name, **d})
        say(f'{name:<58} {fmt(d)}')
    for m in METHODS:
        for c in ('burst10', 'burst25'):
            contrast(f'{METHOD_NAME[m]}: {COND_NAME[c]} minus intact',
                     [B[t, m, c] - B[t, m, 'intact'] for t in seeds])
    for c in CONDS:
        contrast(f'Dropout-aware minus standard, {COND_NAME[c]}',
                 [B[t, 'robust', c] - B[t, 'standard', c] for t in seeds])
    say('Primary hypothesis (difference-in-differences; NEGATIVE would favour dropout-aware training):')
    for c in ('burst10', 'burst25'):
        contrast(f'DiD {COND_NAME[c]}',
                 [(B[t, 'robust', c] - B[t, 'robust', 'intact']) - (B[t, 'standard', c] - B[t, 'standard', 'intact'])
                  for t in seeds])
    for m in METHODS:
        for c in ('burst10', 'burst25'):
            d = describe([U[t, m, c] - U[t, m, 'intact'] for t in seeds])
            contrasts.append({'contrast': f'{METHOD_NAME[m]}: mean|u| change {COND_NAME[c]} - intact', **d})
            say(f"{METHOD_NAME[m] + ': mean|u| change ' + COND_NAME[c] + ' - intact':<58} {fmt(d, unit=' units')}")
    write_csv(OUT / 'table_contrasts.csv', contrasts)

    # ---- verification: LOCF + deterministic policy => action held through each burst
    say('\n## Verification: is the stimulation amplitude constant during every LOCF burst?')
    held, total = 0, 0
    for r in rows:
        if r['condition'] == 'intact' or '_u' not in r:
            continue
        u, mask = r['_u'], r['_mask']
        x = np.r_[0, mask.astype(int), 0]
        starts, ends = np.where(np.diff(x) == 1)[0], np.where(np.diff(x) == -1)[0]
        for a, b in zip(starts, ends):
            if a == 0:
                continue
            total += 1
            held += bool(np.allclose(u[a:b], u[a - 1], atol=1e-6))
    if total:
        say(f'{held}/{total} bursts ({100 * held / total:.1f}%) had a stimulation amplitude identical to the '
            f'last pre-burst decision for the whole burst.')
    else:
        say('(no raw .npz found next to the evaluation CSVs: verification skipped)')

    # ---- correlations
    from scipy import stats
    say('\n## Association of beta with stimulation descriptors (episode level, all PPO episodes)')
    for key in ('mean_absolute_stimulation', 'action_lag1_autocorr', 'mean_signed_stimulation'):
        if key in rows[0]:
            x = np.array([r[key] for r in rows], float)
            y = np.array([r['beta_pct_off'] for r in rows], float)
            ok = ~np.isnan(x)
            rho, p = stats.spearmanr(x[ok], y[ok])
            say(f'Spearman rho(beta, {key}) = {rho:+.2f} (p={p:.1g}, n={ok.sum()} episodes; episodes are not independent)')

    # ======================================================== FIGURE: main
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for i, c in enumerate(CONDS):
        for j, m in enumerate(METHODS):
            x0 = i + (j - 0.5) * 0.28
            vals = [B[t, m, c] for t in seeds]
            seed_points(ax, x0, vals, COL[m], seed=i * 10 + j)
            mean_ci(ax, x0, vals, COL[m], label=METHOD_NAME[m] if i == 0 else None)
    if not math.isnan(rand_mean):
        ax.axhline(rand_mean, color=REF, ls='--', lw=1, zorder=1)
        ax.text(2.45, rand_mean, 'Random DBS', color=REF, fontsize=7, va='bottom', ha='right')
    ax.set_xticks(range(3), [COND_NAME[c] for c in CONDS])
    ax.set_ylabel('Low-beta power (% of OFF)')
    ax.legend(loc='lower left', frameon=False)
    save(fig, 'fig_main_beta')

    # ===================================================== FIGURE: contrasts
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    labels = []
    items = [('robust', 'intact', 'Δ dropout-aware\n− standard, intact'),
             ('did', 'burst10', 'DiD\n10-step'), ('did', 'burst25', 'DiD\n25-step')]
    for i, (kind, c, lab) in enumerate(items):
        if kind == 'robust':
            vals = [B[t, 'robust', c] - B[t, 'standard', c] for t in seeds]
        else:
            vals = [(B[t, 'robust', c] - B[t, 'robust', 'intact']) - (B[t, 'standard', c] - B[t, 'standard', 'intact'])
                    for t in seeds]
        seed_points(ax, i, vals, INK, seed=i)
        mean_ci(ax, i, vals, INK)
        labels.append(lab)
    ax.axhline(0, color=REF, lw=1, ls='--', zorder=1)
    ax.set_xticks(range(len(items)), labels)
    ax.set_ylabel('Difference (percentage points)')
    save(fig, 'fig_contrasts')

    # ============================================ FIGURE: beta vs persistence
    if 'action_lag1_autocorr' in rows[0]:
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        mk = {'intact': 'o', 'burst10': '^', 'burst25': 's'}
        for m in METHODS:
            for c in CONDS:
                rr = [r for r in rows if r['method'] == m and r['condition'] == c]
                ax.scatter([r['action_lag1_autocorr'] for r in rr], [r['beta_pct_off'] for r in rr],
                           s=12, marker=mk[c], color=COL[m], alpha=0.6, linewidths=0,
                           label=f'{METHOD_NAME[m].split()[0]}, {COND_NAME[c].lower()}')
        if not math.isnan(rand_mean):
            ax.axhline(rand_mean, color=REF, ls='--', lw=1)
        ax.set_xlabel('Lag-1 autocorrelation of stimulation amplitude')
        ax.set_ylabel('Low-beta power (% of OFF)')
        ax.legend(frameon=False, fontsize=6, ncol=2, loc='lower left')
        save(fig, 'fig_beta_vs_persistence')

    # =========================================================== controls
    ctrl = load_ext('controls')
    offmap = {s: np.mean(v) for s, v in off.items()}
    if ctrl:
        say('\n## Mechanism control A: held random stimulation (no learning), sim seeds averaged')
        rows_c = []
        for r in ctrl:
            s = r['sim_seed']
            r['beta_pct_off'] = 100 * r['beta_power'] / offmap[s] if s in offmap else float('nan')
            rows_c.append(r)
        write_csv(OUT / 'episodes_controls.csv', rows_c)
        hk = sorted({r['param'] for r in rows_c if r['family'] == 'held_random'})
        for k in hk:
            v = [r['beta_pct_off'] for r in rows_c if r['family'] == 'held_random' and r['param'] == k]
            u = [r['mean_absolute_stimulation'] for r in rows_c if r['family'] == 'held_random' and r['param'] == k]
            say(f'held random k={k:<3} beta {np.mean(v):6.2f}% (range {min(v):.2f}-{max(v):.2f}, n={len(v)} sim seeds); mean|u| {np.mean(u):.2f}')
        if 'Random' in base:
            k1 = {r['sim_seed']: r['beta_power'] for r in rows_c if r['family'] == 'held_random' and r['param'] == 1}
            dev = [abs(k1[s] - base['Random'][s]['beta_power']) / base['Random'][s]['beta_power'] for s in k1 if s in base['Random']]
            if dev:
                say(f'Determinism check: held random k=1 vs original Random reference, max relative difference {max(dev):.2e}')
        say('Constant amplitude sweep (normalised a; physical = 5a):')
        ca = sorted({r['param'] for r in rows_c if r['family'] == 'constant'})
        for a in ca:
            v = [r['beta_pct_off'] for r in rows_c if r['family'] == 'constant' and r['param'] == a]
            say(f'  a={a:+.2f}: beta {np.mean(v):7.2f}% of OFF')

        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={'width_ratios': [1.1, 1]})
        ax = axs[0]
        for s in sorted({r['sim_seed'] for r in rows_c}):
            pts = sorted((r['param'], r['beta_pct_off']) for r in rows_c if r['family'] == 'held_random' and r['sim_seed'] == s)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=REF, lw=0.8, alpha=0.5, marker='o', ms=2.5)
        mpts = [(k, np.mean([r['beta_pct_off'] for r in rows_c if r['family'] == 'held_random' and r['param'] == k])) for k in hk]
        ax.plot([p[0] for p in mpts], [p[1] for p in mpts], color=INK, marker='o', ms=4, label='Mean of 3 sim seeds')
        ax.set_xscale('log')
        ax.set_xticks(hk, [str(k) for k in hk])
        ax.set_xlabel('Random amplitude held for k decisions')
        ax.set_ylabel('Low-beta power (% of OFF)')
        ax.set_title('(a) Held random stimulation', loc='left')
        ax = axs[1]
        mpts = [(a, np.mean([r['beta_pct_off'] for r in rows_c if r['family'] == 'constant' and r['param'] == a])) for a in ca]
        ax.plot([5 * p[0] for p in mpts], [p[1] for p in mpts], color=INK, marker='o', ms=4)
        ax.set_xlabel('Constant amplitude (simulator units)')
        ax.set_title('(b) Constant stimulation', loc='left')
        ax.set_ylabel('Low-beta power (% of OFF)')
        save(fig, 'fig_mechanism_controls')

    # ============================================================= repeat
    rep = load_ext('repeat')
    if rep:
        say('\n## Mechanism control B: PPO with INTACT observations, action held for k decisions')
        R = {}
        for r in rep:
            s = r['sim_seed']
            r['beta_pct_off'] = 100 * r['beta_power'] / offmap[s]
            R.setdefault((r['train_seed'], r['method'], r['param']), []).append(r['beta_pct_off'])
        R = {k: float(np.mean(v)) for k, v in R.items()}
        write_csv(OUT / 'episodes_repeat.csv', rep)
        ks = sorted({k[2] for k in R})
        for m in METHODS:
            for k in ks:
                ts = [t for t in seeds if (t, m, k) in R]
                say(f'{METHOD_NAME[m]} repeat k={k}: beta {np.mean([R[t, m, k] for t in ts]):.2f}%; '
                    f'minus intact: {fmt(describe([R[t, m, k] - B[t, m, "intact"] for t in ts]))}')
                L = f'burst{k}' if f'burst{k}' in CONDS else None
                if L:
                    say(f'   repeat k={k} minus LOCF {COND_NAME[L]}: {fmt(describe([R[t, m, k] - B[t, m, L] for t in ts]))}')
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        cats = [('intact', 'Intact\n(k=1)')] + [(f'rep{k}', f'Action held\nk={k}') for k in ks] + \
               [(c, f'LOCF\n{c[5:]}-step') for c in ('burst10', 'burst25')]
        for i, (cat, _) in enumerate(cats):
            for j, m in enumerate(METHODS):
                x0 = i + (j - 0.5) * 0.28
                if cat.startswith('rep'):
                    k = int(cat[3:])
                    vals = [R[t, m, k] for t in seeds if (t, m, k) in R]
                else:
                    vals = [B[t, m, cat] for t in seeds]
                seed_points(ax, x0, vals, COL[m], seed=i * 7 + j)
                mean_ci(ax, x0, vals, COL[m], label=METHOD_NAME[m] if i == 0 else None)
        if not math.isnan(rand_mean):
            ax.axhline(rand_mean, color=REF, ls='--', lw=1, zorder=1)
        ax.set_xticks(range(len(cats)), [c[1] for c in cats], fontsize=6.5)
        ax.set_ylabel('Low-beta power (% of OFF)')
        ax.legend(frameon=False, loc='lower left')
        save(fig, 'fig_action_hold_vs_locf')

    # ============================================================== zeros
    zr = load_ext('zeros')
    if zr:
        say('\n## Imputation: zeros vs LOCF (same masks, same agents)')
        Z = {}
        for r in zr:
            r['beta_pct_off'] = 100 * r['beta_power'] / offmap[r['sim_seed']]
            Z.setdefault((r['train_seed'], r['method'], f"burst{r['burst']}"), []).append(r['beta_pct_off'])
        Z = {k: float(np.mean(v)) for k, v in Z.items()}
        write_csv(OUT / 'episodes_zeros.csv', zr)
        for m in METHODS:
            for c in ('burst10', 'burst25'):
                ts = [t for t in seeds if (t, m, c) in Z]
                say(f'{METHOD_NAME[m]} {COND_NAME[c]}: zeros {np.mean([Z[t, m, c] for t in ts]):.2f}% vs LOCF '
                    f'{np.mean([B[t, m, c] for t in ts]):.2f}%; zeros minus LOCF {fmt(describe([Z[t, m, c] - B[t, m, c] for t in ts]))}')
                say(f'   zeros minus intact: {fmt(describe([Z[t, m, c] - B[t, m, "intact"] for t in ts]))}')
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        cats = [('intact', None, 'Intact'), ('burst10', 'locf', 'LOCF\n10'), ('burst10', 'zeros', 'Zeros\n10'),
                ('burst25', 'locf', 'LOCF\n25'), ('burst25', 'zeros', 'Zeros\n25')]
        for i, (c, rule, _) in enumerate(cats):
            for j, m in enumerate(METHODS):
                x0 = i + (j - 0.5) * 0.28
                src = Z if rule == 'zeros' else B
                vals = [src[t, m, c] for t in seeds if (t, m, c) in src]
                seed_points(ax, x0, vals, COL[m], seed=i * 5 + j)
                mean_ci(ax, x0, vals, COL[m], label=METHOD_NAME[m] if i == 0 else None)
        ax.set_xticks(range(len(cats)), [c[2] for c in cats])
        ax.set_ylabel('Low-beta power (% of OFF)')
        if not math.isnan(rand_mean):
            ax.axhline(rand_mean, color=REF, ls='--', lw=1, zorder=1)
        ax.legend(frameon=False, loc='lower left')
        save(fig, 'fig_imputation')

    # ============================================================= curves
    cv = load_ext('curves')
    if cv:
        say('\n## Learning curves (intact observations, sim seed(s) %s)' % sorted({r['sim_seed'] for r in cv}))
        for r in cv:
            r['beta_pct_off'] = 100 * r['beta_power'] / offmap[r['sim_seed']]
        write_csv(OUT / 'episodes_curves.csv', cv)
        steps = sorted({r['param'] for r in cv})
        cs = sorted({r['sim_seed'] for r in cv})
        rr = np.mean([base['Random'][s]['beta_pct_off'] for s in cs]) if 'Random' in base else float('nan')
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for m in METHODS:
            mu, lo, hi = [], [], []
            for st in steps:
                per_t = {}
                for r in cv:
                    if r['method'] == m and r['param'] == st:
                        per_t.setdefault(r['train_seed'], []).append(r['beta_pct_off'])
                vals = [np.mean(v) for v in per_t.values()]
                d = describe(vals)
                mu.append(d['mean']); lo.append(d['t_lo']); hi.append(d['t_hi'])
                say(f'{METHOD_NAME[m]} @ {st:>6} steps: {d["mean"]:.2f}% [t-CI {d["t_lo"]:.2f}, {d["t_hi"]:.2f}] (n={d["n"]}); '
                    f'below Random in {sum(v < rr for v in vals)}/{len(vals)}')
            ax.plot(steps, mu, color=COL[m], marker='o', ms=3.5, label=METHOD_NAME[m])
            ax.fill_between(steps, lo, hi, color=COL[m], alpha=0.15, linewidth=0)
        if not math.isnan(rr):
            ax.axhline(rr, color=REF, ls='--', lw=1)
            ax.text(steps[-1], rr, 'Random DBS', color=REF, fontsize=7, va='bottom', ha='right')
        ax.set_xlabel('Training environment steps')
        ax.set_ylabel('Low-beta power (% of OFF)')
        ax.legend(frameon=False, loc='lower left')
        save(fig, 'fig_learning_curves')
        # determinism: final checkpoint vs main evaluation
        devs = []
        for r in cv:
            if r['param'] == 65536:
                mm = [x for x in rows if x['train_seed'] == r['train_seed'] and x['method'] == r['method']
                      and x['condition'] == 'intact' and x['sim_seed'] == r['sim_seed']]
                if mm:
                    devs.append(abs(r['beta_power'] - mm[0]['beta_power']) / mm[0]['beta_power'])
        if devs:
            say(f'Determinism check: final model re-evaluated vs main evaluation, max relative difference {max(devs):.2e} (n={len(devs)})')

    # ===================================================== training diagnostics
    import re
    diag = []
    for logdir, budget, pat in ((ROOT / 'train_logs', 65536, '*_steps65536.log'), (ROOT / 'budget_logs', 262144, '*_steps262144.log'), (ROOT / 'persistent_logs', 'persistent', 'repeat8_seed*.log')):
        for f in sorted(logdir.glob(pat)):
            t = f.read_text(errors='ignore')
            def vals(k):
                return [float(x) for x in re.findall(r'\|\s+' + k + r'\s+\|\s+([-\d.e+]+)', t)]
            kl, cf, sd, ev = vals('approx_kl'), vals('clip_fraction'), vals('std'), vals('explained_variance')
            if not kl:
                continue
            diag.append({'run': f.stem, 'budget': budget, 'approx_kl_mean_last10': float(np.mean(kl[-10:])),
                         'clip_fraction_last': cf[-1], 'policy_std_first': sd[0], 'policy_std_last': sd[-1],
                         'explained_variance_median_last10': float(np.median(ev[-10:]))})
    if diag:
        write_csv(OUT / 'training_diagnostics.csv', diag)
        say('\n## PPO training diagnostics (from SB3 logs)')
        for b in sorted({d['budget'] for d in diag}, key=str):
            dd = [d for d in diag if d['budget'] == b]
            say(f"budget {b}: n={len(dd)} runs; approx KL (mean of last 10 updates) median "
                f"{np.median([d['approx_kl_mean_last10'] for d in dd]):.4f}; final clip fraction max "
                f"{max(d['clip_fraction_last'] for d in dd):.3f}; policy std {min(d['policy_std_last'] for d in dd):.2f}-"
                f"{max(d['policy_std_last'] for d in dd):.2f} (initial {np.median([d['policy_std_first'] for d in dd]):.2f}); "
                f"explained variance median {np.median([d['explained_variance_median_last10'] for d in dd]):+.2f}")

    # ============================================================= budget
    budget_section(B, offmap, base, rand_mean, plt)
    persistent_section(B, offmap, rand_mean, plt)

    # ============================================================ compute
    comp = []
    for p in sorted((ROOT / 'train_logs').glob('*_steps65536.path')):
        mp = Path(p.read_text().strip())
        cfgp = mp.parent / 'config.json'
        if cfgp.exists():
            c = json.loads(cfgp.read_text())
            comp.append({'run': p.stem, 'variant': c.get('variant'), 'seed': c.get('seed'),
                         'finished_steps': c.get('finished_steps'), 'elapsed_seconds': c.get('elapsed_seconds')})
    if comp:
        write_csv(OUT / 'compute_training.csv', comp)
        el = [c['elapsed_seconds'] for c in comp if c['elapsed_seconds']]
        say(f'\n## Compute\nTraining: {len(el)} runs, median {np.median(el) / 60:.1f} min, '
            f'range {min(el) / 60:.1f}-{max(el) / 60:.1f} min, total {sum(el) / 3600:.1f} h (CPU)')
    ep = [r for part in ('controls', 'zeros', 'repeat', 'curves') for r in load_ext(part)]
    if ep:
        say(f'Extended evaluation episodes: {len(ep)}, median {np.median([r["seconds_elapsed"] for r in ep]):.0f} s each, '
            f'total {sum(r["seconds_elapsed"] for r in ep) / 3600:.1f} h')

    (OUT / 'paper_numbers.md').write_text('\n'.join(LINES) + '\n')
    print(f'\nANALYSIS_SAVED={OUT}')


if __name__ == '__main__':
    main()

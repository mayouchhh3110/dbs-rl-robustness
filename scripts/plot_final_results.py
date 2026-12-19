"""Rebuild the BIOE70077 final plots and result tables from logged raw CSVs.

Run from DBS-Gym root AFTER all training and evaluation batches:
    python plot_final_results.py
Never substitutes pilot or synthetic results for empirical data.
"""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path('data/FINAL_BIOE70077')
TRAIN_SEEDS=[20,21,22]
SIM_SEEDS=[101,102,103]
COND=['intact','burst10','burst25']
METHOD=['standard','robust']

def load_csv(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def mean_sd(data):
    a=np.array(list(data),dtype=float)
    return float(a.mean()),float(a.std(ddof=1)) if len(a)>1 else 0.0

def main():
    output=ROOT/'figures'
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for t in TRAIN_SEEDS:
        ref=ROOT/'evaluation_logs'/f'paired_trainseed{t}.path'
        if not ref.exists(): raise SystemExit(f'Missing complete run path: {ref}')
        datafile=Path(ref.read_text().strip())
        if not datafile.exists(): raise SystemExit(f'Missing recorded CSV: {datafile}')
        for r in load_csv(datafile):
            condition=r['condition']
            if condition=='OFF':continue
            if condition not in [f'{m}_{c}' for m in METHOD for c in COND]:continue
            row={
                'train_seed':t,'sim_seed':int(r['seed']),
                'method':condition.split('_',1)[0],
                'test_condition':condition.split('_',1)[1],
                'beta_pct_off':float(r['beta_percent_of_OFF']),
                'mean_abs_action':float(r['mean_absolute_stimulation']),
                'beta_power':float(r['beta_power']),
                'loss_fraction':float(r['actual_loss_fraction']),
            }
            # Compute a physically interpretable but explicitly uncalibrated voltage^2 proxy.
            npz=datafile.parent/f"seed{row['sim_seed']}_{condition}.npz"
            if npz.exists():
                with np.load(npz) as z:
                    u=z['physical_amplitudes'].astype(float)
                    row['mean_squared_action']=float(np.mean(u*u))
            else:
                row['mean_squared_action']=float('nan')
            rows.append(row)
    expected={(t,s,m,c) for t in TRAIN_SEEDS for s in SIM_SEEDS for m in METHOD for c in COND}
    observed={(r['train_seed'],r['sim_seed'],r['method'],r['test_condition']) for r in rows}
    if expected != observed:
        raise SystemExit(f'Unexpected/missing records. Missing={sorted(expected-observed)[:20]}, excess={sorted(observed-expected)[:20]}')

    with (output/'paired_results_raw.csv').open('w',newline='',encoding='utf-8') as f:
        fields=list(rows[0].keys())
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

    seed_means={}
    for t in TRAIN_SEEDS:
        for m in METHOD:
            for c in COND:
                subset=[r for r in rows if r['train_seed']==t and r['method']==m and r['test_condition']==c]
                seed_means[t,m,c]={
                    'beta':np.mean([r['beta_pct_off'] for r in subset]),
                    'abs_u':np.mean([r['mean_abs_action'] for r in subset]),
                    'u2':np.mean([r['mean_squared_action'] for r in subset]),
                }
    table=[]
    for c in COND:
        for m in METHOD:
            betas=[seed_means[t,m,c]['beta'] for t in TRAIN_SEEDS]
            us=[seed_means[t,m,c]['abs_u'] for t in TRAIN_SEEDS]
            sq=[seed_means[t,m,c]['u2'] for t in TRAIN_SEEDS]
            b,bsd=mean_sd(betas)
            u,usd=mean_sd(us)
            q,qsd=mean_sd(sq)
            table.append({'condition':c,'method':m,'n_independent_train_seeds':3,
                          'n_test_seeds_per_train':3,'mean_beta_pct_OFF':b,'sd_over_train_seeds':bsd,
                          'mean_abs_action':u,'sd_abs_action':usd,
                          'mean_squared_action_proxy':q,'sd_squared_action_proxy':qsd})
    with (output/'table_final_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0].keys()));w.writeheader();w.writerows(table)

    # Figure 1: beta across clean vs bursts, uncertainty over independent TRAINING seeds.
    fig,ax=plt.subplots(figsize=(6.5,4))
    labels=['Intact','10-step bursts','25-step bursts']
    for m in METHOD:
        mu=[]; sd=[]
        for c in COND:
            x=[seed_means[t,m,c]['beta'] for t in TRAIN_SEEDS]
            a,b=mean_sd(x);mu.append(a);sd.append(b)
        ax.errorbar(labels,mu,yerr=sd,marker='o',capsize=3,label=m.capitalize())
    ax.set_ylabel('Low-beta power (% of same-seed DBS OFF)')
    ax.set_xlabel('Evaluation observation availability (20% lost in burst tests)')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(output/f'fig1_beta_robustness.{ext}',dpi=180)
    plt.close(fig)

    # Figure 2: robust-standard paired difference; negative favors robust.
    fig,ax=plt.subplots(figsize=(6.5,4))
    mu=[];sd=[]
    for c in COND:
        diffs=[seed_means[t,'robust',c]['beta']-seed_means[t,'standard',c]['beta'] for t in TRAIN_SEEDS]
        a,b=mean_sd(diffs);mu.append(a);sd.append(b)
    ax.errorbar(labels,mu,yerr=sd,marker='o',capsize=3)
    ax.axhline(0,linewidth=1,linestyle='--')
    ax.set_ylabel('Robust minus standard (percentage points of OFF)')
    ax.set_xlabel('Evaluation condition')
    ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(output/f'fig2_paired_difference.{ext}',dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(6.5,4))
    for m in METHOD:
        mu=[];sd=[]
        for c in COND:
            a,b=mean_sd([seed_means[t,m,c]['abs_u'] for t in TRAIN_SEEDS]);mu.append(a);sd.append(b)
        ax.errorbar(labels,mu,yerr=sd,marker='o',capsize=3,label=m.capitalize())
    ax.set_ylabel('Mean absolute stimulation amplitude (physical units)')
    ax.set_xlabel('Evaluation condition')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(output/f'fig3_stimulation.{ext}',dpi=180)
    plt.close(fig)

    print('FINAL RESULTS: mean +/- SD over 3 independent training seeds (3 eval seeds averaged within each)')
    for x in table:
        print(f"{x['condition']:<8} {x['method']:<8} beta {x['mean_beta_pct_OFF']:6.2f} +/- {x['sd_over_train_seeds']:.2f}"
              f" ; |u| {x['mean_abs_action']:.3f}")
    print(f'FIGURES_AND_TABLES_SAVED={output}')
    print('Small n=3 training seeds: SD is descriptive; do not interpret as a confidence guarantee.')

if __name__=='__main__':
    main()

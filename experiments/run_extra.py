"""Follow-up analyses: (A) error by usage condition, (B) conformal calibration, (C) extrapolation baseline."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (EOL_AH, RUL_FLOOR, STAGES, S, cell_of_step, deep_runs, fold_of_step, forest_predictions,
                    group_of_step, q_high, q_low, q_mid, steps, true_rul, which)

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
rf_cond, rf_fade = forest_predictions()
lstm_runs = deep_runs['LSTM + attention + Swish']
lstm_err = np.abs(lstm_runs - true_rul).mean(axis=0)          # per-step error averaged over the five runs
models = {'RF, conditions only': np.abs(rf_cond - true_rul), 'RF, fade features': np.abs(rf_fade - true_rul),
          'LSTM + att + Swish': lstm_err}

print('== sanity: overall MAE (should be 203.0 / 137.7 / 147.4)')
for k, e in models.items():
    print(f'  {k:22s} {e.mean():6.1f}')

# ------------------------------------------------------------------ (A) error by usage condition
print('\n== (A) error by usage condition')
cond = steps[steps['step'] == 0].groupby('group')[['c_chg', 'c_dis', 'dod']].mean()
life = steps.drop_duplicates('cell').groupby('group')['efc_total'].mean()
z = (cond - cond.mean()) / cond.std()                          # standardized condition space
rows = []
for g in cond.index:
    f = fold_of_step[group_of_step == g][0]
    train_groups = np.unique(group_of_step[fold_of_step != f])
    tr = cond.loc[train_groups]
    outside = [(cond.loc[g, c] < tr[c].min() - 1e-9) or (cond.loc[g, c] > tr[c].max() + 1e-9) for c in cond.columns]
    nn_dist = np.sqrt(((z.loc[train_groups] - z.loc[g]) ** 2).sum(axis=1)).min()
    sel = group_of_step == g
    row = dict(group=g, fold=f, c_chg=cond.loc[g, 'c_chg'], c_dis=cond.loc[g, 'c_dis'], dod=cond.loc[g, 'dod'],
               life=life.loc[g], outside_range=any(outside), outside_dims=sum(outside), nn_dist=nn_dist, n_steps=sel.sum())
    for k, e in models.items():
        row[k] = e[sel].mean()
        row[k + ' rel'] = np.median(e[sel] / S['efc_total'].values[sel]) * 100
    rows.append(row)
G = pd.DataFrame(rows)
G.round(3).to_csv(f'{OUT}/error_by_group.csv', index=False)
print('groups outside the training range in >=1 condition:', G['outside_range'].sum(), 'of', len(G))
for flag, sub in G.groupby('outside_range'):
    print(f'  outside={flag!s:5s} n={len(sub):2d} ' + '  '.join(
        f"{k}: MAE {sub[k].mean():6.1f} / rel {sub[k + ' rel'].mean():5.1f}%" for k in models))
for k in models:
    rho, p = spearmanr(G['nn_dist'], G[k + ' rel'])
    print(f'  Spearman(nn distance, rel. error) {k:22s} rho={rho:+.2f} p={p:.3f}')
# step-weighted MAE by DoD and by charge rate
S2 = S.assign(**{k: e for k, e in models.items()})
S2['dod_bin'] = pd.cut(S2['dod'], [0, 0.4, 0.8, 1.01], labels=['<=40%', '40-80%', '>80%'])
S2['chg_bin'] = pd.cut(S2['c_chg'], [0, 1.0, 2.0, 5], labels=['<=1C', '1-2C', '>2C'])
for col in ['dod_bin', 'chg_bin']:
    t = S2.groupby(col, observed=True)[list(models)].mean().round(1)
    t['tests'] = S2.groupby(col, observed=True).size()
    t['groups'] = S2.groupby(col, observed=True)['group'].nunique()
    print(t.to_string())

# ------------------------------------------------------------------ (B) conformal calibration (CQR in log space)
print('\n== (B) conformalized quantile regression, 80% target, cross-fitted by fold')
ALPHA = 0.2
y = np.log(np.maximum(true_rul, RUL_FLOOR))
lo, hi = np.log(q_low), np.log(q_high)
score = np.maximum(lo - y, y - hi)                              # >0 = outside the raw interval
pred_used = S['efc_so_far'].values / (S['efc_so_far'].values + q_mid)    # observable: predicted share of life used
pbin = np.clip((pred_used * 5).astype(int), 0, 4)


def conformal_q(s):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method='higher')


adj = {'Raw quantile LSTM': (q_low, q_high)}
lo_g, hi_g, lo_m, hi_m = (np.zeros_like(lo) for _ in range(4))
for f in range(5):
    te, cal = fold_of_step == f, fold_of_step != f
    qg = conformal_q(score[cal])
    lo_g[te], hi_g[te] = lo[te] - qg, hi[te] + qg
    for b in range(5):                                          # Mondrian: one offset per predicted stage
        tb, cb = te & (pbin == b), cal & (pbin == b)
        qb = conformal_q(score[cb]) if cb.sum() >= 30 else qg
        lo_m[tb], hi_m[tb] = lo[tb] - qb, hi[tb] + qb
adj['Conformal, one offset'] = (np.exp(lo_g), np.exp(hi_g))
adj['Conformal, per predicted stage'] = (np.exp(lo_m), np.exp(hi_m))
rows = []
for name, (a, b) in adj.items():
    inside = (true_rul >= a) & (true_rul <= b)
    width = b - a
    r = {'Interval': name, 'Coverage all': 100 * inside.mean(), 'Width all': np.median(width)}
    for s, label in enumerate(STAGES):
        r['Cov ' + label] = 100 * inside[which == s].mean()
        r['W ' + label] = np.median(width[which == s])
    rows.append(r)
C = pd.DataFrame(rows).round(1)
C.to_csv(f'{OUT}/conformal_coverage.csv', index=False)
print(C.set_index('Interval').T.to_string())
group_cov = pd.DataFrame({'g': group_of_step, 'in': (true_rul >= adj['Conformal, per predicted stage'][0]) &
                          (true_rul <= adj['Conformal, per predicted stage'][1])}).groupby('g')['in'].mean()
print('per-group coverage (Mondrian): median %.0f%%, groups below 50%%: %d of %d' %
      (100 * group_cov.median(), (group_cov < 0.5).sum(), len(group_cov)))

# ------------------------------------------------------------------ (C) extrapolation baseline
print('\n== (C) capacity-extrapolation baseline (no training)')


def extrapolate(cap, efc, k, mode):
    """Predicted RUL at test k from tests 0..k, or nan when the fit shows no fade."""
    if mode == 'linear, last 3':
        if k < 1:
            return np.nan
        i0 = max(0, k - 2)
        a, b = np.polyfit(efc[i0:k + 1], cap[i0:k + 1], 1)
        return (EOL_AH - b) / a - efc[k] if a < 0 else np.nan
    if mode == 'quadratic, all':
        if k < 2:
            return np.nan
        c2, c1, c0 = np.polyfit(efc[:k + 1], cap[:k + 1], 2)
        roots = np.roots([c2, c1, c0 - EOL_AH])
        roots = roots[np.isreal(roots)].real
        roots = roots[roots > efc[k]]
        return roots.min() - efc[k] if len(roots) else np.nan


ext = {}
for mode in ['linear, last 3', 'quadratic, all']:
    pred = np.full(len(S), np.nan)
    for cell, df in S.groupby('cell'):
        idx = df.index.values
        cap, efc = df['capacity'].values, df['efc_so_far'].values
        for j, k in enumerate(range(len(df))):
            pred[idx[j]] = extrapolate(cap, efc, k, mode)
    pred = np.clip(pred, 1.0, 5000.0)
    defined = ~np.isnan(pred)
    hybrid = np.where(defined, pred, rf_cond)                      # no fade yet -> conditions-only forest
    ext[mode] = (pred, defined, hybrid)
rows = []
for name, e in [('RF, conditions only', models['RF, conditions only']), ('RF, fade features', models['RF, fade features']),
                ('LSTM + att + Swish', lstm_err)] + \
        [(f'Extrapolation ({m}) + RF-cond fallback', np.abs(h - true_rul)) for m, (_, _, h) in ext.items()]:
    r = {'Model': name, 'MAE all': e.mean()}
    for s, label in enumerate(STAGES):
        r[label] = e[which == s].mean()
    rows.append(r)
for m, (p, d, _) in ext.items():
    print(f'  {m}: defined for {100 * d.mean():.0f}% of tests; '
          + ', '.join(f'{lab} {100 * d[which == s].mean():.0f}%' for s, lab in enumerate(STAGES)))
E = pd.DataFrame(rows).round(1)
E.to_csv(f'{OUT}/extrapolation_baseline.csv', index=False)
print(E.to_string(index=False))

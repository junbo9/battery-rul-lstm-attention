import numpy as np, pandas as pd
from common import EOL_AH, STAGES, S, deep_runs, fold_of_step, forest_predictions, group_of_step, steps, true_rul, which
rf_cond, rf_fade = forest_predictions()
ens = {k: v.mean(axis=0) for k, v in deep_runs.items()}
err = {'RF cond': np.abs(rf_cond - true_rul), 'RF fade': np.abs(rf_fade - true_rul),
       'LSTM+att+Swish ens': np.abs(ens['LSTM + attention + Swish'] - true_rul),
       'LSTM+att+Swish run-avg': np.abs(deep_runs['LSTM + attention + Swish'] - true_rul).mean(axis=0)}

# (A2) oracle that knows the held-out group's mean life from the sibling cells (leave-one-cell-out)
life = steps.drop_duplicates('cell').set_index('cell')[['group', 'efc_total']]
oracle = np.full(len(S), np.nan)
for i, (c, g, used) in enumerate(zip(S['cell'], S['group'], S['efc_so_far'])):
    sib = life[(life['group'] == g) & (life.index != c)]['efc_total']
    if len(sib): oracle[i] = max(sib.mean() - used, 1.0)
ok = ~np.isnan(oracle)
err['Oracle: sibling-cell mean life'] = np.abs(oracle - true_rul)
print('oracle defined for', ok.sum(), 'of', len(S), 'tests')
rows = []
for k, e in err.items():
    r = {'model': k, 'all': e[ok].mean()}
    for s, lab in enumerate(STAGES): r[lab] = e[ok & (which == s)].mean()
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string(index=False))

# relative error and sequence length by DoD bin
S2 = S.assign(rel_rf=err['RF fade'] / S['efc_total'] * 100, rel_lstm=err['LSTM+att+Swish ens'] / S['efc_total'] * 100,
              n_tests=S.groupby('cell')['step'].transform('count'))
S2['dod_bin'] = pd.cut(S2['dod'], [0, 0.4, 0.8, 1.01], labels=['<=40%', '40-80%', '>80%'])
print(S2.groupby('dod_bin', observed=True).agg(rel_rf=('rel_rf', 'median'), rel_lstm=('rel_lstm', 'median'),
      tests_per_cell=('n_tests', 'median'), life=('efc_total', 'median')).round(1).to_string())
S2['len_bin'] = pd.cut(S2['n_tests'], [0, 10, 20, 60], labels=['<=10 tests', '11-20', '>20'])
S2['e_rf'], S2['e_lstm'] = err['RF fade'], err['LSTM+att+Swish ens']
print(S2.groupby('len_bin', observed=True).agg(cells=('cell', 'nunique'), mae_rf=('e_rf', 'mean'), mae_lstm=('e_lstm', 'mean'),
      rel_rf=('rel_rf', 'median'), rel_lstm=('rel_lstm', 'median')).round(1).to_string())

# (C2) extrapolation variants, capped at the largest RUL seen in the training folds
cap_by_fold = {f: true_rul[fold_of_step != f].max() for f in range(5)}
def lin(cap, efc, k, n):
    if k < 1: return np.nan
    i0 = max(0, k - n + 1); a, b = np.polyfit(efc[i0:k + 1], cap[i0:k + 1], 1)
    return (EOL_AH - (a * efc[k] + b)) / a if a < 0 else np.nan   # from the fitted value at test k
rows = []
for n in [2, 3, 4, 6]:
    pred = np.full(len(S), np.nan)
    for cell, df in S.groupby('cell'):
        cap, efc = df['capacity'].values, df['efc_so_far'].values
        for j, idx in enumerate(df.index.values): pred[idx] = lin(cap, efc, j, n)
    cap_v = np.array([cap_by_fold[f] for f in fold_of_step])
    pred = np.clip(pred, 1.0, cap_v)
    hyb = np.where(np.isnan(pred), rf_cond, pred)
    e = np.abs(hyb - true_rul)
    r = {'variant': f'linear, last {n} tests (capped)', 'all': e.mean()}
    for s, lab in enumerate(STAGES): r[lab] = e[which == s].mean()
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string(index=False))

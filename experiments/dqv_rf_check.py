"""How robust is the forest's gain from the ΔQ inputs? Forest seeds and a group bootstrap of the paired difference."""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import common as C  # noqa: E402

DQ = ['dq_mean', 'dq_min', 'dq_logvar']
steps = C.steps.merge(pd.read_csv(C.REPO / 'data' / 'dqv_features.csv'), on=['cell', 'step'], how='left')
steps['dq_logvar'] = steps['dq_logvar'].where(steps['step'] > 0, -7.0)
steps[DQ] = steps.groupby('cell')[DQ].ffill()


def rf_with(features, seed):
    pred = np.zeros(len(steps))
    for train, test in C.FOLDS:
        tr = steps['cell'].isin(set(C.cell_ids[train])).values
        te = steps['cell'].isin(set(C.cell_ids[test])).values
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
        rf.fit(steps.loc[tr, features].values, np.log(steps.loc[tr, 'rul_efc'].values))
        pred[te] = np.exp(rf.predict(steps.loc[te, features].values))
    return pred[C.step_rows]


err = {}
for name, feats in [('base', C.FEATURES), ('dq', C.FEATURES + DQ)]:
    err[name] = [np.abs(rf_with(feats, s) - C.true_rul) for s in range(5)]
    print(name, 'MAE by forest seed:', [round(e.mean(), 1) for e in err[name]],
          '| first 20%:', [round(e[C.which == 0].mean(), 1) for e in err[name]])

# paired difference, averaged over forest seeds; bootstrap over the 63 experimental groups
d = np.mean(err['dq'], axis=0) - np.mean(err['base'], axis=0)
g = C.group_of_step
groups = np.unique(g)
rng = np.random.default_rng(0)
idx = {k: np.where(g == k)[0] for k in groups}
for label, mask in [('all', np.ones(len(d), bool)), ('first 20%', C.which == 0), ('20-60%', (C.which == 1) | (C.which == 2))]:
    boots = []
    for _ in range(2000):
        pick = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        pick = pick[mask[pick]]
        boots.append(d[pick].mean())
    per_group = pd.Series(d[mask]).groupby(g[mask]).mean()
    print(f'{label:10s} mean change {d[mask].mean():6.1f} EFC | 95% CI {np.percentile(boots, 2.5):6.1f} to {np.percentile(boots, 97.5):6.1f}'
          f' | groups improved {int((per_group < 0).sum())}/{len(per_group)}')

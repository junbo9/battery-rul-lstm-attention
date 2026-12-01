"""Rebuild the training notebook's data, folds and out-of-fold predictions for the follow-up analyses."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EOL_AH = 0.200
RUL_FLOOR = 10.0
COND = ['c_chg', 'c_dis', 'dod']
FEATURES = ['capacity', 'efc_so_far', 'cap_lost', 'slope'] + COND

steps = pd.read_csv(REPO / 'data' / 'rul_steps.csv')
steps = steps.query('rul_efc > 0').sort_values(['cell', 'step']).reset_index(drop=True)
steps['life_frac'] = steps['efc_so_far'] / steps['efc_total']
steps['cap_lost'] = steps.groupby('cell')['capacity'].transform('first') - steps['capacity']
d_cap = steps.groupby('cell')['capacity'].diff(2)
d_efc = steps.groupby('cell')['efc_so_far'].diff(2)
steps['slope'] = (d_cap / d_efc).fillna(0.0)

cell_ids = steps['cell'].drop_duplicates().values
cell_group = steps.drop_duplicates('cell').set_index('cell')['group'].loc[cell_ids].values
T_MAX = steps.groupby('cell').size().max()
X = np.zeros((len(cell_ids), T_MAX, len(FEATURES)), dtype=np.float32)
RUL = np.zeros((len(cell_ids), T_MAX), dtype=np.float32)
M = np.zeros((len(cell_ids), T_MAX), dtype=bool)
row_index = np.full((len(cell_ids), T_MAX), -1)
for i, cell in enumerate(cell_ids):
    df = steps[steps['cell'] == cell]
    t = len(df)
    X[i, :t], RUL[i, :t], M[i, :t], row_index[i, :t] = df[FEATURES].values, df['rul_efc'].values, True, df.index.values
Y = np.log(np.maximum(RUL, RUL_FLOOR))
FOLDS = list(GroupKFold(n_splits=5).split(cell_ids, groups=cell_group))

# fold of every cell, and of every real step in the notebook's prediction order
cell_fold = np.zeros(len(cell_ids), dtype=int)
for f, (_, test) in enumerate(FOLDS):
    cell_fold[test] = f
fold_grid = np.repeat(cell_fold[:, None], T_MAX, axis=1)

saved = pickle.load(open(HERE / 'predictions.pkl', 'rb'))   # written by run_notebook.py
step_rows = saved['step_rows']
assert np.array_equal(step_rows, row_index[M]), 'prediction order differs from the rebuilt data'
true_rul = saved['true_rul'].astype(float)
which = saved['which']
fold_of_step = fold_grid[M]
q_low, q_mid, q_high = (saved[k].astype(float) for k in ('q_low', 'q_mid', 'q_high'))
deep_runs = {k: np.array(v, dtype=float) for k, v in saved['deep_pred'].items()}   # (5 runs, steps)
STAGES = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']

S = steps.loc[step_rows].reset_index(drop=True)      # step table in prediction order
group_of_step = S['group'].values
cell_of_step = S['cell'].values


def forest_predictions():
    """The notebook's two random forests, refit on the same folds (deterministic)."""
    first_step = steps[steps['step'] == 0]
    rf_cond, rf_fade = np.zeros(len(steps)), np.zeros(len(steps))
    for train, test in FOLDS:
        tr_cells = set(cell_ids[train])
        tr = steps['cell'].isin(tr_cells).values
        te = steps['cell'].isin(set(cell_ids[test])).values
        total = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
        f_tr = first_step[first_step['cell'].isin(tr_cells)]
        total.fit(f_tr[COND].values, np.log(f_tr['efc_total'].values))
        rf_cond[te] = np.maximum(np.exp(total.predict(steps.loc[te, COND].values)) - steps.loc[te, 'efc_so_far'].values, 1.0)
        fade = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
        fade.fit(steps.loc[tr, FEATURES].values, np.log(steps.loc[tr, 'rul_efc'].values))
        rf_fade[te] = np.exp(fade.predict(steps.loc[te, FEATURES].values))
    return rf_cond[step_rows], rf_fade[step_rows]

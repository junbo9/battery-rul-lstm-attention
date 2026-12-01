"""ΔQ(V) experiment: do features of the C/5 discharge curve improve RUL prediction, especially early in life?

Usage: python dqv_experiment.py dqv_features.csv [n_seeds]
Same data, folds, forest settings and LSTM training as 02_train_models.ipynb.
"""
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

import common as C  # noqa: E402

DQV_FILE = sys.argv[1]
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
OUT = str(Path(__file__).resolve().parent / 'results' / 'dqv_results')
Path(OUT).parent.mkdir(exist_ok=True)
DQ = ['dq_mean', 'dq_min', 'dq_logvar']
EXTRA = ['c2_ratio', 'ica_peak_v', 'ica_peak_h', 'curve_max_ah']
NEW = DQ + EXTRA

# ------------------------------------------------------------------ merge the new features onto the notebook's step table
steps = C.steps.copy()
dqv = pd.read_csv(DQV_FILE)
steps = steps.merge(dqv, on=['cell', 'step'], how='left', validate='one_to_one')
assert len(steps) == len(C.steps) and (steps['cell'].values == C.steps['cell'].values).all()
print('rows:', len(steps), '| missing per feature:', steps[NEW].isna().sum().to_dict())
LOGVAR_FLOOR = np.floor(steps['dq_logvar'].min()) - 1          # first test: no change yet (log of ~0 variance)
steps['dq_logvar'] = steps['dq_logvar'].where(steps['step'] > 0, LOGVAR_FLOOR)
steps[NEW] = steps.groupby('cell')[NEW].ffill()                 # a missing curve repeats the previous test (causal)
steps[NEW] = steps[NEW].fillna(steps[NEW].median())
print('dq_logvar at the first test set to', LOGVAR_FLOOR)

# ------------------------------------------------------------------ 1. does the curve separate cells cycled the same way?
first = steps[steps['step'].isin([1, 2, 3])].copy()
first['log_life'] = np.log(first['efc_total'])
size = first.groupby(['group', 'step'])['cell'].transform('count')
diag = []
for s in [1, 2, 3]:
    d = first[(first['step'] == s)]
    w = d[size.loc[d.index] >= 2].copy()
    for f in NEW + ['capacity', 'cap_lost']:
        rho_all = spearmanr(d[f], d['log_life'], nan_policy='omit')[0]
        fx = w[f] - w.groupby('group')[f].transform('mean')
        fy = w['log_life'] - w.groupby('group')['log_life'].transform('mean')
        rho_in = spearmanr(fx, fy, nan_policy='omit')[0]
        diag.append({'step': s, 'feature': f, 'rho_all_cells': rho_all, 'rho_within_group': rho_in, 'n_cells': len(w)})
diag = pd.DataFrame(diag)
print('\nSpearman correlation with total life (all cells / within groups):')
print(diag.pivot(index='feature', columns='step', values=['rho_all_cells', 'rho_within_group']).round(2))
diag.round(3).to_csv(f'{OUT}_within_group.csv', index=False)

# ------------------------------------------------------------------ metrics
true_rul, which, cell_of = C.true_rul, C.which, C.cell_of_step


def metrics(pred):
    e = np.abs(pred - true_rul)
    return [e.mean(), pd.Series(e).groupby(cell_of).mean().mean()] + [e[which == b].mean() for b in range(5)]


COLS = ['MAE', 'Cell-avg MAE'] + C.STAGES
rows = {}

# ------------------------------------------------------------------ 2. random forest with the new inputs (same folds)
def rf_with(features):
    pred = np.zeros(len(steps))
    for train, test in C.FOLDS:
        tr = steps['cell'].isin(set(C.cell_ids[train])).values
        te = steps['cell'].isin(set(C.cell_ids[test])).values
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
        rf.fit(steps.loc[tr, features].values, np.log(steps.loc[tr, 'rul_efc'].values))
        pred[te] = np.exp(rf.predict(steps.loc[te, features].values))
    return pred[C.step_rows]


t0 = time.time()
for name, feats in [('RF, seven inputs', C.FEATURES), ('RF, seven inputs + ΔQ', C.FEATURES + DQ),
                    ('RF, seven inputs + all curve features', C.FEATURES + NEW)]:
    rows[name] = metrics(rf_with(feats))
    print(f'{name}: MAE {rows[name][0]:.1f} | first 20% {rows[name][2]:.1f}  ({time.time() - t0:.0f} s)')

# ------------------------------------------------------------------ 3. LSTM + attention + Swish with the new inputs
class RULNet(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.attention = nn.MultiheadAttention(hidden, num_heads=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, padding):
        states, _ = self.lstm(x)
        t = x.shape[1]
        future = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        context, _ = self.attention(states, states, states, attn_mask=future, key_padding_mask=padding)
        return self.head(torch.cat([states, context], dim=-1)).squeeze(-1)


BATCH, LR, MAX_EPOCHS, PATIENCE, CHECK_EVERY = 32, 3e-3, 120, 20, 2
M, Y, RUL, cell_group = C.M, C.Y, C.RUL, C.cell_group


def tensor_of(features):
    Xf = np.zeros((len(C.cell_ids), C.T_MAX, len(features)), dtype=np.float32)
    for i, cell in enumerate(C.cell_ids):
        df = steps[steps['cell'] == cell]
        Xf[i, :len(df)] = df[features].values
    return Xf


def train_fold(Xf, train, test, seed):
    torch.manual_seed(seed)
    groups = np.unique(cell_group[train])
    np.random.RandomState(seed).shuffle(groups)
    held_out = np.isin(cell_group[train], groups[:len(groups) // 5])
    val, fit = train[held_out], train[~held_out]
    mean, std = Xf[fit][M[fit]].mean(axis=0), Xf[fit][M[fit]].std(axis=0) + 1e-8
    scale = lambda a: torch.tensor((a - mean) / std)
    x, y, m = scale(Xf[fit]), torch.tensor(Y[fit]), torch.tensor(M[fit])
    x_val, pad_val = scale(Xf[val]), torch.tensor(~M[val])
    model = RULNet(Xf.shape[2])
    with torch.no_grad():
        model.head[-1].bias.fill_(float(Y[fit][M[fit]].mean()))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    best, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH):
            b = order[start:start + BATCH]
            opt.zero_grad()
            loss = ((model(x[b], ~m[b]) - y[b])[m[b]] ** 2).mean()
            loss.backward()
            opt.step()
        if epoch % CHECK_EVERY == 0:
            model.eval()
            with torch.no_grad():
                err = np.abs(np.exp(model(x_val, pad_val).numpy()) - RUL[val])[M[val]].mean()
            if err < best:
                best, best_epoch, best_state = err, epoch, {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return np.exp(model(scale(Xf[test]), torch.tensor(~M[test])).numpy())


def lstm_runs(features):
    Xf = tensor_of(features)
    runs = []
    for seed in range(N_SEEDS):
        pred = np.zeros_like(RUL)
        for train, test in C.FOLDS:
            pred[test] = train_fold(Xf, train, test, seed)
        runs.append(pred[M])
    return np.array(runs)


published = C.deep_runs['LSTM + attention + Swish']
rows['LSTM + att. + Swish, seven inputs (published, 5-run mean)'] = list(np.mean([metrics(p) for p in published], axis=0))
rows['LSTM + att. + Swish, seven inputs (published, ensemble)'] = metrics(published.mean(axis=0))
for name, feats in [('+ ΔQ', C.FEATURES + DQ), ('+ all curve features', C.FEATURES + NEW)]:
    t0 = time.time()
    runs = lstm_runs(feats)
    per_run = [metrics(p) for p in runs]
    rows[f'LSTM + att. + Swish {name} (5-run mean)'] = list(np.mean(per_run, axis=0))
    rows[f'LSTM + att. + Swish {name} (ensemble)'] = metrics(runs.mean(axis=0))
    np.save(f'{OUT}_lstm_{"dq" if name == "+ ΔQ" else "all"}.npy', runs)
    print(f'LSTM {name}: MAE per run {[round(r[0], 1) for r in per_run]} | ensemble {rows[f"LSTM + att. + Swish {name} (ensemble)"][0]:.1f} ({time.time() - t0:.0f} s)')

bench = pd.read_csv(f'{C.REPO}/figures/error_sources.csv', index_col=0)
res = pd.DataFrame(rows, index=COLS).T.round(1)
print('\n', res.to_string())
print('\nSame-condition benchmark by stage:', bench.iloc[-1].to_dict())
res.to_csv(f'{OUT}.csv')

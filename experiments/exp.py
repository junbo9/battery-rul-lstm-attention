"""Experiment harness on the real rul_steps.csv: baselines + LSTM variants, GroupKFold by group."""
import sys, time, math, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor

torch.set_num_threads(4)
EPS = []
S = pd.read_csv(sys.argv[1]).query('rul_efc > 0').reset_index(drop=True)
S['life_frac'] = S['efc_so_far'] / S['efc_total']
S['cap_lost'] = S.groupby('cell')['capacity'].transform('first') - S['capacity']
S['slope'] = (S.groupby('cell')['capacity'].diff(2) / S.groupby('cell')['efc_so_far'].diff(2)).fillna(0.0)
S['slope1'] = (S.groupby('cell')['capacity'].diff(1) / S.groupby('cell')['efc_so_far'].diff(1)).fillna(0.0)
COND = ['c_chg', 'c_dis', 'dod']
S['margin'] = S['capacity'] - 0.2                                   # capacity left before end of life
S['avg_rate'] = (S['cap_lost'] / S['efc_so_far'].replace(0, np.nan)).fillna(0.0)   # mean fade per EFC so far
def lin_rul(rate): return np.log(np.clip(S['margin'] / np.maximum(rate, 1e-6), 1.0, 1e4))
S['lin_avg'] = lin_rul(S['avg_rate'])                               # log RUL if fade continued at the mean rate
S['lin_recent'] = lin_rul(-S['slope'])                              # ... at the recent rate
S['log_efc'] = np.log1p(S['efc_so_far'])

cell_ids = S['cell'].drop_duplicates().values
cell_group = S.drop_duplicates('cell').set_index('cell')['group'].loc[cell_ids].values
T = S.groupby('cell').size().max()
cv = GroupKFold(n_splits=5)
FOLDS = list(cv.split(cell_ids, groups=cell_group))


def tensors(features):
    X = np.zeros((len(cell_ids), T, len(features)), dtype=np.float32)
    R = np.zeros((len(cell_ids), T), dtype=np.float32)
    M = np.zeros((len(cell_ids), T), dtype=bool)
    idx = np.full((len(cell_ids), T), -1)
    for i, c in enumerate(cell_ids):
        df = S[S['cell'] == c].sort_values('step')
        t = len(df)
        X[i, :t] = df[features].values; R[i, :t] = df['rul_efc'].values; M[i, :t] = True; idx[i, :t] = df.index.values
    return X, R, M, idx


class Net(nn.Module):
    def __init__(self, nf, hidden=32, act='swish', attention=False, heads=1, layers=1, dropout=0.0):
        super().__init__()
        a = nn.SiLU if act == 'swish' else nn.ReLU
        self.lstm = nn.LSTM(nf, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True) if attention else None
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden * (2 if attention else 1), 32), a(), nn.Linear(32, 1))

    def forward(self, x, pad=None, return_weights=False):
        h, _ = self.lstm(x)
        w = None
        if self.attention is not None:
            t = x.shape[1]
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)  # no looking ahead
            ctx, w = self.attention(h, h, h, attn_mask=causal, key_padding_mask=pad, need_weights=True)
            h = torch.cat([h, ctx], dim=-1)
        out = self.head(self.drop(h)).squeeze(-1)
        return (out, w) if return_weights else out


def run_dl(features, target='log', floor=10.0, epochs=300, lr=5e-3, hidden=32, act='swish', attention=False,
           bias_init=False, cosine=False, loss='mse', wd=1e-4, seeds=3, heads=1, dropout=0.0, layers=1, clip=None,
           early_stop=False, patience=60, noise=0.0, batch=0, check=10):
    X, R, M, idx = tensors(features)
    if target == 'log':
        Y = np.log(np.maximum(R, floor)); inv = np.exp
    else:
        Y = R / 1000.0; inv = lambda p: p * 1000.0
    preds = []
    for s in range(seeds):
        P = np.zeros_like(Y)
        for tr, te in FOLDS:
            torch.manual_seed(s)
            mean = X[tr][M[tr]].mean(0); std = X[tr][M[tr]].std(0) + 1e-8
            sc = lambda a: torch.tensor((a - mean) / std)
            x, y, m = sc(X[tr]), torch.tensor(Y[tr]), torch.tensor(M[tr])
            net = Net(len(features), hidden, act, attention, heads, layers, dropout)
            if bias_init:
                with torch.no_grad(): net.head[-1].bias.fill_(float(Y[tr][M[tr]].mean()))
            opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs) if cosine else None
            lf = nn.SmoothL1Loss() if loss == 'huber' else nn.MSELoss()
            if early_stop:      # hold out 20% of the training groups to pick the stopping epoch
                g = cell_group[tr]; ug = np.unique(g); rs = np.random.RandomState(s); rs.shuffle(ug)
                vg = set(ug[:max(1, len(ug) // 5)]); vmask = np.array([gg in vg for gg in g])
                va, tr2 = tr[vmask], tr[~vmask]
                mean = X[tr2][M[tr2]].mean(0); std = X[tr2][M[tr2]].std(0) + 1e-8
                sc = lambda a: torch.tensor((a - mean) / std)
                x, y, m = sc(X[tr2]), torch.tensor(Y[tr2]), torch.tensor(M[tr2])
                xv, mv, rv = sc(X[va]), M[va], R[va]
                if bias_init:
                    with torch.no_grad(): net.head[-1].bias.fill_(float(Y[tr2][M[tr2]].mean()))
            pad = ~m
            best, best_state, best_ep = 1e18, None, 0
            for ep in range(epochs):
                net.train()
                order = torch.randperm(len(x)) if batch else torch.arange(len(x))
                for b0 in range(0, len(x), batch or len(x)):
                    bi = order[b0:b0 + (batch or len(x))]
                    opt.zero_grad()
                    xin = x[bi] + noise * torch.randn_like(x[bi]) if noise else x[bi]
                    l = lf(net(xin, pad[bi])[m[bi]], y[bi][m[bi]]); l.backward()
                    if clip: nn.utils.clip_grad_norm_(net.parameters(), clip)
                    opt.step()
                if sched: sched.step()
                if early_stop and (ep + 1) % check == 0:
                    net.eval()
                    with torch.no_grad(): pv = inv(net(xv, torch.tensor(~mv)).numpy()[mv])
                    v = np.abs(np.maximum(pv, 0) - rv[mv]).mean()
                    if v < best: best, best_ep, best_state = v, ep + 1, {k: t.clone() for k, t in net.state_dict().items()}
                    elif ep + 1 - best_ep >= patience: break
            if early_stop: net.load_state_dict(best_state); EPS.append(best_ep)
            net.eval()
            with torch.no_grad(): P[te] = net(sc(X[te]), torch.tensor(~M[te])).numpy()
        preds.append(np.maximum(inv(P[M]), 0.0))
    return preds, R[M], idx[M]


def report(name, preds, true, rows):
    lf = S['life_frac'].values[rows]
    maes = [np.abs(p - true).mean() for p in preds]
    p = np.mean(preds, 0); err = np.abs(p - true)
    bins = np.clip((lf * 5).astype(int), 0, 4)
    by = [err[bins == b].mean() for b in range(5)]
    print(f'{name:46s} MAE {np.mean(maes):6.1f} +-{np.std(maes):4.1f} | ens {err.mean():6.1f} | RMSE {np.sqrt((err**2).mean()):6.1f} | '
          f'medAPE {100*np.median(np.abs(preds[0]-true)/true):5.1f} | bins ' + ' '.join(f'{v:5.0f}' for v in by), flush=True)


def rf_baselines():
    feats = ['capacity', 'efc_so_far', 'cap_lost', 'slope'] + COND
    first = S[S['step'] == 0]
    a, b = np.zeros(len(S)), np.zeros(len(S))
    for tr, te in FOLDS:
        trc, tec = set(cell_ids[tr]), set(cell_ids[te])
        trm, tem = S['cell'].isin(trc).values, S['cell'].isin(tec).values
        f = first[first['cell'].isin(trc)]
        m = RandomForestRegressor(300, min_samples_leaf=2, random_state=0, n_jobs=4).fit(f[COND].values, np.log(f['efc_total'].values))
        a[tem] = np.maximum(np.exp(m.predict(S.loc[tem, COND].values)) - S.loc[tem, 'efc_so_far'].values, 1.0)
        m = RandomForestRegressor(300, min_samples_leaf=2, random_state=0, n_jobs=4).fit(S.loc[trm, feats].values, np.log(S.loc[trm, 'rul_efc'].values))
        b[tem] = np.exp(m.predict(S.loc[tem, feats].values))
    c = np.zeros(len(S))
    for tr, te in FOLDS:
        trm, tem = S['cell'].isin(set(cell_ids[tr])).values, S['cell'].isin(set(cell_ids[te])).values
        m = RandomForestRegressor(300, min_samples_leaf=2, random_state=0, n_jobs=4).fit(S.loc[trm, PHYS].values, np.log(S.loc[trm, 'rul_efc'].values))
        c[tem] = np.exp(m.predict(S.loc[tem, PHYS].values))
    return a, b, c


BASE = ['capacity', 'efc_so_far'] + COND
RICH = ['capacity', 'efc_so_far', 'cap_lost', 'slope'] + COND
PHYS = ['capacity', 'efc_so_far', 'log_efc', 'cap_lost', 'slope', 'avg_rate', 'lin_avg', 'lin_recent'] + COND

if __name__ == '__main__':
    configs = json.loads(sys.argv[2])
    X, R, M, idx = tensors(BASE); true, rows = R[M], idx[M]
    if '--rf' in sys.argv:
        a, b, c = rf_baselines()
        report('RF conditions only', [a[rows]], true, rows); report('RF fade features', [b[rows]], true, rows); report('RF phys features', [c[rows]], true, rows)
    for name, kw in configs.items():
        t0 = time.time()
        kw = dict(kw); kw['features'] = {'base': BASE, 'rich': RICH, 'phys': PHYS}[kw.pop('f', 'base')]
        preds, true, rows = run_dl(**kw)
        report(name, preds, true, rows); print(f'   ({time.time()-t0:.0f}s) stop epochs: {EPS}', flush=True); EPS.clear()

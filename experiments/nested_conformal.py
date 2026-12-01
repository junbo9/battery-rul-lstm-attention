"""Split-conformal calibration nested inside each outer fold: calibration groups are taken from that fold's training
groups and never used for fitting or early stopping; the outer test fold is used only for the final evaluation."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import FEATURES, FOLDS, M, RUL, RUL_FLOOR, X, Y, STAGES, cell_group, row_index, steps, true_rul, which

torch.set_num_threads(4)
BATCH, LR, MAX_EPOCHS, PATIENCE, CHECK_EVERY = 32, 3e-3, 120, 20, 2
QUANTILES = [0.1, 0.5, 0.9]
N_SEEDS = 5


class QuantileRULNet(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.attention = nn.MultiheadAttention(hidden, num_heads=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.SiLU(), nn.Linear(32, len(QUANTILES)))

    def forward(self, x, padding):
        states, _ = self.lstm(x)
        t = x.shape[1]
        future = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        context, _ = self.attention(states, states, states, attn_mask=future, key_padding_mask=padding)
        return self.head(torch.cat([states, context], dim=-1))


def pinball_loss(pred, target):
    q = torch.tensor(QUANTILES)
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


def train_quantile(train, seed):
    torch.manual_seed(seed)
    groups = np.unique(cell_group[train]); np.random.RandomState(seed).shuffle(groups)
    held_out = np.isin(cell_group[train], groups[:len(groups) // 5])
    val, fit = train[held_out], train[~held_out]
    mean = X[fit][M[fit]].mean(axis=0); std = X[fit][M[fit]].std(axis=0) + 1e-8
    scale = lambda a: torch.tensor((a - mean) / std)
    x, y, m = scale(X[fit]), torch.tensor(Y[fit]), torch.tensor(M[fit])
    x_val, y_val, m_val = scale(X[val]), torch.tensor(Y[val]), torch.tensor(M[val])
    model = QuantileRULNet(len(FEATURES))
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.tensor(np.quantile(Y[fit][M[fit]], QUANTILES), dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    best_loss, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); order = torch.randperm(len(x))
        for s in range(0, len(x), BATCH):
            b = order[s:s + BATCH]; opt.zero_grad()
            loss = pinball_loss(model(x[b], ~m[b])[m[b]], y[b][m[b]]); loss.backward(); opt.step()
        if epoch % CHECK_EVERY == 0:
            model.eval()
            with torch.no_grad():
                vl = pinball_loss(model(x_val, ~m_val)[m_val], y_val[m_val]).item()
            if vl < best_loss:
                best_loss, best_epoch, best_state = vl, epoch, {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()

    def predict(cells):
        with torch.no_grad():
            return np.sort(model(scale(X[cells]), torch.tensor(~M[cells])).numpy(), axis=-1)
    return predict


def offset(s, alpha=0.2):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method='higher')


t0 = time.time()
lo_raw, hi_raw = np.zeros_like(RUL), np.zeros_like(RUL)
lo_cal, hi_cal = np.zeros_like(RUL), np.zeros_like(RUL)
n_cal_groups = []
for f, (train, test) in enumerate(FOLDS):
    groups = np.unique(cell_group[train])
    cal_groups = np.random.RandomState(100 + f).choice(groups, size=len(groups) // 5, replace=False)
    is_cal = np.isin(cell_group[train], cal_groups)
    cal, fit = train[is_cal], train[~is_cal]
    n_cal_groups.append(len(cal_groups))
    p_cal, p_test = [], []
    for seed in range(N_SEEDS):
        predict = train_quantile(fit, seed)
        p_cal.append(predict(cal)); p_test.append(predict(test))
    p_cal, p_test = np.mean(p_cal, axis=0), np.mean(p_test, axis=0)          # average the five runs' log-quantiles
    # calibration scores on the held-out calibration groups (log space), one offset per predicted stage
    y_c = Y[cal][M[cal]]
    lo_c, mid_c, hi_c = p_cal[M[cal]].T
    score = np.maximum(lo_c - y_c, y_c - hi_c)
    used_c = X[cal][M[cal]][:, FEATURES.index('efc_so_far')]
    stage_c = np.clip((used_c / (used_c + np.exp(mid_c)) * 5).astype(int), 0, 4)
    lo_t, mid_t, hi_t = p_test[..., 0], p_test[..., 1], p_test[..., 2]
    used_t = X[test][..., FEATURES.index('efc_so_far')]
    stage_t = np.clip((used_t / (used_t + np.exp(mid_t)) * 5).astype(int), 0, 4)
    off = np.zeros_like(lo_t)
    for b in range(5):
        sel = stage_c == b
        off[stage_t == b] = offset(score[sel]) if sel.sum() >= 30 else offset(score)
    lo_raw[test], hi_raw[test] = np.exp(lo_t), np.exp(hi_t)
    lo_cal[test], hi_cal[test] = np.exp(lo_t - off), np.exp(hi_t + off)
    print(f'fold {f}: {len(cal_groups)} calibration groups, {M[cal].sum()} calibration tests, {time.time() - t0:.0f} s', flush=True)

rows = []
for name, (lo, hi) in {'Quantile LSTM (fit on 80% of training groups)': (lo_raw[M], hi_raw[M]),
                       'Nested split-conformal': (lo_cal[M], hi_cal[M])}.items():
    inside = (true_rul >= lo) & (true_rul <= hi)
    r = {'Interval': name, 'Coverage all': 100 * inside.mean(), 'Width all': np.median(hi - lo)}
    for s, lab in enumerate(STAGES):
        r['Cov ' + lab] = 100 * inside[which == s].mean(); r['W ' + lab] = np.median((hi - lo)[which == s])
    rows.append(r)
    per_group = pd.Series(inside).groupby(steps['group'].values[row_index[M]]).mean()
    print(f'{name}: per-group coverage median {100 * per_group.median():.0f}%, groups below 50%: {(per_group < 0.5).sum()}')
C = pd.DataFrame(rows).round(1)
(Path(__file__).resolve().parent / 'results').mkdir(exist_ok=True)
C.to_csv(Path(__file__).resolve().parent / 'results' / 'nested_conformal.csv', index=False)
print(C.set_index('Interval').T.to_string())

"""Learning curve: MAE on held-out groups vs number of training groups (RF fade features and LSTM + attention + Swish)."""
import sys, time, json
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from common import FEATURES, FOLDS, M, RUL, X, Y, cell_group, cell_ids
torch.set_num_threads(4)
BATCH, LR, MAX_EPOCHS, PATIENCE, CHECK_EVERY = 32, 3e-3, 120, 20, 2

class RULNet(nn.Module):
    def __init__(self, n_features, hidden=32, attention=True, activation='swish'):
        super().__init__()
        act = nn.SiLU() if activation == 'swish' else nn.ReLU()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.attention = nn.MultiheadAttention(hidden, num_heads=1, batch_first=True) if attention else None
        self.head = nn.Sequential(nn.Linear(hidden * (2 if attention else 1), 32), act, nn.Linear(32, 1))
    def forward(self, x, padding):
        states, _ = self.lstm(x)
        if self.attention is not None:
            t = x.shape[1]
            future = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
            context, _ = self.attention(states, states, states, attn_mask=future, key_padding_mask=padding)
            states = torch.cat([states, context], dim=-1)
        return self.head(states).squeeze(-1)

def train_fold(train, test, seed):
    torch.manual_seed(seed)
    groups = np.unique(cell_group[train]); np.random.RandomState(seed).shuffle(groups)
    held_out = np.isin(cell_group[train], groups[:len(groups) // 5])
    val, fit = train[held_out], train[~held_out]
    mean = X[fit][M[fit]].mean(axis=0); std = X[fit][M[fit]].std(axis=0) + 1e-8
    scale = lambda a: torch.tensor((a - mean) / std)
    x, y, m = scale(X[fit]), torch.tensor(Y[fit]), torch.tensor(M[fit])
    x_val, pad_val = scale(X[val]), torch.tensor(~M[val])
    model = RULNet(len(FEATURES))
    with torch.no_grad(): model.head[-1].bias.fill_(float(Y[fit][M[fit]].mean()))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    best_error, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); order = torch.randperm(len(x))
        for s in range(0, len(x), BATCH):
            b = order[s:s + BATCH]; opt.zero_grad()
            loss = ((model(x[b], ~m[b]) - y[b])[m[b]] ** 2).mean(); loss.backward(); opt.step()
        if epoch % CHECK_EVERY == 0:
            model.eval()
            with torch.no_grad(): pv = np.exp(model(x_val, pad_val).numpy())
            error = np.abs(pv - RUL[val])[M[val]].mean()
            if error < best_error: best_error, best_epoch, best_state = error, epoch, {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): return np.exp(model(scale(X[test]), torch.tensor(~M[test])).numpy())

def rf_fold(train, test):
    tr = np.zeros_like(M); tr[train] = M[train]
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
    rf.fit(X[tr], np.log(RUL[tr]))
    out = np.zeros_like(RUL); te = np.zeros_like(M); te[test] = M[test]
    out[te] = np.exp(rf.predict(X[te])); return out[test]

if __name__ == '__main__':
    fracs = [float(f) for f in sys.argv[1].split(',')]; seeds = [int(s) for s in sys.argv[2].split(',')]
    out = sys.argv[3]; results = []
    import os; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for frac in fracs:
        for seed in seeds:
            t0 = time.time(); e_lstm, e_rf, n_tr = [], [], []
            for f, (train, test) in enumerate(FOLDS):
                groups = np.unique(cell_group[train])
                keep = np.random.RandomState(1000 * seed + f).choice(groups, size=max(4, round(frac * len(groups))), replace=False)
                sub = train[np.isin(cell_group[train], keep)]
                p = train_fold(sub, test, seed); e_lstm.append(np.abs(p - RUL[test])[M[test]])
                q = rf_fold(sub, test); e_rf.append(np.abs(q - RUL[test])[M[test]])
                n_tr.append(len(keep))
            r = dict(frac=frac, seed=seed, groups=float(np.mean(n_tr)), lstm=float(np.concatenate(e_lstm).mean()),
                     rf=float(np.concatenate(e_rf).mean()), sec=round(time.time() - t0))
            results.append(r); print(json.dumps(r), flush=True)
            json.dump(results, open(out, 'w'))

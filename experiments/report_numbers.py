"""Numbers quoted in the report that 02_train_models.ipynb does not print.

Part A needs only data/rul_steps.csv. Part B needs predictions.pkl from run_notebook.py.
Usage, from the repository root:   python experiments/report_numbers.py
Each line ends with the value given in the report, in brackets.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
steps = pd.read_csv(HERE.parent / 'data' / 'rul_steps.csv').query('rul_efc > 0')
cells = steps.drop_duplicates('cell')            # one row per cell: group, conditions and total life

print('A. Usage and lifetime (one row per cell, 245 cells)')
shallow = cells[(cells['dod'] >= 0.2) & (cells['dod'] <= 0.4)]['efc_total'].median()
deep = cells[cells['dod'] > 0.8]['efc_total'].median()
print(f'  Median life at 20-40% DoD {shallow:.0f} EFC, above 80% DoD {deep:.0f} EFC, ratio {shallow / deep:.1f}   [1,373, 545, 2.5]')
spread = cells.groupby('group')['efc_total'].agg(lambda s: s.max() / s.min() if len(s) > 1 else np.nan).dropna()
print(f'  Longest / shortest life within a group: median {spread.median():.1f}, largest {spread.max():.1f}   [1.5, 3.1]')
for col, quoted in [('dod', '-0.76'), ('c_dis', '+0.39'), ('c_chg', '-0.04')]:
    rho, _ = spearmanr(cells[col], cells['efc_total'])
    print(f'  Spearman rho, {col} vs life: {rho:+.2f}   [{quoted}]')
for label, sel, quoted in [('DoD <= 40%', cells['dod'] <= 0.4, '-0.12'),
                           ('40% < DoD <= 80%', (cells['dod'] > 0.4) & (cells['dod'] <= 0.8), '-0.14'),
                           ('DoD > 80%', cells['dod'] > 0.8, '-0.30, p = 0.01')]:
    rho, p = spearmanr(cells.loc[sel, 'c_chg'], cells.loc[sel, 'efc_total'])
    print(f'  Spearman rho, charge rate vs life, {label} ({sel.sum()} cells): {rho:+.2f}, p = {p:.2f}   [{quoted}]')

print('\nB. Intervals and signed errors near the end of life (held-out predictions)')
import common as C   # noqa: E402  (loads predictions.pkl)

true, lo, hi = C.true_rul, C.q_low, C.q_high
last = C.S['life_frac'].values >= 0.8                 # last 20% of life
inside = (true >= lo) & (true <= hi)
print(f'  Quantile LSTM coverage: all tests {100 * inside.mean():.1f}%, last 20% of life {100 * inside[last].mean():.1f}%   [73.2, 68.8]')
print(f'  Last 20%: true RUL below the interval {100 * (true[last] < lo[last]).mean():.1f}%, '
      f'above it {100 * (true[last] > hi[last]).mean():.1f}%   [21.3, 9.9]')
floored = np.maximum(true[last], 10.0)
print(f'  Last 20%: true RUL below 10 EFC {100 * (true[last] < 10).mean():.1f}%; '
      f'coverage with the truth floored at 10 EFC {100 * ((floored >= lo[last]) & (floored <= hi[last])).mean():.1f}%   [6.7, 71.7]')
ensemble = C.deep_runs['LSTM + attention + Swish'].mean(axis=0)
signed = [(ensemble - true)[C.which == b].mean() for b in range(5)]
print('  Mean signed error (prediction - truth) of the LSTM + attention + Swish ensemble by share of life used: '
      + ', '.join(f'{stage} {e:+.0f}' for stage, e in zip(C.STAGES, signed)) + '   [0-20% -57, 60-80% +29]')

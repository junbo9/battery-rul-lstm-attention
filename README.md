# Battery RUL Prediction with LSTM, Attention and Swish

**MASC 520 Final Project** · Junbo Shim, Mork Family Department of Chemical Engineering and Materials Science, University of Southern California

This README walks through the code. The code predicts the remaining useful life (RUL) of lithium-ion cells from their weekly capacity tests and usage conditions, and tests every model on usage conditions it never saw in training. It turns the raw ISU-ILCC records into one row per weekly test (section 1), trains an LSTM with causal self-attention and a Swish head next to two random-forest baselines and runs the follow-up analyses (section 2), and runs the final models in a web page (section 3). The study itself is written up in [`paper/report.md`](paper/report.md).

Every part of the code that computes something is shown in full, in the order it runs. Left out are code that only draws figures (a comment marks each place where it was cut from a cell), the notebook's input form and the web page's interface, the scripts in [`tools/`](tools/) that build the Word report and the poster, and the scripts in `experiments/` other than `report_numbers.py`, which rerun the notebook, repeat its code, or are earlier versions and variants of its sections ([`experiments/README.md`](experiments/README.md) lists them).

![Workflow from raw records to prediction](figures/pipeline.png)

*Workflow. Steps 1–2 are in `01_build_dataset.ipynb`, steps 3–8 in `02_train_models.ipynb`. Gray: data preparation. Yellow: training and testing on experimental groups excluded from training.*

**Contents**

1. [Building the dataset](#1-building-the-dataset-01_build_datasetipynb): [1.1 Setup](#11-setup) · [1.2 Reading the raw files](#12-reading-the-raw-files) · [1.3 One row per weekly test](#13-one-row-per-weekly-test) · [1.4 Voltage-curve features](#14-voltage-curve-features)
2. [Training and evaluating the models](#2-training-and-evaluating-the-models-02_train_modelsipynb): [2.1 Setup](#21-setup) · [2.2 Data](#22-data) · [2.3 Sequences and folds](#23-sequences-and-folds) · [2.4 Model](#24-model) · [2.5 Training](#25-training) · [2.6 Random-forest baselines](#26-random-forest-baselines) · [2.7 Results](#27-results) · [2.8 How many weekly tests are needed](#28-how-many-weekly-tests-are-needed) · [2.9 Prediction intervals](#29-prediction-intervals) · [2.10 Same-condition benchmark](#210-same-condition-benchmark) · [2.11 Curve-fitting baseline](#211-curve-fitting-baseline) · [2.12 Which inputs the forest uses](#212-which-inputs-the-forest-uses) · [2.13 Voltage-curve features](#213-voltage-curve-features) · [2.14 Learning curve](#214-learning-curve) · [2.15 Attention weights](#215-attention-weights) · [2.16 Predicting RUL for a new cell](#216-predicting-rul-for-a-new-cell)
3. [The web predictor](#3-the-web-predictor-docs): [3.1 Exporting the models](#31-exporting-the-models-export_modelspy) · [3.2 The models in JavaScript](#32-the-models-in-javascript-rulmodeljs) · [3.3 Checking the port](#33-checking-the-port-check_portjs)
4. [Numbers quoted in the report](#4-numbers-quoted-in-the-report-experimentsreport_numberspy)

---

## 1. Building the dataset: `01_build_dataset.ipynb`

The raw data are the [ISU-ILCC Battery Aging Dataset](https://doi.org/10.25380/iastate.22582234), about 11 GB of JSON: for each of 251 cells, an RPT file with the reference performance test run every week and a cycling file with every charge and discharge. The notebook runs in Google Colab and reduces them to two small tables, saved to Drive and copied to `data/`: `rul_steps.csv`, one row per weekly test before the end of life, and `dqv_features.csv`, features of the discharge curve measured at each test. [`data/README.md`](data/README.md) defines every column and gives the citation.

### 1.1 Setup

The raw files, `RPT_json.zip`, `Cycling_json.zip` and `Valid_cells.csv`, are read from the top level of Google Drive. The two constants are used in every later step: the rated capacity, 0.250 Ah, and the end of life at 80% of it, 0.200 Ah.

```python
from google.colab import drive
drive.mount('/content/drive')

import os, re, glob, json, gc, zipfile
import numpy as np
import pandas as pd

ROOT = '/content/drive/MyDrive'
VALID_CELLS = f'{ROOT}/Valid_cells.csv'
OUTPUT = f'{ROOT}/rul_steps.csv'

RATED_AH = 0.250           # rated capacity
EOL_AH = 0.8 * RATED_AH    # end of life: 80% of rated capacity
```

### 1.2 Reading the raw files

- `json_paths` maps every cell name, such as `G13C4` (group 13, cell 4), to its JSON file. A ZIP file on Drive is first extracted to the Colab disk, which reads much faster than Drive.
- `load_json` decodes twice, because each file holds its JSON as one JSON string.
- `to_time` and `to_num` turn the record lists into pandas Series. Missing records are stored as `'[]'` and become NaT or NaN.
- `first_currents` measures two usage conditions from the first 30 cycles: the largest charge current and the median discharge current of each cycle, each then taken as a median over the cycles.

```python
def json_paths(name):
    # Cell name -> JSON path. A ZIP, if present, is extracted inside Colab (faster than reading from Drive).
    zip_path, out = f'{ROOT}/{name}.zip', f'/content/data/{name}'
    if not os.path.exists(out) and os.path.exists(zip_path):
        print(f'Extracting {name}.zip ...')
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out)
    for base in [out, f'{ROOT}/{name}']:
        paths = sorted(glob.glob(f'{base}/**/*.json', recursive=True))
        if paths:
            return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
    return {}

def load_json(path):
    with open(path) as f:
        return json.loads(json.load(f))   # decode twice

def to_time(values):
    clean = pd.Series([v if isinstance(v, str) and v != '[]' else None for v in values], dtype=object)
    return pd.to_datetime(clean, format='ISO8601', errors='coerce')

def to_num(values):
    return pd.Series([v if isinstance(v, (int, float)) else np.nan for v in values], dtype=float)

def first_currents(cyc, n_cycles=30):
    # (max charge current, median discharge current) over the first n_cycles cycles
    chg, dis = [], []
    for i_chg, i_dis in zip(cyc['QV_charge']['I'][:n_cycles], cyc['QV_discharge']['I'][:n_cycles]):
        if len(i_chg):
            chg.append(np.max(np.abs(i_chg)))
        if len(i_dis):
            dis.append(np.median(np.abs(i_dis)))
    return (np.median(chg) if chg else np.nan), (np.median(dis) if dis else np.nan)
```

### 1.3 One row per weekly test

`rul_rows` turns one cell's two files into its rows:

1. **Weekly tests.** The C/5 discharge capacity and the start time of each test; a test missing either is dropped.
2. **Cycles.** The discharged capacity and start time of every cycle, sorted by time. A missing capacity would be filled with the median of the cell's earlier cycles; among the cycles with a start time, none is missing. Cycles without a start time cannot be placed in time and are left out.
3. **EFC used before each test.** `np.searchsorted` counts the cycles that started before the test. Their summed discharged capacity divided by the 0.25 Ah rated capacity is the number of equivalent full cycles (EFC) used so far.
4. **End of life.** The first test below 0.200 Ah ends the record. The EFC at the 80% crossing is interpolated linearly between that test and the one before it. A cell that never gets there, or starts below it, gives no rows.
5. **Usage conditions.** The charge and discharge rates are the currents from `first_currents` divided by 0.25 A, in C. The depth of discharge (DoD) is the median discharged capacity of the first 10 cycles divided by the capacity at the first test.
6. **Rows.** One per test before the end of life, with the target `rul_efc` = EFC at the end of life − EFC used so far.

The loop then reads every cell listed in `Valid_cells.csv` that has both files, takes the group number from the cell name (the cells of a group share their usage conditions), counts the cycles with a missing capacity and those without a start time, and writes `rul_steps.csv`. Each cell's records are freed before the next cell is read.

```python
def rul_rows(rpt, cyc):
    # Weekly tests: capacity and start time (keep tests that have both)
    cap, t_rpt = to_num(rpt['capacity_discharge_C_5']), to_time(rpt['start_stop_time']['start'])
    n = min(len(cap), len(t_rpt))
    ok = (cap[:n].notna() & t_rpt[:n].notna()).values
    cap, t_rpt = cap[:n].values[ok], t_rpt[:n].values[ok]

    # Cycles: discharged capacity and discharge start time, sorted by time
    q_all, t_cyc = to_num(cyc['capacity_discharge']), to_time(cyc['time_series_discharge']['start'])
    n = min(len(q_all), len(t_cyc))
    # A missing capacity is filled with the median of the cell's earlier cycles only, so no later
    # information enters the EFC used so far (the counts printed below show none were missing).
    q = q_all[:n]
    q, t_cyc = q.fillna(q.expanding().median().shift(1)).fillna(q.dropna().iloc[:10].median()), t_cyc[:n]
    keep = t_cyc.notna().values
    q, t_cyc = q.values[keep], t_cyc.values[keep]
    order = np.argsort(t_cyc)
    q, t_cyc = q[order], t_cyc[order]

    n_before = np.searchsorted(t_cyc, t_rpt)                                 # cycles started before each test
    efc_before = np.concatenate([[0.0], np.cumsum(q)])[n_before] / RATED_AH  # EFC used before each test

    below = np.where(cap < EOL_AH)[0]
    if not len(q) or not len(below) or below[0] == 0:
        return []                                  # never reached end of life, or no usable record
    i = below[0]
    frac = (cap[i-1] - EOL_AH) / (cap[i-1] - cap[i])
    efc_total = efc_before[i-1] + frac * (efc_before[i] - efc_before[i-1])   # EFC at the 80% crossing

    i_chg, i_dis = first_currents(cyc)
    first_q = q_all.dropna().values[:10]
    conditions = {'c_chg': i_chg / RATED_AH, 'c_dis': i_dis / RATED_AH,
                  'dod': float(np.median(first_q) / cap[0])}
    return [{'step': k, 'capacity': float(cap[k]), 'efc_so_far': float(efc_before[k]),
             'rul_efc': float(efc_total - efc_before[k]), 'efc_total': float(efc_total), **conditions}
            for k in range(i)]                     # tests before the end of life

valid = pd.read_csv(VALID_CELLS, header=None, dtype=str).values.ravel()
valid = [v.strip() for v in valid if isinstance(v, str) and re.fullmatch(r'G\d+C\d+', v.strip())]
rpt_paths, cyc_paths = json_paths('RPT_json'), json_paths('Cycling_json')
todo = [c for c in valid if c in rpt_paths and c in cyc_paths]
print('Cells to read:', len(todo))

rows = []
n_filled = n_no_time = 0
for n_done, cell in enumerate(todo, 1):
    rpt, cyc = load_json(rpt_paths[cell]), load_json(cyc_paths[cell])
    q_raw, t_raw = to_num(cyc['capacity_discharge']), to_time(cyc['time_series_discharge']['start'])
    n = min(len(q_raw), len(t_raw))
    n_filled += int((q_raw[:n].isna() & t_raw[:n].notna()).sum())       # capacities rul_rows has to fill
    n_no_time += int(t_raw[:n].isna().sum())                             # cycles left out of the EFC count
    group = int(re.fullmatch(r'G(\d+)C(\d+)', cell).group(1))     # cells in a group share the same conditions
    rows += [{'cell': cell, 'group': group, **r} for r in rul_rows(rpt, cyc)]
    del rpt, cyc
    gc.collect()
    if n_done % 25 == 0:
        print(f'  {n_done}/{len(todo)} done')

print('Cycles with a missing capacity (filled):', n_filled, '| cycles without a start time (not counted):', n_no_time)
steps = pd.DataFrame(rows)
steps.to_csv(OUTPUT, index=False)
print('Saved', OUTPUT, '|', steps['cell'].nunique(), 'cells,', len(steps), 'rows')
```

### 1.4 Voltage-curve features

These are used only in section 2.13. For every test in `rul_steps.csv`, the C/5 discharge curve gives:

- **Q(V).** `q_of_v` converts the curve's capacity to Ah, with the unit that matches the test's C/5 capacity, keeps the part where the voltage keeps falling, and interpolates the discharged capacity at 400 voltages from 3.40 to 4.05 V, the window that every usable curve covers.
- **ΔQ(V) = Q<sub>k</sub>(V) − Q<sub>0</sub>(V)**, the change since the cell's first test, summarized by its mean, minimum and log variance (`dq_mean`, `dq_min`, `dq_logvar`), as in Severson et al. (2019).
- **dQ/dV.** From Q(V) smoothed over 9 points, the voltage and height of the largest peak (`ica_peak_v`, `ica_peak_h`).
- `curve_max_ah`, the capacity discharged down to 3.40 V, and `c2_ratio`, the C/2 capacity divided by the C/5 capacity of the same test.

`curve_key` and `field` find the curve and its voltage and capacity fields by name. The tests are numbered as in `rul_rows`, so `cell` and `step` match `rul_steps.csv`.

```python
import time

DQV_OUTPUT = f'{ROOT}/dqv_features.csv'
V_LO, V_HI = 3.40, 4.05                           # voltage window shared by all C/5 discharge curves (V)
V_GRID = np.linspace(V_LO, V_HI, 400)
UNIT_FACTORS = [1.0, 1e-3, 1 / 3600, 1 / 3.6e6]   # Q in Ah, mAh, A·s or mA·s -> Ah


def field(d, name):
    for k in d:                                   # case-insensitive lookup ('V', 'v', ...)
        if k.lower() == name:
            return d[k]
    return None


def curve_key(rpt):
    # The C/5 discharge curve: a dict of per-test V and Q lists, e.g. 'QV_discharge_C_5'
    keys = [k for k, v in rpt.items() if isinstance(v, dict) and 'discharge' in k.lower()
            and k.replace('/', '_').endswith('5') and field(v, 'v') is not None and field(v, 'q') is not None]
    return keys[0] if keys else None


def q_of_v(v, q, cap_ah):
    """Discharged capacity (Ah) on V_GRID from one C/5 discharge curve, or None if unusable."""
    n = min(len(v), len(q))
    v, q = np.asarray(v[:n], dtype=float), np.asarray(q[:n], dtype=float)
    ok = np.isfinite(v) & np.isfinite(q)
    v, q = v[ok], q[ok]
    if len(v) < 20:
        return None
    q = np.abs(q - q[0])                          # capacity discharged since the start of the discharge
    full = q.max()
    if not full > 0:
        return None
    f = min(UNIT_FACTORS, key=lambda u: abs(np.log(full * u / cap_ah)))   # unit that matches the C/5 capacity
    if not 0.7 < full * f / cap_ah < 1.3:
        return None
    q = q * f
    keep = v <= np.minimum.accumulate(v)          # monotone part: each point sets a new voltage minimum
    v, q = v[keep], q[keep]
    if v.min() > V_LO or v.max() < V_HI:
        return None
    order = np.argsort(v, kind='stable')
    return np.interp(V_GRID, v[order], q[order])


steps = pd.read_csv(OUTPUT)                       # rul_steps.csv from the cell above
need = steps.groupby('cell')['step'].apply(set).to_dict()
rpt_paths = json_paths('RPT_json')
cells = [c for c in need if c in rpt_paths]
print(f'Cells in rul_steps.csv: {len(need)} | RPT files found: {len(cells)}')

first = load_json(rpt_paths[cells[0]])
print('RPT keys of', cells[0], ':', list(first.keys()))
key = curve_key(first)
print('C/5 discharge curve key:', key, '| fields:', list(first[key].keys()) if key else None)
if key is None:
    raise SystemExit('No C/5 discharge curve found: check the RPT keys printed above.')
del first

COLS = ['c2_ratio', 'dq_mean', 'dq_min', 'dq_logvar', 'ica_peak_v', 'ica_peak_h', 'curve_max_ah']
rows, t0, no_curve, no_ref = [], time.time(), 0, 0
for n, cell in enumerate(cells):
    rpt = load_json(rpt_paths[cell])
    cap = to_num(rpt['capacity_discharge_C_5'])
    t_rpt = to_time(rpt['start_stop_time']['start'])
    c2_key = next((k for k in rpt if k.lower().startswith('capacity_discharge')
                   and k.replace('/', '_').endswith('2')), None)
    cap2 = to_num(rpt[c2_key]) if c2_key else None
    k = curve_key(rpt)
    vv, qq = (field(rpt[k], 'v'), field(rpt[k], 'q')) if k else ([], [])
    m = min(len(cap), len(t_rpt))
    valid = np.where((cap[:m].notna() & t_rpt[:m].notna()).values)[0]    # same tests as rul_rows()
    ref = None
    for step, i in enumerate(valid):
        if step not in need[cell]:
            continue
        row = {'cell': cell, 'step': step, **{c: np.nan for c in COLS}}
        if cap2 is not None and i < len(cap2) and np.isfinite(cap2.iloc[i]):
            row['c2_ratio'] = cap2.iloc[i] / cap.iloc[i]                    # rate capability: C/2 vs C/5
        curve = None
        try:
            if i < len(vv) and i < len(qq) and isinstance(vv[i], list) and isinstance(qq[i], list):
                curve = q_of_v(vv[i], qq[i], cap.iloc[i])
        except (TypeError, ValueError):
            curve = None
        if step == 0:
            ref = curve                                                      # ΔQ(V) is relative to the first test
        if curve is None:
            no_curve += 1
        else:
            row['curve_max_ah'] = float(curve.max())
            dqdv = -np.gradient(np.convolve(curve, np.ones(9) / 9, mode='same'), V_GRID)[8:-8]
            j = int(np.argmax(dqdv))
            row['ica_peak_v'], row['ica_peak_h'] = float(V_GRID[8:-8][j]), float(dqdv[j])
            if ref is not None:
                dq = curve - ref
                row.update(dq_mean=float(dq.mean()), dq_min=float(dq.min()),
                           dq_logvar=float(np.log10(dq.var() + 1e-12)) if step > 0 else np.nan)
            else:
                no_ref += 1
        rows.append(row)
    if n % 20 == 0 or n == len(cells) - 1:
        print(f'{n + 1}/{len(cells)} cells, {time.time() - t0:.0f} s')
    del rpt

dqv = pd.DataFrame(rows, columns=['cell', 'step'] + COLS)
dqv.to_csv(DQV_OUTPUT, index=False)
print(f'\nSaved {len(dqv)} rows for {dqv["cell"].nunique()} cells to {DQV_OUTPUT}')
print(f'Tests without a usable curve: {no_curve} | with a curve but no first-test reference: {no_ref}')

check = dqv.merge(steps[['cell', 'step', 'capacity']], on=['cell', 'step'])
print('Capacity down to 3.40 V / C/5 capacity:', (check['curve_max_ah'] / check['capacity']).describe().round(3).to_dict())
```

---

## 2. Training and evaluating the models: `02_train_models.ipynb`

Subsection 2.*N* is section *N* of the notebook. Four choices run through it:

- **Unseen conditions.** The five cross-validation folds split the 63 experimental groups, so every test fold holds 12–13 groups whose usage conditions never appear in training.
- **No look-ahead.** The LSTM reads the tests in order and the attention layer has a causal mask, so the prediction at test *k* uses only tests 1 to *k*.
- **Target.** The models predict log(RUL), with RUL floored at 10 EFC so that the last tests before the end of life do not dominate the loss.
- **Repeated runs.** Every deep model is trained with five random seeds. The tables give the mean error of the five runs and the error of their averaged prediction (the ensemble).

### 2.1 Setup

The notebook reads `data/rul_steps.csv`, or downloads it from this repository when it runs elsewhere, for example in Colab. Result tables and figures go to `figures/`.

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor

DATA_FILE = 'data/rul_steps.csv'
DATA_URL = 'https://raw.githubusercontent.com/junbo9/battery-rul-lstm-attention/main/data/rul_steps.csv'
EOL_AH = 0.200            # end of life: 80% of the 250 mAh rated capacity
N_SEEDS = 5               # random initializations per deep model
os.makedirs('figures', exist_ok=True)
```

### 2.2 Data

Keeps the rows with a positive RUL, sorted by cell and test, and adds three columns:

- `life_frac`, the share of the cell's life already used. Only the analyses use it, since a model cannot know it.
- `cap_lost`, the capacity lost since the cell's first test.
- `slope`, the capacity change per EFC over the last two tests (0 at the first two tests).

```python
steps = pd.read_csv(DATA_FILE if os.path.exists(DATA_FILE) else DATA_URL)
steps = steps.query('rul_efc > 0').sort_values(['cell', 'step']).reset_index(drop=True)

steps['life_frac'] = steps['efc_so_far'] / steps['efc_total']                         # share of life already used
steps['cap_lost'] = steps.groupby('cell')['capacity'].transform('first') - steps['capacity']
d_cap = steps.groupby('cell')['capacity'].diff(2)                                      # change over the last two tests
d_efc = steps.groupby('cell')['efc_so_far'].diff(2)
steps['slope'] = (d_cap / d_efc).fillna(0.0)                                           # capacity change per EFC, recent

print('Cells:', steps['cell'].nunique(), '| groups:', steps['group'].nunique(), '| weekly tests:', len(steps))
print('Tests per cell: median', int(steps.groupby('cell').size().median()), ', max', steps.groupby('cell').size().max())
steps.head()
```

### 2.3 Sequences and folds

Each cell becomes one sequence, padded to the longest (59 tests):

- `X` (245 cells × 59 tests × 7 inputs): capacity, EFC used so far, capacity lost, slope, and the three usage conditions.
- `RUL`, the true RUL in EFC, and `Y`, the training target log(max(RUL, 10)).
- `M`, the mask of real tests, and `row_index`, the row of `steps` behind each test, which maps predictions back to the table.

`GroupKFold(n_splits=5)` assigns whole experimental groups to folds and gives the same folds in every run.

```python
COND = ['c_chg', 'c_dis', 'dod']
FEATURES = ['capacity', 'efc_so_far', 'cap_lost', 'slope'] + COND
RUL_FLOOR = 10.0

cell_ids = steps['cell'].drop_duplicates().values
cell_group = steps.drop_duplicates('cell').set_index('cell')['group'].loc[cell_ids].values
T_MAX = steps.groupby('cell').size().max()

X = np.zeros((len(cell_ids), T_MAX, len(FEATURES)), dtype=np.float32)   # inputs
RUL = np.zeros((len(cell_ids), T_MAX), dtype=np.float32)                # true RUL in EFC
M = np.zeros((len(cell_ids), T_MAX), dtype=bool)                        # True where a real step exists
row_index = np.full((len(cell_ids), T_MAX), -1)                         # row of `steps` for each step
for i, cell in enumerate(cell_ids):
    df = steps[steps['cell'] == cell]
    t = len(df)
    X[i, :t], RUL[i, :t], M[i, :t], row_index[i, :t] = df[FEATURES].values, df['rul_efc'].values, True, df.index.values
Y = np.log(np.maximum(RUL, RUL_FLOOR))                                  # training target

cv = GroupKFold(n_splits=5)
FOLDS = list(cv.split(cell_ids, groups=cell_group))                     # folds never split an experimental group
print('Input tensor:', X.shape, '(cells, steps, features)')
```

### 2.4 Model

`RULNet`:

- **LSTM** with 32 hidden units reads the sequence. Its state at test *k* depends only on tests up to *k*.
- **Attention** (optional): one-head self-attention over the LSTM states. `future` masks every later test and `key_padding_mask` masks the padding, so each test attends only to itself and the tests before it. Its output, a summary of the history, is joined to the current state (32 + 32 values).
- **Head**: Linear(64 → 32), then Swish (`nn.SiLU`, x · sigmoid(x)) or ReLU, then Linear(32 → 1), which gives log(RUL) at every test.

With `return_weights=True` the forward pass also returns the attention weights (section 2.15).

```python
class RULNet(nn.Module):
    def __init__(self, n_features, hidden=32, attention=True, activation='swish'):
        super().__init__()
        act = nn.SiLU() if activation == 'swish' else nn.ReLU()            # nn.SiLU is Swish
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.attention = nn.MultiheadAttention(hidden, num_heads=1, batch_first=True) if attention else None
        self.head = nn.Sequential(nn.Linear(hidden * (2 if attention else 1), 32), act, nn.Linear(32, 1))

    def forward(self, x, padding, return_weights=False):
        states, _ = self.lstm(x)                                           # (cells, steps, hidden)
        weights = None
        if self.attention is not None:
            t = x.shape[1]
            future = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            context, weights = self.attention(states, states, states, attn_mask=future, key_padding_mask=padding)
            states = torch.cat([states, context], dim=-1)                  # current state + attended history
        out = self.head(states).squeeze(-1)                                # log(RUL) at every step
        return (out, weights) if return_weights else out

# (plot of Swish and ReLU omitted: figures/swish_vs_relu.png)
print(RULNet(len(FEATURES)))
```

### 2.5 Training

`train_fold` trains one model on the training cells of a fold and predicts its test cells:

- **Early stopping.** 20% of the training groups, drawn with the seed, are held out for validation, and the model is fitted on the rest. Every 2 epochs it is checked on the held-out groups; the weights with the lowest validation MAE (in EFC) are kept, and training stops after 20 epochs without improvement, or at 120.
- **Scaling.** The inputs are standardized with the mean and standard deviation of the fitting cells' real tests. `scale` is returned with the model, so new data are scaled the same way.
- **Optimization.** Adam (learning rate 3 × 10⁻³, weight decay 10⁻⁴) on mini-batches of 32 cells. The loss is the mean squared error of log(RUL) over real tests only. The output bias starts at the mean target.
- `inputs` lets section 2.13 train the same model on a different input array.

`cross_validate` runs one seed over the five folds and returns a prediction for every real test, with the first fold's model. The loop trains the three deep models, LSTM + Swish (no attention), LSTM + attention + ReLU and LSTM + attention + Swish, with five seeds each. `true_rul`, `step_rows` and `life_frac` list the true RUL, the table row and the share of life used in the same order as the predictions, for all later analyses.

```python
BATCH, LR, MAX_EPOCHS, PATIENCE, CHECK_EVERY = 32, 3e-3, 120, 20, 2

def train_fold(train, test, attention, activation, seed, inputs=None):
    Xa = X if inputs is None else inputs                                  # other inputs: section 13
    torch.manual_seed(seed)
    groups = np.unique(cell_group[train])
    np.random.RandomState(seed).shuffle(groups)
    held_out = np.isin(cell_group[train], groups[:len(groups) // 5])      # validation groups for early stopping
    val, fit = train[held_out], train[~held_out]

    mean = Xa[fit][M[fit]].mean(axis=0)
    std = Xa[fit][M[fit]].std(axis=0) + 1e-8
    scale = lambda a: torch.tensor((a - mean) / std)
    x, y, m = scale(Xa[fit]), torch.tensor(Y[fit]), torch.tensor(M[fit])
    x_val, pad_val = scale(Xa[val]), torch.tensor(~M[val])

    model = RULNet(Xa.shape[2], attention=attention, activation=activation)
    with torch.no_grad():
        model.head[-1].bias.fill_(float(Y[fit][M[fit]].mean()))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_error, best_epoch, best_state, history = np.inf, 0, None, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH):
            b = order[start:start + BATCH]
            optimizer.zero_grad()
            loss = ((model(x[b], ~m[b]) - y[b])[m[b]] ** 2).mean()         # padded steps are excluded
            loss.backward()
            optimizer.step()
        if epoch % CHECK_EVERY == 0:
            model.eval()
            with torch.no_grad():
                pred_val = np.exp(model(x_val, pad_val).numpy())
            error = np.abs(pred_val - RUL[val])[M[val]].mean()             # validation MAE in EFC
            history.append((epoch, error))
            if error < best_error:
                best_error, best_epoch = error, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_test = np.exp(model(scale(Xa[test]), torch.tensor(~M[test])).numpy())
    return pred_test, {'model': model, 'scale': scale, 'history': history, 'best_epoch': best_epoch, 'test': test}

def cross_validate(attention, activation, seed):
    pred, first_fold = np.zeros_like(RUL), None
    for train, test in FOLDS:
        pred[test], info = train_fold(train, test, attention, activation, seed)
        first_fold = first_fold or info
    return pred[M], first_fold                         # predictions for every real step, in EFC

DEEP_MODELS = {
    'LSTM + Swish':             dict(attention=False, activation='swish'),
    'LSTM + attention + ReLU':  dict(attention=True,  activation='relu'),
    'LSTM + attention + Swish': dict(attention=True,  activation='swish'),
}
deep_pred, deep_info = {}, {}
for name, options in DEEP_MODELS.items():
    runs = [cross_validate(seed=s, **options) for s in range(N_SEEDS)]
    deep_pred[name] = [p for p, _ in runs]
    deep_info[name] = runs[0][1]
    print(name, 'done')

true_rul = RUL[M]
step_rows = row_index[M]
life_frac = steps['life_frac'].values[step_rows]
```

### 2.6 Random-forest baselines

Two forests (300 trees, `min_samples_leaf=2`) on the same folds:

- **Conditions only.** Fitted on one row per cell, it predicts the log total life from the three usage conditions. The RUL is the predicted total life minus the EFC used, at least 1 EFC. It never sees the cell's capacity.
- **Fade features.** Fitted on every test, it predicts log(RUL) from the same seven inputs as the deep models, one test at a time, with no memory of earlier tests.

The last line puts the predictions in the order of the deep-model predictions.

```python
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

rf_cond, rf_fade = rf_cond[step_rows], rf_fade[step_rows]      # same order as the deep-model predictions
```

### 2.7 Results

`errors` computes the MAE, the RMSE, the median relative error and the cell-averaged MAE (the mean over cells of each cell's MAE, so that every cell counts equally however many tests it has). For each deep model the table gives the mean of the five runs, the standard deviation of their MAE, and the errors of the ensemble. It is saved as `results.csv`.

```python
def errors(pred):
    err = np.abs(pred - true_rul)
    return {'MAE (EFC)': err.mean(), 'RMSE (EFC)': np.sqrt((err ** 2).mean()),
            'Median error (%)': 100 * np.median(err / true_rul),
            'Cell-avg MAE (EFC)': pd.Series(err).groupby(steps['cell'].values[step_rows]).mean().mean()}

rows = [{'model': 'Random forest, conditions only', **errors(rf_cond)},
        {'model': 'Random forest, fade features', **errors(rf_fade)}]
ensemble = {}
for name, preds in deep_pred.items():
    per_seed = pd.DataFrame([errors(p) for p in preds])
    ensemble[name] = np.mean(preds, axis=0)
    rows.append({'model': name, **per_seed.mean().to_dict(), 'MAE std': per_seed['MAE (EFC)'].std(),
                 'Ensemble MAE (EFC)': errors(ensemble[name])['MAE (EFC)'],
                 'Ensemble cell-avg MAE (EFC)': errors(ensemble[name])['Cell-avg MAE (EFC)']})
results = pd.DataFrame(rows).round(1)
results.to_csv('figures/results.csv', index=False)
results
```

The usage conditions are measured from a cell's first 30 cycles, so a model that had to measure them on the cell itself could only predict the tests that follow those cycles. This cell repeats the MAE on those tests. The number of cycles before each test is estimated from the EFC used and the discharge of the first cycles; later cycles discharge less, so the estimate is a lower bound.

```python
RATED_AH = 0.25
# Cycles before each test, estimated from the EFC used and the discharge of the first cycles.
# Later cycles discharge less, so this is a lower bound on the true count.
first_cycle_ah = steps['dod'] * steps.groupby('cell')['capacity'].transform('first')
cycles_before = (steps['efc_so_far'] * RATED_AH / first_cycle_ah).values[step_rows]
after_30 = cycles_before >= 30
print(f'{after_30.sum()} of {len(after_30)} tests follow at least 30 cycles')

for name, pred in {'RF, conditions only': rf_cond, 'RF, fade features': rf_fade, **deep_pred}.items():
    pred = np.asarray(pred)
    if pred.ndim == 2:                                            # deep models: five runs
        mae = np.mean([np.abs(run - true_rul)[after_30].mean() for run in pred])
        ens = np.abs(pred.mean(axis=0) - true_rul)[after_30].mean()
        print(f'{name:28s} MAE {mae:6.1f} EFC   ensemble {ens:6.1f} EFC')
    else:
        print(f'{name:28s} MAE {np.abs(pred - true_rul)[after_30].mean():6.1f} EFC')
```

Next, the error by stage of life. `which` puts every test in one of five bins of the share of life used, and every later table by stage reuses it. The **same-condition benchmark** predicts each cell's RUL from the mean life of the other cells of its group, minus the EFC used. A deployed model cannot know this, so it is only a reference point; it is NaN for the one group with a single cell.

```python
compared = {'RF, conditions only': rf_cond, 'RF, fade features': rf_fade, **ensemble}
bins = np.linspace(0, 1, 6)
centers = (bins[:-1] + bins[1:]) / 2
which = np.clip(np.digitize(life_frac, bins) - 1, 0, len(centers) - 1)

# Same-condition benchmark: the mean life of the other cells of the held-out group, information that no deployed
# model has (section 10).
cells_tab = steps.drop_duplicates('cell').set_index('cell')
g_sum = cells_tab.groupby('group')['efc_total'].transform('sum')
g_n = cells_tab.groupby('group')['efc_total'].transform('count')
sibling_life = ((g_sum - cells_tab['efc_total']) / (g_n - 1)).where(g_n > 1)
benchmark = np.maximum(sibling_life.loc[steps['cell'].values[step_rows]].values - steps['efc_so_far'].values[step_rows], 1.0)
compared['Benchmark: mean life of other cells in the group'] = benchmark   # NaN for the one group with a single cell

by_stage = pd.DataFrame({name: [np.nanmean(np.abs(pred - true_rul)[which == b]) for b in range(len(centers))]
                         for name, pred in compared.items()},
                        index=[f'{int(lo * 100)}-{int(hi * 100)}%' for lo, hi in zip(bins[:-1], bins[1:])])
by_stage.index.name = 'Share of life used'
by_stage.round(0).to_csv('figures/error_by_stage.csv')

# (plot omitted: figures/error_over_life.png)
by_stage.round(0)
```

`best`, the ensemble of the LSTM + attention + Swish, is used by the later sections.

```python
best = ensemble['LSTM + attention + Swish']
# (plot omitted: figures/predicted_vs_true.png)
```

### 2.8 How many weekly tests are needed

To compare cells with different lifetimes, the error is expressed as a share of each cell's total life. The table gives its median after 1 to 12 tests for three models, with the number of cells still alive at each point, since short-lived cells drop out. The loop prints from how many tests on the LSTM's median error stays at or below 20%, 15% and 10% of total life.

```python
total_life = steps['efc_total'].values[step_rows]
n_tests = steps['step'].values[step_rows] + 1                    # tests seen so far, including the first one
relative = {name: np.abs(pred - true_rul) / total_life * 100 for name, pred in
            {'RF, conditions only': rf_cond, 'RF, fade features': rf_fade, 'LSTM + attention + Swish': best}.items()}

MAX_TESTS = 12
by_tests = pd.DataFrame({name: [np.median(err[n_tests == k]) for k in range(1, MAX_TESTS + 1)] for name, err in relative.items()},
                        index=pd.Index(range(1, MAX_TESTS + 1), name='Weekly tests observed'))
by_tests.insert(0, 'Cells still alive', [(n_tests == k).sum() for k in range(1, MAX_TESTS + 1)])
by_tests.round(1).to_csv('figures/error_by_tests.csv')

# Smallest number of tests from which the deep model stays under each error level
lstm = by_tests['LSTM + attention + Swish'].values
for level in [20, 15, 10]:
    ok = [k for k in range(1, MAX_TESTS + 1) if (lstm[k - 1:] <= level).all()]
    print(f'Median error stays at or below {level}% of total life from', f'{ok[0]} tests' if ok else f'more than {MAX_TESTS} tests')

# (plot omitted: figures/error_by_tests.png)
by_tests.round(1)
```

### 2.9 Prediction intervals

`QuantileRULNet` is `RULNet` with three outputs: the 10th, 50th and 90th percentiles of log(RUL). It is trained with the pinball loss, under which an under-prediction of the 90th percentile costs nine times more than an over-prediction. `train_quantile_fold` follows `train_fold`, with early stopping on the validation pinball loss and the three output biases starting at the target's percentiles. Sorting the outputs keeps the percentiles from crossing. Five runs over the five folds are averaged, in EFC, into `q_low`, `q_mid` and `q_high`.

```python
QUANTILES = [0.1, 0.5, 0.9]                        # lower bound, median, upper bound


class QuantileRULNet(RULNet):
    # Same network as RULNet, but the last layer outputs three values per step:
    # the 10th, 50th and 90th percentile of log(RUL).
    def __init__(self, n_features, **kwargs):
        super().__init__(n_features, **kwargs)
        self.head[-1] = nn.Linear(32, len(QUANTILES))

    def forward(self, x, padding):
        states, _ = self.lstm(x)
        if self.attention is not None:
            t = x.shape[1]
            future = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            context, _ = self.attention(states, states, states, attn_mask=future, key_padding_mask=padding)
            states = torch.cat([states, context], dim=-1)
        return self.head(states)                     # (cells, steps, 3)


def pinball_loss(pred, target):
    # Quantile (pinball) loss: under-predicting the 90th percentile costs 9 times more than over-predicting it
    q = torch.tensor(QUANTILES)
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


def train_quantile_fold(train, test, seed):
    torch.manual_seed(seed)
    groups = np.unique(cell_group[train])
    np.random.RandomState(seed).shuffle(groups)
    held_out = np.isin(cell_group[train], groups[:len(groups) // 5])
    val, fit = train[held_out], train[~held_out]

    mean = X[fit][M[fit]].mean(axis=0)
    std = X[fit][M[fit]].std(axis=0) + 1e-8
    scale = lambda a: torch.tensor((a - mean) / std)
    x, y, m = scale(X[fit]), torch.tensor(Y[fit]), torch.tensor(M[fit])
    x_val, y_val, m_val = scale(X[val]), torch.tensor(Y[val]), torch.tensor(M[val])

    model = QuantileRULNet(len(FEATURES), attention=True, activation='swish')
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.tensor(np.quantile(Y[fit][M[fit]], QUANTILES), dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_loss, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH):
            b = order[start:start + BATCH]
            optimizer.zero_grad()
            loss = pinball_loss(model(x[b], ~m[b])[m[b]], y[b][m[b]])
            loss.backward()
            optimizer.step()
        if epoch % CHECK_EVERY == 0:
            model.eval()
            with torch.no_grad():
                val_loss = pinball_loss(model(x_val, ~m_val)[m_val], y_val[m_val]).item()
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(scale(X[test]), torch.tensor(~M[test])).numpy()
    return np.sort(pred, axis=-1), {'model': model, 'scale': scale}   # sorting stops the quantiles from crossing


quantile_runs = []
for seed in range(N_SEEDS):
    pred = np.zeros(RUL.shape + (len(QUANTILES),), dtype=np.float32)
    for train, test in FOLDS:
        pred[test], _ = train_quantile_fold(train, test, seed)
    quantile_runs.append(np.exp(pred[M]))                           # (steps, 3) in EFC
q_low, q_mid, q_high = np.mean(quantile_runs, axis=0).T             # average the five runs
print('Quantile model done')
```

Four ranges are compared by their coverage, the share of held-out tests whose true RUL falls inside, and their median width, overall and by stage of life:

- **Spread of five runs**: the lowest and highest of the five LSTM + attention + Swish predictions.
- **Quantile LSTM**: the 10–90% range above.
- **Split-conformal quantile LSTM.** Inside each fold, 20% of the training groups are set aside for calibration, and five quantile LSTMs are trained on the remaining groups, which also supply their early-stopping groups; their log percentiles are averaged. On the calibration tests the score is how far the true log(RUL) falls outside the raw range (negative inside). `conformal_offset` takes the ⌈(n + 1)(1 − α)⌉/n quantile of the scores with α = 0.2, separately for each fifth of the predicted share of life used (`predicted_stage`; all scores are used when a fifth has fewer than 30). The range is widened by this offset in log space. The test fold is used only for the evaluation.
- **Quantile LSTM on 80% of training groups**: the same range before widening, which separates the effect of the smaller training set from that of the calibration.

The cell also prints the MAE of the median prediction and the coverage per group, and saves `interval_coverage.csv`.

```python
runs = np.array(deep_pred['LSTM + attention + Swish'])            # (five runs, steps)

fold_of_cell = np.zeros(len(cell_ids), dtype=int)                 # outer fold of every cell and every test
for f, (_, test) in enumerate(FOLDS):
    fold_of_cell[test] = f
fold_of_step = np.repeat(fold_of_cell[:, None], M.shape[1], axis=1)[M]

def conformal_offset(s, alpha=0.2):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method='higher')

def predicted_stage(cells, log_mid):                               # predicted share of life used, in fifths
    used = X[cells][..., FEATURES.index('efc_so_far')]
    return np.clip((used / (used + np.exp(log_mid)) * 5).astype(int), 0, 4)

# Split-conformal calibration nested inside each fold: calibration groups never train the model or stop it early
r_low, r_high, c_low, c_high = (np.zeros_like(RUL) for _ in range(4))
for f, (train, test) in enumerate(FOLDS):
    groups = np.unique(cell_group[train])
    cal_groups = np.random.RandomState(100 + f).choice(groups, size=len(groups) // 5, replace=False)
    cal, fit = train[np.isin(cell_group[train], cal_groups)], train[~np.isin(cell_group[train], cal_groups)]
    preds = [train_quantile_fold(fit, np.concatenate([cal, test]), seed)[0] for seed in range(N_SEEDS)]
    pred = np.mean(preds, axis=0)                                   # average of the five runs' log-quantiles
    p_cal, p_test = pred[:len(cal)], pred[len(cal):]
    y_c = Y[cal][M[cal]]
    score = np.maximum(p_cal[..., 0][M[cal]] - y_c, y_c - p_cal[..., 2][M[cal]])   # > 0: outside the raw interval
    stage_c = predicted_stage(cal, p_cal[..., 1])[M[cal]]
    stage_t = predicted_stage(test, p_test[..., 1])
    off = np.zeros(p_test.shape[:2])
    for b in range(5):
        off[stage_t == b] = conformal_offset(score[stage_c == b] if (stage_c == b).sum() >= 30 else score)
    r_low[test], r_high[test] = np.exp(p_test[..., 0]), np.exp(p_test[..., 2])
    c_low[test], c_high[test] = np.exp(p_test[..., 0] - off), np.exp(p_test[..., 2] + off)

intervals = {'Spread of five runs': (runs.min(axis=0), runs.max(axis=0)),
             'Quantile LSTM, 10-90%': (q_low, q_high),
             'Quantile LSTM on 80% of training groups': (r_low[M], r_high[M]),
             'Split-conformal quantile LSTM': (c_low[M], c_high[M])}
stage_labels = [f'{int(lo * 100)}-{int(hi * 100)}%' for lo, hi in zip(bins[:-1], bins[1:])]

rows = []
for name, (lo, hi) in intervals.items():
    inside = (true_rul >= lo) & (true_rul <= hi)
    width = hi - lo
    groups = [('All', np.ones(len(inside), dtype=bool))] + [(label, which == b) for b, label in enumerate(stage_labels)]
    for label, sel in groups:
        rows.append({'Interval': name, 'Share of life used': label,
                     'Coverage (%)': 100 * inside[sel].mean(), 'Median width (EFC)': np.median(width[sel])})
coverage = pd.DataFrame(rows).round(1)
coverage.to_csv('figures/interval_coverage.csv', index=False)
print('MAE of the quantile median:', round(np.abs(q_mid - true_rul).mean(), 1), 'EFC')
inside_c = (true_rul >= c_low[M]) & (true_rul <= c_high[M])
per_group = pd.Series(inside_c).groupby(steps['group'].values[step_rows]).mean()
print(f'Split-conformal coverage per group: median {100 * per_group.median():.0f}%, '
      f'below 50% in {(per_group < 0.5).sum()} of {len(per_group)} groups')
coverage.pivot(index='Share of life used', columns='Interval',
               values=['Coverage (%)', 'Median width (EFC)']).loc[['All'] + stage_labels]
```

### 2.10 Same-condition benchmark

The first part compares the three main models with the same-condition benchmark of section 2.7 on the tests whose group has another cell, overall and by stage of life (`error_sources.csv`).

The second part asks whether held-out groups unlike the training data are predicted worse. For each group it records whether any of its conditions lies outside the range of its fold's training groups, and its distance to the nearest training group in the standardized condition space. It then correlates the distance with the group's median relative error (error / total life) by Spearman's rank correlation and compares the groups inside and outside the range (`error_by_group.csv`). The last table gives the MAE by depth-of-discharge band.

```python
from scipy.stats import spearmanr

ok = ~np.isnan(benchmark)
err = {name: np.abs(compared[name] - true_rul) for name in
       ['RF, conditions only', 'RF, fade features', 'LSTM + attention + Swish', 'Benchmark: mean life of other cells in the group']}
sources = pd.DataFrame({name: [e[ok].mean()] + [e[ok & (which == b)].mean() for b in range(5)] for name, e in err.items()},
                       index=['All'] + stage_labels).T.round(1)
sources.to_csv('figures/error_sources.csv')
print(f'MAE (EFC) on the {ok.sum()} tests whose group has another cell:')
display(sources)

s_group = steps['group'].values[step_rows]
total_life = steps['efc_total'].values[step_rows]
cond_g = steps[steps['step'] == 0].groupby('group')[COND].mean()
z = (cond_g - cond_g.mean()) / cond_g.std()                      # standardized condition space
models3 = ['RF, conditions only', 'RF, fade features', 'LSTM + attention + Swish']
rows = []
for g in cond_g.index:
    f = fold_of_step[s_group == g][0]
    train_groups = np.unique(s_group[fold_of_step != f])
    lo_tr, hi_tr = cond_g.loc[train_groups].min(), cond_g.loc[train_groups].max()
    sel = s_group == g
    rows.append({'group': g,
                 'outside training range': bool(((cond_g.loc[g] < lo_tr - 1e-9) | (cond_g.loc[g] > hi_tr + 1e-9)).any()),
                 'distance': np.sqrt(((z.loc[train_groups] - z.loc[g]) ** 2).sum(axis=1)).min(),
                 **{name: 100 * np.median(err[name][sel] / total_life[sel]) for name in models3}})
by_group = pd.DataFrame(rows)
by_group.round(3).to_csv('figures/error_by_group.csv', index=False)
print(by_group['outside training range'].sum(), 'of', len(by_group),
      'held-out groups lie outside the training range in at least one condition')
for name in models3:
    rho, p = spearmanr(by_group['distance'], by_group[name])
    print(f'{name:26s} relative error vs distance to the nearest training condition: rho = {rho:+.2f}, p = {p:.2f}')
display(by_group.groupby('outside training range')[models3].mean().round(1))

dod_bin = pd.cut(steps['dod'].values[step_rows], [0, 0.4, 0.8, 1.01], labels=['DoD <= 40%', '40-80%', '> 80%'])
pd.DataFrame({name: err[name] for name in models3}).groupby(dod_bin, observed=True).mean().round(1)
```

### 2.11 Curve-fitting baseline

A baseline with no training: from the second test on, a straight line through the last two tests is extended to 0.200 Ah. At the first test, and where the capacity is not falling, the conditions-only forest's prediction is used instead. The line's predictions are kept between 1 EFC and the largest RUL in the training folds (`extrapolation_baseline.csv`).

```python
S_ = steps.loc[step_rows].reset_index(drop=True)
extrap = np.full(len(S_), np.nan)
for cell, df in S_.groupby('cell'):
    cap, efc = df['capacity'].values, df['efc_so_far'].values
    for j, idx in enumerate(df.index.values[1:], start=1):
        slope = (cap[j] - cap[j - 1]) / (efc[j] - efc[j - 1]) if efc[j] > efc[j - 1] else 0.0
        if slope < 0:
            extrap[idx] = (cap[j] - EOL_AH) / -slope                # straight line through the last two tests
limit = np.array([true_rul[fold_of_step != f].max() for f in fold_of_step])
extrap = np.where(np.isnan(extrap), rf_cond, np.clip(extrap, 1.0, limit))

baseline = {'RF, conditions only': rf_cond, 'RF, fade features': rf_fade, 'LSTM + attention + Swish': best,
            'Line through the last two tests': extrap}
table = pd.DataFrame({name: [np.abs(p - true_rul).mean()] + [np.abs(p - true_rul)[which == b].mean() for b in range(5)]
                      for name, p in baseline.items()}, index=['All'] + stage_labels).T.round(1)
table.to_csv('figures/extrapolation_baseline.csv')
table
```

### 2.12 Which inputs the forest uses

`rf_with` fits the fade-feature forest with a chosen list of inputs. Adding the inputs to the usage conditions step by step shows where the forest's advantage over the conditions-only model comes from: first the EFC used, then the current capacity, then the capacity lost or the slope separately, and finally all seven inputs (`rf_ablation.csv`).

```python
def rf_with(features):
    pred = np.zeros(len(steps))
    for train, test in FOLDS:
        tr = steps['cell'].isin(set(cell_ids[train])).values
        te = steps['cell'].isin(set(cell_ids[test])).values
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
        rf.fit(steps.loc[tr, features].values, np.log(steps.loc[tr, 'rul_efc'].values))
        pred[te] = np.exp(rf.predict(steps.loc[te, features].values))
    return pred[step_rows]

ablation = {'Conditions only (total life)': rf_cond,
            'Conditions + EFC used': rf_with(['efc_so_far'] + COND),
            'Conditions + capacity + EFC used': rf_with(['capacity', 'efc_so_far'] + COND),
            '  + capacity lost': rf_with(['capacity', 'efc_so_far', 'cap_lost'] + COND),
            '  + fade slope': rf_with(['capacity', 'efc_so_far', 'slope'] + COND),
            'All seven inputs': rf_with(FEATURES)}
cell_of = steps['cell'].values[step_rows]
abl = pd.DataFrame({name: [np.abs(p - true_rul).mean(), pd.Series(np.abs(p - true_rul)).groupby(cell_of).mean().mean()]
                          + [np.abs(p - true_rul)[which == b].mean() for b in range(5)] for name, p in ablation.items()},
                   index=['MAE', 'Cell-avg MAE'] + stage_labels).T.round(1)
abl.to_csv('figures/rf_ablation.csv')
abl
```

### 2.13 Voltage-curve features

Reads `data/dqv_features.csv` (section 1.4) and adds the features to the table. At the first test `dq_logvar` is set to −7, below every measured value, since nothing has changed yet; a test without a usable curve keeps the previous test's values. The table then shows whether each feature separates cells early in life: its Spearman correlation with the log total life at tests 2–4, across all cells and within groups (after subtracting each group's mean, in groups with at least two cells at that test). It is saved as `curve_within_group.csv`.

```python
DQV_FILE = 'data/dqv_features.csv'
dqv = pd.read_csv(DQV_FILE if os.path.exists(DQV_FILE) else DATA_URL.replace('rul_steps', 'dqv_features'))
DQ = ['dq_mean', 'dq_min', 'dq_logvar']                                   # ΔQ(V) summaries
CURVE = DQ + ['c2_ratio', 'ica_peak_v', 'ica_peak_h', 'curve_max_ah']     # all curve features
curve_df = steps[['cell', 'step']].merge(dqv, on=['cell', 'step'], how='left')
curve_df['dq_logvar'] = curve_df['dq_logvar'].where(curve_df['step'] > 0, -7.0)   # first test: no change yet (below all measured values)
curve_df[CURVE] = curve_df.groupby('cell')[CURVE].ffill()                  # one test without a usable curve keeps the previous values
steps[CURVE] = curve_df[CURVE].values

early_tests = steps[steps['step'].isin([1, 2, 3])].assign(log_life=lambda d: np.log(d['efc_total']))
corr_rows = []
for s, d in early_tests.groupby('step'):
    d = d[d.groupby('group')['cell'].transform('count') >= 2]                # groups with at least two cells at this test
    for f in ['capacity', 'cap_lost'] + CURVE:
        corr_rows.append({'Input': f, 'Test': s + 1,
                          'All cells': spearmanr(d[f], d['log_life'])[0],
                          'Within groups': spearmanr(d[f] - d.groupby('group')[f].transform('mean'),
                                                     d['log_life'] - d.groupby('group')['log_life'].transform('mean'))[0]})
curve_corr = pd.DataFrame(corr_rows).pivot(index='Input', columns='Test', values=['All cells', 'Within groups']).round(2)
curve_corr.to_csv('figures/curve_within_group.csv')
curve_corr
```

The fade-feature forest is then refit with the three ΔQ(V) summaries and with all curve features, and the LSTM + attention + Swish is retrained, with five seeds, on the ΔQ(V) summaries as three more inputs (`X_dq`, passed through `inputs`). The table is saved as `curve_features.csv`. Last, a bootstrap over the 63 groups (2,000 resamples) of the paired difference in absolute error between the forest with and without ΔQ(V) gives a 95% interval, overall, in the first 20% of life and at 20–60%, and the loop counts the groups in which ΔQ(V) helped.

```python
curve_preds = {'RF, seven inputs': ablation['All seven inputs'],
               'RF + ΔQ': rf_with(FEATURES + DQ),
               'RF + all curve features': rf_with(FEATURES + CURVE)}

X_dq = np.zeros((len(cell_ids), T_MAX, len(FEATURES + DQ)), dtype=np.float32)
for i, cell in enumerate(cell_ids):
    df = steps[steps['cell'] == cell]
    X_dq[i, :len(df)] = df[FEATURES + DQ].values
dq_runs = []
for seed in range(N_SEEDS):
    p_dq = np.zeros_like(RUL)
    for train, test in FOLDS:
        p_dq[test], _ = train_fold(train, test, attention=True, activation='swish', seed=seed, inputs=X_dq)
    dq_runs.append(p_dq[M])
print('LSTM + attention + Swish + ΔQ, MAE of each run:', [round(float(np.abs(p - true_rul).mean()), 1) for p in dq_runs])

def stage_mae(pred):
    e = np.abs(pred - true_rul)
    return [e.mean(), pd.Series(e).groupby(cell_of).mean().mean()] + [e[which == b].mean() for b in range(5)]

lstm_base = np.array(deep_pred['LSTM + attention + Swish'])
curve_tab = {name: stage_mae(p) for name, p in curve_preds.items()}
curve_tab['LSTM + att. + Swish (mean of 5 runs)'] = np.mean([stage_mae(p) for p in lstm_base], axis=0)
curve_tab['LSTM + att. + Swish + ΔQ (mean of 5 runs)'] = np.mean([stage_mae(p) for p in dq_runs], axis=0)
curve_tab['LSTM + att. + Swish (ensemble)'] = stage_mae(lstm_base.mean(axis=0))
curve_tab['LSTM + att. + Swish + ΔQ (ensemble)'] = stage_mae(np.mean(dq_runs, axis=0))
curve_tab = pd.DataFrame(curve_tab, index=['MAE', 'Cell-avg MAE'] + stage_labels).T.round(1)
curve_tab.to_csv('figures/curve_features.csv')

# Is the forest's gain from ΔQ consistent across experimental groups? Bootstrap over the 63 groups.
group_of = steps['group'].values[step_rows]
delta = np.abs(curve_preds['RF + ΔQ'] - true_rul) - np.abs(curve_preds['RF, seven inputs'] - true_rul)
rows_of_group = {g: np.where(group_of == g)[0] for g in np.unique(group_of)}
names = np.array(list(rows_of_group))
rng = np.random.default_rng(0)
for label, mask in [('All tests', np.ones(len(delta), bool)), ('First 20% of life', which == 0),
                    ('20-60% of life', (which == 1) | (which == 2))]:
    boot = []
    for _ in range(2000):
        pick = np.concatenate([rows_of_group[g] for g in rng.choice(names, len(names))])
        boot.append(delta[pick[mask[pick]]].mean())
    better = (pd.Series(delta[mask]).groupby(group_of[mask]).mean() < 0).sum()
    print(f'RF + ΔQ vs. seven inputs, {label}: {delta[mask].mean():+.1f} EFC '
          f'(95% interval {np.percentile(boot, 2.5):+.1f} to {np.percentile(boot, 97.5):+.1f}; {better} of 63 groups better)')
curve_tab
```

### 2.14 Learning curve

For 20%, 40%, 60%, 80% and 100% of each fold's training groups (at least four), drawn five times, the LSTM + attention + Swish and the fade-feature forest are retrained on the subset and tested on the whole held-out fold. `train_fold` still holds out 20% of the subset's groups for early stopping. If the size of the dataset held the LSTM back, its error would fall faster than the forest's as groups are added (`learning_curve.csv`).

```python
def rf_fade_on(train, test):
    tr = steps['cell'].isin(set(cell_ids[train])).values
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
    rf.fit(steps.loc[tr, FEATURES].values, np.log(steps.loc[tr, 'rul_efc'].values))
    return np.exp(rf.predict(steps.loc[row_index[test][M[test]], FEATURES].values))

lc_rows = []
for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
    for seed in range(N_SEEDS):
        e_lstm, e_rf, n_groups = [], [], []
        for f, (train, test) in enumerate(FOLDS):
            groups = np.unique(cell_group[train])
            keep = np.random.RandomState(1000 * seed + f).choice(groups, size=max(4, round(frac * len(groups))), replace=False)
            sub = train[np.isin(cell_group[train], keep)]
            pred, _ = train_fold(sub, test, attention=True, activation='swish', seed=seed)
            e_lstm.append(np.abs(pred - RUL[test])[M[test]])
            e_rf.append(np.abs(rf_fade_on(sub, test) - RUL[test][M[test]]))
            n_groups.append(len(keep))
        lc_rows.append({'training groups': np.mean(n_groups), 'seed': seed,
                        'LSTM + attention + Swish': np.concatenate(e_lstm).mean(),
                        'RF, fade features': np.concatenate(e_rf).mean()})
learning = pd.DataFrame(lc_rows).groupby('training groups')[['LSTM + attention + Swish', 'RF, fade features']].agg(['mean', 'std'])
learning.round(1).to_csv('figures/learning_curve.csv')

# (plot omitted: figures/learning_curve.png)
learning.round(1)
```

### 2.15 Attention weights

Takes the first-fold LSTM + attention + Swish model and the held-out cell with the longest history, and gets the attention weights with `return_weights=True`. Row *k* holds how the prediction at test *k* weighs tests 0 to *k*; the entries for later tests are masked.

```python
info = deep_info['LSTM + attention + Swish']
test_cells = info['test']
i = test_cells[np.argmax(M[test_cells].sum(axis=1))]              # the held-out cell with the longest history
t = M[i].sum()
with torch.no_grad():
    _, weights = info['model'](info['scale'](X[i:i + 1]), torch.tensor(~M[i:i + 1]), return_weights=True)
weights = np.ma.masked_where(np.triu(np.ones((t, t), dtype=bool), k=1), weights[0, :t, :t].numpy())

# (plot omitted: heat map of the weights)
```

### 2.16 Predicting RUL for a new cell

The final models are trained on all 245 cells with the functions above: five LSTM + attention + Swish models and five quantile LSTMs. Inside `train_fold`, 20% of the groups still pick the stopping epoch; the test set, cell 0, is only a placeholder.

`predict_rul` takes a cell's capacity in % of rated, one value per test, the EFC used before each test and the three usage conditions. It checks the inputs, replaces a condition outside the range of the data by the nearest end of that range and says so, and builds the seven inputs as in section 2.2. Each model scales them with its own `scale`. The function returns, at every test, the mean RUL of the five models and the 10% and 90% bounds averaged over the five quantile models, in EFC.

```python
final_models = [train_fold(np.arange(len(cell_ids)), np.array([0]), attention=True, activation='swish', seed=s)[1]
                for s in range(N_SEEDS)]
final_quantile_models = [train_quantile_fold(np.arange(len(cell_ids)), np.array([0]), seed=s)[1] for s in range(N_SEEDS)]

def predict_rul(capacity_pct, efc_used, c_chg, c_dis, dod):
    # Returns the predicted RUL in EFC at every test and its 10-90% range
    cap = np.asarray(capacity_pct, dtype=float) / 100 * 0.25           # % of rated -> Ah
    efc = np.asarray(efc_used, dtype=float)
    if len(cap) == 0 or len(cap) != len(efc):
        raise ValueError('Give one EFC value for every capacity value.')
    if np.any(np.diff(efc) <= 0):
        raise ValueError('EFC used must increase from one test to the next.')
    cond = []
    for value, col, label in [(c_chg, 'c_chg', 'Charge rate'), (c_dis, 'c_dis', 'Discharge rate'), (dod, 'dod', 'Depth of discharge')]:
        lo, hi = steps[col].min(), steps[col].max()
        clipped = float(np.clip(value, lo, hi))
        if abs(clipped - value) > 1e-9:
            print(f'{label} {value:.2f} is outside the data range ({lo:.2f}-{hi:.2f}); using {clipped:.2f}.')
        cond.append(clipped)
    slope = np.zeros(len(cap))
    slope[2:] = (cap[2:] - cap[:-2]) / (efc[2:] - efc[:-2])            # same definition as in section 2
    x = np.column_stack([cap, efc, cap[0] - cap, slope] + [np.full(len(cap), c) for c in cond])[None].astype(np.float32)
    no_padding = torch.zeros(1, len(cap), dtype=torch.bool)
    with torch.no_grad():
        preds = np.array([np.exp(m['model'](m['scale'](x), no_padding).numpy()[0]) for m in final_models])
        ranges = np.array([np.exp(np.sort(m['model'](m['scale'](x), no_padding).numpy()[0], axis=-1))
                           for m in final_quantile_models]).mean(axis=0)
    return preds.mean(axis=0), ranges[:, 0], ranges[:, 2]
```

`show_prediction` reads the capacities and EFC values as comma-separated text, prints the prediction at the last test, and converts it to months at a given number of EFC per day (30.4 days per month). The example is the first six weekly tests of cell G13C4. The notebook ends with an `ipywidgets` form that passes its boxes to `show_prediction`.

```python
def show_prediction(c_chg, c_dis, dod_pct, capacity_pct, efc_used, efc_per_day):
    # capacity_pct and efc_used are comma-separated text, e.g. "113.7, 100.8, 97.7"
    try:
        capacity = [float(v) for v in capacity_pct.split(',') if v.strip()]
        efc = [float(v) for v in efc_used.split(',') if v.strip()]
        mean, low, high = predict_rul(capacity, efc, c_chg, c_dis, dod_pct / 100)
    except ValueError as problem:
        print('Check the inputs:', problem)
        return
    print(f'Predicted RUL after {len(efc)} tests: {mean[-1]:.0f} EFC (10-90% range: {low[-1]:.0f}-{high[-1]:.0f} EFC)')
    if efc_per_day > 0:
        to_months = lambda v: v / efc_per_day / 30.4
        print(f'At {efc_per_day} EFC per day: about {to_months(mean[-1]):.1f} months '
              f'(range {to_months(low[-1]):.1f}-{to_months(high[-1]):.1f})')
    # (plot omitted: predicted RUL and its range at every test)

# Example: the first six weekly tests of cell G13C4
show_prediction(c_chg=3.0, c_dis=0.5, dod_pct=47,
                capacity_pct='113.7, 100.8, 97.7, 96.6, 96.3, 95.5',
                efc_used='0, 52, 103, 154, 209, 264', efc_per_day=0.78)
```

---

## 3. The web predictor: `docs/`

The web page runs the ten final models of section 2.16 in the browser, with no server and no Python. `export_models.py` writes their weights to `models.json`, `rulmodel.js` repeats their forward pass in JavaScript, and `check_port.js` checks it against PyTorch.

`index.html` holds the page and its interface code (input table, pasted records, gauge and chart), which is not shown. Four of its rules decide what reaches the model:

- **Quick check.** A cycle count and a maximum capacity become one test, with the cycle count as the EFC used, or two tests if *It was 100% when new* is ticked: 100% at 0 EFC, then the given value.
- **Pasted records.** The first two numbers of every line are read as the EFC used and the capacity; values in mAh or mWh are divided by the rated value to give %.
- **End of life.** If a test is below 80% of rated, the page makes no prediction, reports the end of life, and interpolates the EFC at the 80% crossing as in section 1.3.
- **Months.** RUL / (EFC per day) / 30.4, as in `show_prediction`.

### 3.1 Exporting the models: `export_models.py`

Runs, in a temporary folder, the notebook cells that define and train the final models: setup, data, sequences, model, the two training functions and section 16. Of the two cells that also run the cross-validation, only the part before it runs. For each model it saves the weights, as base64-encoded little-endian float32 arrays, and the input scaling, the `mean` and `std` held by its `scale` function. `models.json` also holds the range of each usage condition and the rated capacity. `reference_cases.json` holds PyTorch predictions for nine cases: the notebook's example, the first tests of six random cells, conditions outside the data, and a single test.

```python
"""Export the final models of the training notebook for the web predictor.

Runs the code of section 16 of 02_train_models.ipynb, which trains the ten final
models on all 245 cells, and writes two files next to this script:

  models.json           weights, input scaling and condition ranges that index.html loads
  reference_cases.json  PyTorch predictions that check_port.js compares with the browser

Usage, from the repository root:   python docs/export_models.py
The notebook code runs in a temporary folder, so it does not touch figures/.
"""
import base64
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Notebook cells to run, by id. For two cells only the code before the marker runs,
# so that the five-fold cross-validation they also contain is skipped.
CELLS = [('fc8390ec', None),                               # setup
         ('47203996', None),                               # data
         ('c426d9d2', None),                               # sequences and folds
         ('943609c8', None),                               # model
         ('8b583763', 'deep_pred, deep_info = {}, {}'),    # training function
         ('bfe409b9', 'quantile_runs = []'),               # quantile model and its training function
         ('5f0ee0d1', None)]                               # final models and predict_rul


def notebook_code():
    nb = json.load(open(ROOT / '02_train_models.ipynb'))
    src = {c.get('id'): ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
    parts = ["import matplotlib\nmatplotlib.use('Agg')\n"]
    for cid, marker in CELLS:
        code = src[cid]
        parts.append(code[:code.index(marker)] if marker else code)
    return '\n\n'.join(parts)


def run_notebook():
    work = Path(tempfile.mkdtemp())
    (work / 'data').mkdir()
    shutil.copy(ROOT / 'data' / 'rul_steps.csv', work / 'data' / 'rul_steps.csv')
    cwd = os.getcwd()
    os.chdir(work)
    try:
        g = {'__name__': 'notebook'}
        exec(compile(notebook_code(), '02_train_models.ipynb', 'exec'), g)
        return g
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f4').tobytes()).decode()


def export(m):
    sd = {k: v.detach().cpu().numpy() for k, v in m['model'].state_dict().items()}
    scale = m['scale']   # lambda a: (a - mean) / std, with mean and std from the fitting cells
    cl = dict(zip(scale.__code__.co_freevars, (c.cell_contents for c in scale.__closure__)))
    keys = ['lstm.weight_ih_l0', 'lstm.weight_hh_l0', 'lstm.bias_ih_l0', 'lstm.bias_hh_l0',
            'attention.in_proj_weight', 'attention.in_proj_bias',
            'attention.out_proj.weight', 'attention.out_proj.bias',
            'head.0.weight', 'head.0.bias', 'head.2.weight', 'head.2.bias']
    assert set(keys) == set(sd), sorted(sd)
    return {'mean': [float(v) for v in cl['mean']], 'std': [float(v) for v in cl['std']],
            'w': {k: {'shape': list(sd[k].shape), 'data': b64(sd[k])} for k in keys}}


def main():
    g = run_notebook()
    steps, predict_rul = g['steps'], g['predict_rul']
    spec = {'point': [export(m) for m in g['final_models']],
            'quantile': [export(m) for m in g['final_quantile_models']],
            'cond_range': {c: [float(steps[c].min()), float(steps[c].max())] for c in ['c_chg', 'c_dis', 'dod']},
            'rated_ah': 0.25}
    json.dump(spec, open(HERE / 'models.json', 'w'))

    # the notebook's example, six random cells (first tests only), and two edge cases
    cases = [dict(name='G13C4 example', cap=[113.7, 100.8, 97.7, 96.6, 96.3, 95.5],
                  efc=[0, 52, 103, 154, 209, 264], c_chg=3.0, c_dis=0.5, dod=0.47)]
    rng = np.random.RandomState(1)
    for cell in rng.choice(steps['cell'].drop_duplicates().values, 6, replace=False):
        df = steps[steps['cell'] == cell]
        df = df.iloc[:int(rng.randint(1, len(df) + 1))]
        cases.append(dict(name=str(cell), cap=[float(v) for v in df['capacity'] / 0.25 * 100],
                          efc=[float(v) for v in df['efc_so_far']], c_chg=float(df['c_chg'].iloc[0]),
                          c_dis=float(df['c_dis'].iloc[0]), dod=float(df['dod'].iloc[0])))
    cases.append(dict(name='out of range', cap=[110, 104, 99, 95], efc=[0, 40, 90, 150], c_chg=4.5, c_dis=0.2, dod=1.0))
    cases.append(dict(name='single test', cap=[112.0], efc=[0], c_chg=1.0, c_dis=1.0, dod=0.6))
    for c in cases:
        mean, low, high = predict_rul(c['cap'], c['efc'], c['c_chg'], c['c_dis'], c['dod'])
        c['mean'], c['low'], c['high'] = ([float(v) for v in a] for a in (mean, low, high))
    json.dump(cases, open(HERE / 'reference_cases.json', 'w'))
    c = cases[0]
    print('G13C4 example: %.0f EFC (10-90%%: %.0f-%.0f EFC)' % (c['mean'][-1], c['low'][-1], c['high'][-1]))


if __name__ == '__main__':
    main()
```

### 3.2 The models in JavaScript: `rulmodel.js`

- `decode` turns the base64 weights back into `Float32Array`s. `affine` computes *Wx* + *b* for a block of rows of a row-major matrix; this is how the query, key and value projections are read from PyTorch's stacked `in_proj_weight`.
- `forward` follows `RULNet`: the LSTM, with the four gates in PyTorch's order (input, forget, cell, output) and both biases; attention scores scaled by 1/√32 with the softmax over tests 0 to *t* only, which is the causal mask; the output projection; and the head with Swish. It returns log(RUL), one output per test for the point models and three for the quantile models.
- `features` builds the seven inputs as `predict_rul` does.
- `Predictor.predict` checks the inputs, clips the conditions to the data range (and lists the ones it changed), and scales the inputs with each model's mean and standard deviation. It averages exp(output) over the five point models and, after sorting each model's three outputs, the 10% and 90% bounds over the five quantile models.

The arithmetic is done in double precision.

```javascript
// Forward pass of the notebook's RULNet / QuantileRULNet (PyTorch) in plain JavaScript.
// LSTM (32 hidden) -> one-head causal self-attention -> [state, context] -> Linear 64->32 -> Swish -> Linear 32->k
(function (root) {
  'use strict';

  function decode(b64) {
    var bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function prepare(m) {
    var w = {};
    Object.keys(m.w).forEach(function (k) { w[k] = { shape: m.w[k].shape, data: decode(m.w[k].data) }; });
    return { mean: m.mean, std: m.std, w: w };
  }

  // y = W x + b, W stored row-major (rows x cols) from offset `row0`
  function affine(W, cols, row0, rows, x, b, b0) {
    var y = new Float64Array(rows);
    for (var r = 0; r < rows; r++) {
      var s = b ? b[b0 + r] : 0, o = (row0 + r) * cols;
      for (var c = 0; c < cols; c++) s += W[o + c] * x[c];
      y[r] = s;
    }
    return y;
  }

  function sigmoid(v) { return 1 / (1 + Math.exp(-v)); }

  function forward(model, xs) {           // xs: array of standardized feature vectors, one per test
    var w = model.w, H = 32, F = xs[0].length, T = xs.length;
    var Wih = w['lstm.weight_ih_l0'].data, Whh = w['lstm.weight_hh_l0'].data;
    var bih = w['lstm.bias_ih_l0'].data, bhh = w['lstm.bias_hh_l0'].data;
    var h = new Float64Array(H), c = new Float64Array(H), states = [];
    for (var t = 0; t < T; t++) {          // gate order in PyTorch: input, forget, cell, output
      var a = affine(Wih, F, 0, 4 * H, xs[t], bih, 0), r = affine(Whh, H, 0, 4 * H, h, bhh, 0);
      var hn = new Float64Array(H), cn = new Float64Array(H);
      for (var j = 0; j < H; j++) {
        var ig = sigmoid(a[j] + r[j]), fg = sigmoid(a[H + j] + r[H + j]);
        var gg = Math.tanh(a[2 * H + j] + r[2 * H + j]), og = sigmoid(a[3 * H + j] + r[3 * H + j]);
        cn[j] = fg * c[j] + ig * gg;
        hn[j] = og * Math.tanh(cn[j]);
      }
      h = hn; c = cn; states.push(hn);
    }
    var Win = w['attention.in_proj_weight'].data, bin = w['attention.in_proj_bias'].data;
    var Wo = w['attention.out_proj.weight'].data, bo = w['attention.out_proj.bias'].data;
    var q = [], k = [], v = [], scale = 1 / Math.sqrt(H);
    for (t = 0; t < T; t++) {
      q.push(affine(Win, H, 0, H, states[t], bin, 0));
      k.push(affine(Win, H, H, H, states[t], bin, H));
      v.push(affine(Win, H, 2 * H, H, states[t], bin, 2 * H));
    }
    var W1 = w['head.0.weight'].data, b1 = w['head.0.bias'].data;
    var W2 = w['head.2.weight'].data, b2 = w['head.2.bias'].data, K = w['head.2.bias'].shape[0];
    var out = [];
    for (t = 0; t < T; t++) {             // step t attends to steps 0..t only
      var scores = [], mx = -Infinity;
      for (j = 0; j <= t; j++) {
        var s = 0;
        for (var d = 0; d < H; d++) s += q[t][d] * k[j][d];
        s *= scale; scores.push(s); if (s > mx) mx = s;
      }
      var z = 0;
      for (j = 0; j <= t; j++) { scores[j] = Math.exp(scores[j] - mx); z += scores[j]; }
      var ctx = new Float64Array(H);
      for (j = 0; j <= t; j++) for (d = 0; d < H; d++) ctx[d] += scores[j] / z * v[j][d];
      var att = affine(Wo, H, 0, H, ctx, bo, 0);
      var cat = new Float64Array(2 * H);
      cat.set(states[t], 0); cat.set(att, H);
      var hid = affine(W1, 2 * H, 0, 32, cat, b1, 0);
      for (j = 0; j < 32; j++) hid[j] = hid[j] * sigmoid(hid[j]);   // Swish (SiLU)
      out.push(Array.from(affine(W2, 32, 0, K, hid, b2, 0)));
    }
    return out;                            // T x K, log RUL
  }

  function features(capPct, efc, cond, ratedAh) {
    var cap = capPct.map(function (p) { return p / 100 * ratedAh; });
    return cap.map(function (cv, t) {
      var slope = t >= 2 ? (cap[t] - cap[t - 2]) / (efc[t] - efc[t - 2]) : 0;
      return [cv, efc[t], cap[0] - cv, slope, cond[0], cond[1], cond[2]];
    });
  }

  function Predictor(spec) {
    this.point = spec.point.map(prepare);
    this.quantile = spec.quantile.map(prepare);
    this.range = spec.cond_range;
    this.ratedAh = spec.rated_ah;
  }

  // capPct: capacity in % of rated, oldest first; efc: EFC used before each test; dod as a fraction
  Predictor.prototype.predict = function (capPct, efc, cChg, cDis, dod) {
    if (!capPct.length || capPct.length !== efc.length) throw new Error('Give one EFC value for every capacity value.');
    for (var i = 1; i < efc.length; i++) if (!(efc[i] > efc[i - 1])) throw new Error('EFC used must increase from one test to the next.');
    var names = ['c_chg', 'c_dis', 'dod'], raw = [cChg, cDis, dod], cond = [], clipped = [];
    for (i = 0; i < 3; i++) {
      var lo = this.range[names[i]][0], hi = this.range[names[i]][1], v = Math.min(Math.max(raw[i], lo), hi);
      if (Math.abs(v - raw[i]) > 1e-9) clipped.push({ name: names[i], value: raw[i], used: v, lo: lo, hi: hi });
      cond.push(v);
    }
    var feats = features(capPct, efc, cond, this.ratedAh), T = feats.length;
    function scaled(m) { return feats.map(function (f) { return f.map(function (x, j) { return (x - m.mean[j]) / m.std[j]; }); }); }
    var mean = new Array(T).fill(0), low = new Array(T).fill(0), high = new Array(T).fill(0);
    this.point.forEach(function (m) {
      forward(m, scaled(m)).forEach(function (o, t) { mean[t] += Math.exp(o[0]); });
    });
    this.quantile.forEach(function (m) {
      forward(m, scaled(m)).forEach(function (o, t) {
        var s = o.slice().sort(function (a, b) { return a - b; });   // sorting stops the quantiles from crossing
        low[t] += Math.exp(s[0]); high[t] += Math.exp(s[2]);
      });
    });
    var np = this.point.length, nq = this.quantile.length;
    return {
      mean: mean.map(function (v) { return v / np; }),
      low: low.map(function (v) { return v / nq; }),
      high: high.map(function (v) { return v / nq; }),
      clipped: clipped
    };
  };

  root.RULPredictor = Predictor;
})(typeof window !== 'undefined' ? window : globalThis);
```

### 3.3 Checking the port: `check_port.js`

Loads the models in Node and compares the browser predictions with the PyTorch ones in `reference_cases.json` at every test, for the mean and both bounds. It prints the last test of each case and the largest relative difference, and fails if that exceeds 10⁻⁵.

```javascript
// Checks the browser version of the models (rulmodel.js) against PyTorch.
// reference_cases.json holds PyTorch predictions written by export_models.py.
// Usage, from the repository root:   node docs/check_port.js
const path = require('path');
require(path.join(__dirname, 'rulmodel.js'));
const spec = require(path.join(__dirname, 'models.json'));
const cases = require(path.join(__dirname, 'reference_cases.json'));

const predictor = new globalThis.RULPredictor(spec);
let worst = 0;
for (const c of cases) {
  const r = predictor.predict(c.cap, c.efc, c.c_chg, c.c_dis, c.dod);
  for (const key of ['mean', 'low', 'high'])
    r[key].forEach((v, t) => { worst = Math.max(worst, Math.abs(v - c[key][t]) / c[key][t]); });
  const T = c.cap.length - 1;
  console.log(`${c.name.padEnd(14)} browser ${r.mean[T].toFixed(1)} [${r.low[T].toFixed(1)}, ${r.high[T].toFixed(1)}]` +
              `   PyTorch ${c.mean[T].toFixed(1)} [${c.low[T].toFixed(1)}, ${c.high[T].toFixed(1)}]`);
}
console.log(`Largest relative difference: ${worst.toExponential(1)}`);
process.exit(worst < 1e-5 ? 0 : 1);
```

---

## 4. Numbers quoted in the report: `experiments/report_numbers.py`

Recomputes the numbers in the report that the notebook does not print. Each printed line ends with the value quoted in the report, in brackets.

- **Part A** uses one row per cell from `data/rul_steps.csv`: the median life by depth of discharge, the spread of life within groups, and the Spearman correlations of the usage conditions with life, including the charge rate within depth-of-discharge bands.
- **Part B** uses the notebook's held-out predictions. [`run_notebook.py`](experiments/run_notebook.py) runs the notebook without sections 15–16 and saves them in `predictions.pkl`, and [`common.py`](experiments/common.py) rebuilds the table, sequences and folds of sections 2.2–2.3 and loads them. Part B gives the coverage of the quantile LSTM overall and in the last 20% of life, the shares of true values below and above the range there, the effect of the 10 EFC floor on that coverage, and the mean signed error of the LSTM + attention + Swish ensemble by stage of life.

```python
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
```

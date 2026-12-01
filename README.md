# Battery RUL Prediction with LSTM, Attention and Swish

**MASC 520 Final Project** · Junbo Shim, Mork Family Department of Chemical Engineering and Materials Science, University of Southern California

This repository predicts the remaining useful life (RUL) of lithium-ion cells from their weekly capacity tests and usage conditions, and tests every model on usage conditions it never saw in training. The code turns the raw ISU-ILCC records into one row per weekly test, trains an LSTM with causal self-attention and a Swish head next to two random-forest baselines, adds prediction intervals and follow-up analyses, and serves the final models in a notebook form and a web page.

This README explains the code. The write-up of the study is in [`paper/report.md`](paper/report.md).

![Workflow from raw records to prediction](figures/pipeline.png)

*Workflow. Steps 1–2 are in `01_build_dataset.ipynb`, steps 3–8 in `02_train_models.ipynb`. Gray: data preparation. Yellow: training and testing on experimental groups excluded from training.*

---

## Repository map

| Path | What it is |
| --- | --- |
| [`01_build_dataset.ipynb`](01_build_dataset.ipynb) | Reads the raw ISU-ILCC records (about 11 GB) and writes `data/rul_steps.csv` and `data/dqv_features.csv`. Runs in Google Colab. |
| [`02_train_models.ipynb`](02_train_models.ipynb) | Trains and evaluates every model, runs the follow-up analyses, writes `figures/`, and builds the final predictor. About 30 minutes on CPU. |
| [`make_data_figures.py`](make_data_figures.py) | Draws `figures/dataset_overview.png` and `figures/pipeline.png` from `data/rul_steps.csv`. |
| [`data/`](data/) | The per-test table, the voltage-curve features, and a [data dictionary](data/README.md) with column definitions, units and the test protocol. |
| [`figures/`](figures/) | Figures (`.png`) and result tables (`.csv`) written by the notebook. |
| [`docs/`](docs/) | The web predictor: the final models running in the browser. |
| [`experiments/`](experiments/) | Scripts used while developing the study: the search over training procedures, earlier versions of the follow-up analyses, and `report_numbers.py`, which recomputes the numbers in the report that the notebook does not print. |
| [`tools/`](tools/) | Scripts that build the Word report and the poster from the repository (the course templates are not included). |
| [`paper/`](paper/) | The report: [`report.md`](paper/report.md) (full, in Markdown), [`report.tex`](paper/report.tex) (six-page IEEE version) and [`report_full.tex`](paper/report_full.tex) (with appendices). |

## Quick start

```bash
git clone https://github.com/junbo9/battery-rul-lstm-attention
cd battery-rul-lstm-attention
pip install numpy pandas matplotlib scipy scikit-learn torch ipywidgets
jupyter notebook 02_train_models.ipynb
```

- **Run the analysis.** `02_train_models.ipynb` needs no raw data. It reads `data/rul_steps.csv` and `data/dqv_features.csv`, and downloads them from this repository when it runs elsewhere, for example in Google Colab. It runs on CPU.
- **Predict for a battery.** Use the form at the end of the notebook (section 16), or open the web page: run `python -m http.server` in `docs/` and go to `http://localhost:8000`.
- **Rebuild the dataset.** Download the raw data from the [ISU-ILCC dataset](https://doi.org/10.25380/iastate.22582234), put `RPT_json.zip`, `Cycling_json.zip` and `Valid_cells.csv` in the top level of Google Drive, and run `01_build_dataset.ipynb` in Colab.
- **Redraw the data figures.** `python make_data_figures.py data/rul_steps.csv figures`

The code was tested with Python 3.13, PyTorch 2.15, scikit-learn 1.9, NumPy 2.5 and pandas 3.0.

---

## 1. `01_build_dataset.ipynb`: from raw records to one row per weekly test

Each cell has an RPT file (a reference performance test every week) and a cycling file (every charge and discharge). The notebook reduces them to `rul_steps.csv`, one row per weekly test before the end of life.

| Section | Code | What it does |
| --- | --- | --- |
| Setup | | Mounts Google Drive and sets the rated capacity (0.25 Ah) and the end of life (80% of rated, 0.200 Ah). |
| Reading the raw files | `json_paths`, `load_json`, `to_time`, `to_num`, `first_currents` | Finds each cell's two files and unzips them inside Colab. Decodes the JSON, which is stored as a JSON string, and converts times and numbers (`'[]'` marks a missing record). `first_currents` returns the maximum charge current and the median discharge current of the first 30 cycles. |
| One row per weekly test | `rul_rows` | Takes the C/5 discharge capacity of each weekly test. Counts the equivalent full cycles (EFC) used before each test: the discharged Ah of all cycles that started before it, divided by 0.25 Ah. Interpolates the end of life between the two tests around 0.200 Ah and sets RUL = EFC at the end of life − EFC so far. Computes the three usage conditions and keeps the tests before the end of life. |
| Voltage-curve features (optional) | `curve_key`, `q_of_v` | From each test's C/5 discharge curve: the change since the first test, ΔQ(V) on 3.40–4.05 V (mean, minimum and log variance), the C/2-to-C/5 capacity ratio, the voltage and height of the largest dQ/dV peak, and the capacity discharged down to 3.40 V. Writes `dqv_features.csv` in about 3 minutes. |

The result covers 245 of the 251 cells (six never reached the end of life or had incomplete records) in 63 experimental groups, 3,956 rows in all. Its columns are `cell`, `group`, `step`, `capacity`, `efc_so_far`, `rul_efc` (the target), `efc_total`, `c_chg`, `c_dis` and `dod`; [`data/README.md`](data/README.md) defines each one.

Among the cycles with a recorded start time no discharge capacity was missing, so nothing was filled. Five cycles without a start time are left out of the EFC count, which changes it by at most 0.6 EFC.

---

## 2. `02_train_models.ipynb`: models, evaluation and analyses

Four choices run through the notebook:

- **Unseen conditions.** `GroupKFold(n_splits=5)` splits the 63 experimental groups, so every test fold holds 12–13 groups whose usage conditions never appear in training.
- **No look-ahead.** The LSTM reads the tests in order and the attention layer has a causal mask, so the prediction at test *k* uses only tests 1 to *k*.
- **Target.** The models predict log(RUL), with RUL floored at 10 EFC so that the last test before the end of life does not dominate the loss.
- **Repeated runs.** Every deep model is trained with five random seeds per fold. The tables report the mean of the five runs and the error of their averaged prediction (the ensemble).

| § | Section | What the code does | Writes |
| --- | --- | --- | --- |
| 1 | Setup | Imports, file paths, the end of life (0.200 Ah), five seeds per model. | |
| 2 | Data | Loads the table and adds the capacity lost since the first test (`cap_lost`) and the fade slope over the last two tests (`slope`). | `capacity_fade.png` |
| 3 | Sequences | Builds the 245 × 59 × 7 input array (capacity, EFC so far, capacity lost, slope, charge rate, discharge rate, DoD), the log target and the mask of real steps; defines the five group folds. | |
| 4 | Model | `RULNet`: LSTM with 32 hidden units, optional one-head causal self-attention, and a head of Linear(64→32), Swish or ReLU, Linear(32→1). | `swish_vs_relu.png` |
| 5 | Training | `train_fold` standardizes the inputs with the fitting cells, trains with Adam (learning rate 3e-3, weight decay 1e-4) on mini-batches of 32 cells, and stops early on 20% of the training groups (checked every 2 epochs, patience 20, at most 120 epochs). `cross_validate` runs it over the five folds for LSTM + Swish, LSTM + attention + ReLU and LSTM + attention + Swish. | `early_stopping.png` |
| 6 | Baselines | Two random forests (300 trees, `min_samples_leaf=2`): one predicts total life from the three usage conditions and subtracts the EFC used, the other gets the same seven inputs as the deep models, one test at a time. | |
| 7 | Results | `errors` computes MAE, RMSE, median relative error and the cell-averaged MAE. Also the same errors on the tests after the first 30 cycles, the error by stage of life, predicted against true RUL, and four example cells. | `results.csv`, `error_by_stage.csv`, `error_over_life.png`, `predicted_vs_true.png`, `example_cells.png` |
| 8 | Weekly tests needed | Error as a share of total life against the number of tests observed. | `error_by_tests.csv`, `error_by_tests.png` |
| 9 | Prediction intervals | `QuantileRULNet` predicts the 10th, 50th and 90th percentiles with `pinball_loss`. Compares the spread of the five runs, the quantile LSTM, and split-conformal calibration (`conformal_offset`, one offset per `predicted_stage`) on 20% of each fold's training groups. | `interval_coverage.csv`, `prediction_intervals.png` |
| 10 | Same-condition benchmark | Predicts each held-out cell from the mean life of the other cells in its group, and checks whether conditions far from the training data are predicted worse. | `error_sources.csv`, `error_by_group.csv` |
| 11 | Curve-fitting baseline | Extends a straight line through the last two tests to 200 mAh, with no training. | `extrapolation_baseline.csv` |
| 12 | Forest ablation | `rf_with` adds the fade inputs to the usage conditions one at a time. | `rf_ablation.csv` |
| 13 | Voltage-curve features | Reads `data/dqv_features.csv`, checks whether the features separate cells within a group early in life, and retrains the forest and the LSTM with them. | `curve_within_group.csv`, `curve_features.csv` |
| 14 | Learning curve | Retrains the LSTM + attention + Swish and the fade-feature forest on 20–100% of each fold's training groups (25 LSTM runs, 10–15 minutes). | `learning_curve.csv`, `learning_curve.png` |
| 15 | Attention weights | Shows how one held-out cell's predictions weight its earlier tests. | |
| 16 | Predict RUL for your own cell | Retrains five LSTM + attention + Swish models and five quantile LSTMs on all 245 cells (inside `train_fold`, 20% of the groups still pick the stopping epoch). `predict_rul` returns the RUL and its 10–90% range at every test; `show_prediction` plots it, and an `ipywidgets` form takes the inputs. | |

All files in the last column go to `figures/`.

### Key code

The model ([section 4](02_train_models.ipynb)):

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
```

One fold of training with early stopping ([section 5](02_train_models.ipynb)):

```python
BATCH, LR, MAX_EPOCHS, PATIENCE, CHECK_EVERY = 32, 3e-3, 120, 20, 2

model = RULNet(len(FEATURES), attention=attention, activation=activation)
with torch.no_grad():
    model.head[-1].bias.fill_(float(Y[fit][M[fit]].mean()))         # start at the mean target
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

best_error, best_epoch, best_state = np.inf, 0, None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    order = torch.randperm(len(x))
    for start in range(0, len(x), BATCH):
        b = order[start:start + BATCH]
        optimizer.zero_grad()
        loss = ((model(x[b], ~m[b]) - y[b])[m[b]] ** 2).mean()         # padded steps are excluded
        loss.backward()
        optimizer.step()
    if epoch % CHECK_EVERY == 0:                                       # validate on held-out training groups
        model.eval()
        with torch.no_grad():
            pred_val = np.exp(model(x_val, pad_val).numpy())
        error = np.abs(pred_val - RUL[val])[M[val]].mean()
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
model.load_state_dict(best_state)
```

Cross-validation by experimental group ([section 3](02_train_models.ipynb)):

```python
cv = GroupKFold(n_splits=5)
FOLDS = list(cv.split(cell_ids, groups=cell_group))   # a group is never split between training and test
```

Prediction for a new cell ([section 16](02_train_models.ipynb), shortened):

```python
def predict_rul(capacity_pct, efc_used, c_chg, c_dis, dod):
    cap = np.asarray(capacity_pct, dtype=float) / 100 * 0.25           # % of rated -> Ah
    efc = np.asarray(efc_used, dtype=float)
    cond = [float(np.clip(v, steps[c].min(), steps[c].max()))          # outside the data: nearest end of its range
            for v, c in [(c_chg, 'c_chg'), (c_dis, 'c_dis'), (dod, 'dod')]]
    slope = np.zeros(len(cap))
    slope[2:] = (cap[2:] - cap[:-2]) / (efc[2:] - efc[:-2])
    x = np.column_stack([cap, efc, cap[0] - cap, slope] + [np.full(len(cap), c) for c in cond])[None].astype(np.float32)
    no_padding = torch.zeros(1, len(cap), dtype=torch.bool)
    with torch.no_grad():
        preds = np.array([np.exp(m['model'](m['scale'](x), no_padding).numpy()[0]) for m in final_models])
        ranges = np.array([np.exp(np.sort(m['model'](m['scale'](x), no_padding).numpy()[0], axis=-1))
                           for m in final_quantile_models]).mean(axis=0)
    return preds.mean(axis=0), ranges[:, 0], ranges[:, 2]               # RUL, 10% and 90% bounds
```

---

## 3. `docs/`: the web predictor

The page runs the ten final models of section 16 in the browser, with no server and no Python, so anyone can try them. It takes either a cell's record of capacity checks or just a current cycle count and maximum capacity, for example from a phone's battery settings, and shows the predicted RUL in EFC, its 10–90% range, the months left at a chosen use, and the prediction after each check. Like `predict_rul`, it replaces usage conditions outside the training data by the nearest end of their range and says so. A capacity below 80% of rated is reported as the end of life, since the models never saw a cell past it.

| File | What it does |
| --- | --- |
| [`index.html`](docs/index.html) | The page: inputs, examples from the training data, a pasted record (%, mAh or mWh), the result, a cell-shaped gauge of the life used and left, and the chart. |
| [`rulmodel.js`](docs/rulmodel.js) | The forward pass of `RULNet` and `QuantileRULNet` in plain JavaScript (LSTM gates in PyTorch's order, causal one-head attention, Swish head), the seven inputs, and the averaging over the five models. |
| [`models.json`](docs/models.json) | Weights of the ten models as base64 float32 arrays, each model's input scaling, and the range of each usage condition in the data. |
| [`export_models.py`](docs/export_models.py) | Runs the notebook code of section 16 in a temporary folder and writes `models.json` and `reference_cases.json`. Run from the repository root: `python docs/export_models.py` (about 2 minutes on CPU). |
| [`check_port.js`](docs/check_port.js) | Compares the browser predictions with the PyTorch ones in `reference_cases.json`: `node docs/check_port.js`. |
| [`reference_cases.json`](docs/reference_cases.json) | PyTorch predictions for nine cases: the notebook's example, six cells from the data, and two edge cases. |

`export_models.py` reproduces the committed `models.json` byte for byte, and the notebook's example (cell G13C4) gives 364 EFC with a 10–90% range of 242–512 EFC in both the notebook and the page. The largest relative difference between the browser and PyTorch over the nine cases is 4.4 × 10⁻⁷. The page loads `models.json`, so it has to be served over HTTP rather than opened as a file.

---

## 4. `experiments/`: development scripts and checks

Scripts used while developing the study. The notebook holds the final analyses; these add the search over training procedures, the earlier versions of the follow-up analyses, and a script that recomputes the numbers in the report that the notebook does not print. Most of them read the notebook's held-out predictions through `common.py`, so run `run_notebook.py` once first:

```bash
python experiments/run_notebook.py      # 15-30 minutes on CPU, writes experiments/predictions.pkl
python experiments/report_numbers.py    # prints each number next to the value quoted in the report
```

| Script | What it does |
| --- | --- |
| [`run_notebook.py`](experiments/run_notebook.py) | Runs the training notebook without sections 15–16 in a temporary folder and saves the held-out predictions of every deep-model run and of the quantile LSTM. A fresh run reproduced the predictions behind the report bit for bit. |
| [`report_numbers.py`](experiments/report_numbers.py) | Recomputes the report's remaining numbers, and all of them match: median life of 1,373 EFC at 20–40% DoD against 545 EFC above 80%, the Spearman correlations of the usage conditions with life (DoD −0.76, discharge rate +0.39, charge rate −0.30 above 80% DoD), the end-of-life check of the intervals (in the last 20% of life, 21.3% of true values fell below the range and 9.9% above it), and the signed errors by stage of life. |
| [`exp.py`](experiments/exp.py) | The harness used to choose the training procedure. It runs configurations given as JSON with the group folds; 16 configurations were compared, and [`rerun_A.txt`](experiments/rerun_A.txt) keeps the output of two of them. |
| `common.py`, `run_extra.py`, `extra2.py`, `nested_conformal.py`, `lc.py`, `dqv_experiment.py`, `dqv_rf_check.py` | Earlier versions of the analyses in sections 9–14: the benchmark, the extrapolation baseline, conformal calibration, the learning curve and the voltage-curve features. |
| [`check_missing_cycles.py`](experiments/check_missing_cycles.py) | The check behind the statement on missing cycles. It runs in Colab after the first cells of `01_build_dataset.ipynb` and needs the raw data. |

[`experiments/README.md`](experiments/README.md) gives each script's inputs, outputs and arguments.

---

## 5. `tools/`: building the report and the poster

| Script | Builds |
| --- | --- |
| [`build_docx.py`](tools/build_docx.py) | The Word version of the six-page report, from `paper/report.tex`. [`model_fig.tex`](tools/model_fig.tex) draws its model diagram. Needs pandoc, pdflatex and pdftoppm. |
| [`build_poster.py`](tools/build_poster.py) | The 48 × 36 in poster, from `figures/` and the data. Needs python-pptx. |

```bash
python tools/build_docx.py Report_Template.docx battery_rul_report.docx
python tools/build_poster.py poster_template.pptx battery_rul_poster.pptx
```

Both need the course templates, which are not in this repository because they are course material. With the templates used for the submission, the scripts reproduce the submitted Word file and poster exactly. The PDF comes from `paper/report.tex`: run `pdflatex report.tex` twice in `paper/`.

Not in the repository: one-off scripts that only edited the text of the README, the report and the notebooks, prototypes that the notebook's sections replaced, and screenshot tests of the web page.

---

## 6. Results in brief

Five-fold cross-validation by experimental group, errors in EFC on the 3,956 held-out tests (`figures/results.csv`):

| Model | MAE | RMSE | Median error | Cell-avg. MAE | Ensemble MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random forest, conditions only | 203.0 | 270.6 | 40.1% | 178.1 | |
| Random forest, fade features | **137.7** | **211.8** | **22.7%** | **120.7** | |
| LSTM + Swish | 149.4 | 227.4 | 25.5% | 129.2 | 142.6 |
| LSTM + attention + ReLU | 147.8 | 225.8 | 24.8% | 129.0 | 140.7 |
| LSTM + attention + Swish | 147.4 | 220.8 | 25.5% | 130.2 | 140.4 |

- **The forest given the same seven inputs is the most accurate.** The three LSTM variants are within 2.0 EFC of each other, while the same model varies by 3.7–5.4 EFC (standard deviation) across seeds, so attention and Swish made no measurable difference.
- **Early life is the hard part.** In the first 20% of life every model's error was 218–226 EFC, while the mean life of the other cells in the same group predicted RUL with an error of 179 EFC (`error_by_stage.csv`).
- **Intervals undercover.** The quantile LSTM's 10–90% range contained 73.2% of the true values, short of the nominal 80%. Refit on 80% of each fold's training groups and calibrated on the other 20% (split-conformal), it reached 76.2%, with the median width up 15%, from 386 to 444 EFC (`interval_coverage.csv`).
- **Voltage-curve features helped the forest a little.** Three ΔQ(V) summaries lowered its MAE from 137.7 to 132.2 EFC; in the first 20% of life it fell only from 218.0 to 214.9 EFC, within the uncertainty of the estimate (`curve_features.csv`).

![Error over the life of a cell](figures/error_over_life.png)

*Mean absolute error by share of life used, on held-out groups (deep models: ensemble predictions). Gray: the same-condition benchmark.*

[`paper/report.md`](paper/report.md) gives the methods, every result and the discussion.

---

## 7. Reproducibility notes

- Every training run sets `torch.manual_seed(seed)`, and the early-stopping groups are drawn with `np.random.RandomState(seed)`; the forests use `random_state=0`. On CPU, re-running `02_train_models.ipynb` reproduced `figures/results.csv` exactly, and `experiments/run_notebook.py` reproduced the held-out predictions bit for bit.
- The training procedure (epochs, learning rate, mini-batches, early stopping and inputs) was chosen by comparing 16 configurations on the same test folds, so the deep-model errors are somewhat optimistic. The layer sizes and the forest settings were fixed beforehand and not tuned, so this bias favors the LSTM.
- [`experiments/report_numbers.py`](experiments/report_numbers.py) recomputes the numbers in the report that the notebook does not print (section 4).
- Results for batteries other than the 250 mAh NMC/graphite pouch cells cycled at 30 °C are only indicative.

## Data and citation

The data come from the **ISU-ILCC Battery Aging Dataset** (CC BY 4.0, [doi:10.25380/iastate.22582234](https://doi.org/10.25380/iastate.22582234)): 251 lithium-polymer pouch cells (NMC/graphite, 250 mAh) cycled at 30 °C under 63 combinations of charge rate, discharge rate and depth of discharge, with a capacity test every week.

T. Li, Z. Zhou, A. Thelen, D. Howey, C. Hu, "Predicting battery lifetime under varying usage conditions from early aging data," *Cell Reports Physical Science*, 2024. [arXiv:2307.08382](https://arxiv.org/abs/2307.08382)

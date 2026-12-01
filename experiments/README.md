# Experiments and checks

Scripts used while developing the study, kept as a record and runnable from the repository root. The final versions of the analyses are in [`02_train_models.ipynb`](../02_train_models.ipynb). This folder adds the search over training procedures, earlier versions of the follow-up analyses, and [`report_numbers.py`](report_numbers.py), which recomputes the numbers in the report that the notebook does not print.

Most scripts read the notebook's held-out predictions through `common.py`, so run `run_notebook.py` once first:

```bash
python experiments/run_notebook.py      # 15-30 minutes on CPU, writes experiments/predictions.pkl
python experiments/report_numbers.py    # prints each number next to the value quoted in the report
```

| Script | What it does | Writes |
| --- | --- | --- |
| [`run_notebook.py`](run_notebook.py) | Runs `02_train_models.ipynb` without sections 15–16 in a temporary folder and saves the held-out predictions of every deep-model run and of the quantile LSTM. | `predictions.pkl` |
| [`common.py`](common.py) | Shared by the scripts below: rebuilds the notebook's table, sequences and folds, loads `predictions.pkl`, and refits the two random forests. | |
| [`report_numbers.py`](report_numbers.py) | Median life by depth of discharge and within groups, Spearman correlations of the usage conditions with life (also by DoD band), the end-of-life check of the 10–90% intervals, and signed errors by stage of life. Part A needs only `data/rul_steps.csv`. | prints |
| [`exp.py`](exp.py) | The harness used to choose the training procedure. It runs configurations given as JSON (full-batch or mini-batch training, epochs, learning rate and cosine schedule, bias initialization, early stopping, output floor, inputs) with the group folds and prints MAE, ensemble MAE, RMSE and error by stage; `--rf` adds the forests. Sixteen configurations were compared; [`rerun_A.txt`](rerun_A.txt) keeps the output of the first setup (A0, 159.1 EFC) and of 800 full-batch epochs with a cosine schedule (A2, 199.3 EFC). | prints |
| [`run_extra.py`](run_extra.py) | Earlier versions of sections 10–11: error by usage condition and group, and the straight-line extrapolation baseline. Its conformal part calibrates each fold on the other folds' errors; the notebook replaced it because those errors come from models trained on the evaluated fold, so its 78.7% coverage was overstated. | `results/` |
| [`extra2.py`](extra2.py) | Earlier versions of the same-condition benchmark and of the error by number of tests. | prints |
| [`nested_conformal.py`](nested_conformal.py) | Split-conformal calibration nested inside each fold, the method kept in section 9. | `results/nested_conformal.csv` |
| [`lc.py`](lc.py) | Learning curve, as in section 14. | JSON file given as the third argument |
| [`dqv_experiment.py`](dqv_experiment.py) | The ΔQ(V) experiment of section 13: within-group correlations, and the forest and the LSTM retrained with the curve features. | `results/` |
| [`dqv_rf_check.py`](dqv_rf_check.py) | Robustness of the forest's gain from ΔQ(V): other forest seeds and a group bootstrap of the paired difference. | prints |
| [`check_missing_cycles.py`](check_missing_cycles.py) | Counts missing cycle capacities and how much they change the EFC count. Paste into Colab after the first cells of `01_build_dataset.ipynb`; it needs the raw data. | prints |

Usage of the scripts with arguments, from the repository root:

```bash
python experiments/exp.py data/rul_steps.csv '{"mini-batch + early stopping": {"f": "rich", "attention": true, "batch": 32, "lr": 0.003, "epochs": 120, "early_stop": true, "patience": 20, "check": 2, "bias_init": true, "seeds": 5}}' --rf
python experiments/lc.py 0.2,0.4,0.6,0.8,1.0 0,1,2,3,4 experiments/results/learning_curve.json
python experiments/dqv_experiment.py data/dqv_features.csv 5
```

The first line is one example configuration; `run_dl` in `exp.py` lists every option and its default.

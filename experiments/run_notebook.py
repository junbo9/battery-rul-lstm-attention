"""Run 02_train_models.ipynb without its interactive parts and save its out-of-fold predictions.

The other scripts in this folder read the result, predictions.pkl, through common.py: the predictions of
the five runs of each deep model, the 10th/50th/90th percentiles of the quantile LSTM, and the step order.

Usage, from the repository root:   python experiments/run_notebook.py      (15-30 minutes on CPU)

The notebook code runs in a temporary folder, so figures/ in the repository is not touched. Sections 15
(attention weights) and 16 (final models and the input form) are skipped.
"""
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP = ("info = deep_info['LSTM + attention + Swish']",   # section 15
        'final_models =', 'def show_prediction', 'ipywidgets')   # section 16
KEEP = ['quantile_runs', 'q_low', 'q_mid', 'q_high', 'true_rul', 'life_frac', 'which', 'step_rows', 'deep_pred']


def main():
    nb = json.load(open(ROOT / '02_train_models.ipynb'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    cells = [src for src in cells if not any(marker in src for marker in SKIP)]

    work = Path(tempfile.mkdtemp())
    (work / 'data').mkdir()
    for name in ['rul_steps.csv', 'dqv_features.csv']:
        shutil.copy(ROOT / 'data' / name, work / 'data' / name)
    cwd = os.getcwd()
    os.chdir(work)
    g = {'__name__': 'notebook', 'display': print}    # display() exists only inside Jupyter
    try:
        exec("import matplotlib\nmatplotlib.use('Agg')", g)
        for i, src in enumerate(cells):
            exec(compile(src, f'02_train_models.ipynb, code cell {i}', 'exec'), g)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)

    with open(HERE / 'predictions.pkl', 'wb') as f:
        pickle.dump({k: g[k] for k in KEEP}, f)
    print('Wrote', HERE / 'predictions.pkl')


if __name__ == '__main__':
    main()

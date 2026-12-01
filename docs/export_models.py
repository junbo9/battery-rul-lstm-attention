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

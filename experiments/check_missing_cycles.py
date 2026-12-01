# --- Check: how many per-cycle capacities were filled with the whole-record median,
# --- and how much EFC used so far changes if only earlier cycles are used for the fill.
# Run after the first cells of 01_build_dataset.ipynb (imports, constants and helper functions).
valid = pd.read_csv(VALID_CELLS, header=None, dtype=str).values.ravel()
valid = [v.strip() for v in valid if isinstance(v, str) and re.fullmatch(r'G\d+C\d+', v.strip())]
rpt_paths, cyc_paths = json_paths('RPT_json'), json_paths('Cycling_json')
todo = [c for c in valid if c in rpt_paths and c in cyc_paths]

def efc_at_tests(q, t_cyc, t_rpt):
    keep = t_cyc.notna().values
    qq, tt = q.values[keep], t_cyc.values[keep]
    order = np.argsort(tt)
    qq, tt = qq[order], tt[order]
    return np.concatenate([[0.0], np.cumsum(qq)])[np.searchsorted(tt, t_rpt)] / RATED_AH

report = []
for n_done, cell in enumerate(todo, 1):
    rpt, cyc = load_json(rpt_paths[cell]), load_json(cyc_paths[cell])
    cap, t_rpt = to_num(rpt['capacity_discharge_C_5']), to_time(rpt['start_stop_time']['start'])
    n = min(len(cap), len(t_rpt))
    ok = (cap[:n].notna() & t_rpt[:n].notna()).values
    t_rpt = t_rpt[:n].values[ok]

    q_all, t_cyc = to_num(cyc['capacity_discharge']), to_time(cyc['time_series_discharge']['start'])
    n = min(len(q_all), len(t_cyc))
    q, t = q_all[:n].reset_index(drop=True), t_cyc[:n].reset_index(drop=True)
    filled = int((q.isna() & t.notna()).sum())     # capacity missing but cycle kept: filled with the median
    dropped = int(t.isna().sum())                   # no start time: the cycle is not counted in EFC
    change = 0.0
    if filled:
        whole = q.fillna(q_all.median())                                  # what the notebook does now
        earlier = q.expanding().median().shift(1)                         # median of earlier cycles only
        causal = q.fillna(earlier).fillna(q.dropna().iloc[:10].median())
        change = float(np.max(np.abs(efc_at_tests(whole, t, t_rpt) - efc_at_tests(causal, t, t_rpt))))
    report.append({'cell': cell, 'cycles': n, 'filled': filled, 'dropped': dropped, 'max_efc_change': round(change, 3)})
    del rpt, cyc
    gc.collect()
    if n_done % 25 == 0:
        print(f'  {n_done}/{len(todo)} done')

check = pd.DataFrame(report)
print('Cycles filled with the median:', check['filled'].sum(), 'in', (check['filled'] > 0).sum(), 'cells')
print('Cycles without a start time (not counted in EFC):', check['dropped'].sum(), 'in', (check['dropped'] > 0).sum(), 'cells')
print('Largest change in EFC used so far at any test:', check['max_efc_change'].max(), 'EFC')
print(check[(check['filled'] > 0) | (check['dropped'] > 0)].to_string(index=False))

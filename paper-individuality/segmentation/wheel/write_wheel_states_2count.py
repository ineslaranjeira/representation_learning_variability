"""
The paper's wheel states, frame by frame, in the format syllable_pipeline reads (WHEEL_SEGMENTATION = 'movement2count').

Movement types: wheel_k_selection_2count with WHEEL_FIT_COHORT = 'all' (2-count detector, task movements, K = 10 GMM
fitted on all 332 sessions of the paper's syllable file / 101 mice, as the paw states), labelled on the same sessions.
For every 60 Hz frame of the session's design matrix (data/design_matrices/design_matrix_<eid>_<mouse>, Bin):
    0 = not inside a task movement (onset..offset, no padding; encoder-jump artefacts count as still)
    K_WHEEL = 11: 1 + type                                     (W1..W10, numbered by median peak speed)
    K_WHEEL = 21: 1 + 2 * type + CCW                           (direction = sign of the movement's FIRST half, + = CCW
                                                                = reports a right stimulus)
Written as data/wheel_movement_states_2count/most_likely_states_<K_WHEEL>_<mouse><eid>.npy = [states, Bin] (the
layout of wheel_movement_clusters.write_states), plus states_info.json (names, colours, model, date).

    python write_wheel_states_2count.py            # label (if needed) + write both sets
    python write_wheel_states_2count.py syllables  # + syllable_pipeline states files and 10-bin syllables, both sets
"""
import os
os.environ['WHEEL_DETECTOR'] = '2count'
os.environ.setdefault('WHEEL_FIT_COHORT', 'all')      # the paper's fit: all 332 sessions
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import json
import pathlib
from datetime import date
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
PI = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # segmentation
import wheel_k_selection_2count as wk     # noqa: E402

K = 10
OUT = PI / 'data' / 'wheel_movement_states_2count'
K_WHEELS = {11: False, 21: True}          # K_WHEEL -> directed


def _write_one(mouse, eid, overwrite=False):
    files = {kw: OUT / f'most_likely_states_{kw}_{mouse}{eid}.npy' for kw in K_WHEELS}
    if all(f.exists() for f in files.values()) and not overwrite:
        return 'cached'
    if not (wk.LABEL_DIR / f'labels_K{K}_{eid}_{mouse}.pqt').exists():
        return 'no labels'
    t, _ = wk.session_wheel(mouse, eid)
    for kw, directed in K_WHEELS.items():
        _, st = wk.frame_states(mouse, eid, K, directed=directed, t=t)
        np.save(files[kw], np.array([st, t]))
    return 'ok'


def info():
    import paper_style as ps
    import wheel_movement_clusters as wmc
    L = wk.load_labels(K)
    peak = L[L[f'c{K}'] >= 0].groupby(f'c{K}').peak.median().reindex(range(K)).to_numpy()
    names = [f'W{c + 1}' for c in range(K)]
    directed = list(ps.state_palette(np.log(np.repeat(peak, 2)), gap=-wmc.CHROMA_SCALE * np.tile([-1, 1], K),
                                     hues=wmc.WHEEL_HUES))
    return {'date': date.today().isoformat(), 'model': str(wk.RES_DIR / f'gmm_K{K}.pkl'), 'detector': '2count',
            'still_color': '#ECECEC', 'median_peak_rad_s': [float(p) for p in peak],
            '11': {'names': ['still'] + names},
            '21': {'names': ['still'] + [f'{n} {d}' for n in names for d in ('CW', 'CCW')], 'colors': directed},
            'note': 'colours of 21: lightness = vigor rank, teal = CW (reports left), orange = CCW (reports right)'}


def write_all(n_jobs=8, overwrite=False):
    OUT.mkdir(parents=True, exist_ok=True)
    print('labels:', wk.label_all(K, n_jobs=n_jobs, overwrite=overwrite).to_dict(), flush=True)
    c = wk.sessions()
    r = Parallel(n_jobs=n_jobs)(delayed(_write_one)(m, e, overwrite) for m, e in zip(c.mouse, c.eid))
    (OUT / 'states_info.json').write_text(json.dumps(info(), indent=1))
    return pd.Series(r).value_counts()


def syllables(k_wheel, n_jobs=4):
    import syllable_pipeline as sp
    cfg = sp.resolve('proficient', 'both_paws', 'own', 'standard', k=8, wheel=True, k_wheel=k_wheel,
                     wheel_segmentation='movement2count', wheel_binning='separate')
    sessions = sp.sessions_with_inputs(cfg)
    print(sp.describe(cfg))
    print(f'{len(sessions)} sessions with all their states', flush=True)
    print(sp.run_states(cfg, sessions, n_jobs=n_jobs, overwrite=True))
    syl = sp.run_syllables(cfg, sessions, 10, n_jobs=n_jobs)
    path = sp.output_name(cfg, 'syllables', 10)
    syl.to_parquet(path, compression='gzip')
    print(f'{len(syl)} rows -> {path}', flush=True)


if __name__ == '__main__':
    assert wk.FIT_COHORT == 'all'
    print(write_all(overwrite='overwrite' in sys.argv))
    if 'syllables' in sys.argv:
        for kw in K_WHEELS:
            syllables(kw)

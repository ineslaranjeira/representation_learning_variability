"""
K = 6 wheel states (2-count detector, fitted on all 332 sessions), two variants, for the LDA comparison with K = 10:

    flipped  (WHEEL_SEGMENTATION = 'movement2count', same folder as the K = 10 sets, K_WHEEL 7 / 13)
             GMM on sign-ALIGNED shapes (wheel_k_selection_2count_all/gmm_K6.pkl);
             K_WHEEL = 7: 1 + type;  K_WHEEL = 13: 1 + 2 * type + CCW, direction = sign of the FIRST half
    signed   (WHEEL_SEGMENTATION = 'movement2count_signed', data/wheel_movement_states_2count_signed/, K_WHEEL 7 / 13)
             GMM on SIGNED shapes, as the old wheel13 (gmm_K6_signed.pkl, compare_wheel13.fit_signed);
             K_WHEEL = 13: 1 + 2 * type + CCW, direction = sign of the WHOLE movement (balance)

Frames: 0 = not inside a task movement (onset..offset), as write_wheel_states_2count.

    python write_wheel_states_k6.py                 # labels + states files
    python write_wheel_states_k6.py syllables       # + syllable_pipeline states files and 10-bin syllables
"""
import os
os.environ['WHEEL_DETECTOR'] = '2count'
os.environ['WHEEL_FIT_COHORT'] = 'all'
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # segmentation
import wheel_k_selection_2count as wk      # noqa: E402
import compare_wheel13 as cw               # noqa: E402

OUT = {'flipped': wk.PI / 'data' / 'wheel_movement_states_2count',
       'signed': wk.PI / 'data' / 'wheel_movement_states_2count_signed'}
SEG = {'flipped': 'movement2count', 'signed': 'movement2count_signed'}
BUILD = [('flipped', 7), ('flipped', 13), ('signed', 13)]


def _signed_labels(mouse, eid, m):
    """labels_S6_<eid>_<mouse>.pqt: the K = 10 label file's movements with the signed K = 6 type (s6)."""
    out = wk.LABEL_DIR / f'labels_S6_{eid}_{mouse}.pqt'
    if out.exists():
        return pd.read_parquet(out)
    d = pd.read_parquet(wk.LABEL_DIR / f'labels_K10_{eid}_{mouse}.pqt').drop(columns='c10')
    d['s6'] = -1
    ok = ~d.artefact.to_numpy()
    if ok.any():
        S = wk.session_shapes(mouse, eid)[np.flatnonzero(ok)]      # rows = positions in the labels file
        d.loc[ok, 's6'] = cw.predict_signed(m, S, d.duration.to_numpy()[ok])
    d.to_parquet(out)
    return d


def _fill(t, L, st):
    out = np.zeros(len(t), int)
    for on, off, s in zip(L.onset.to_numpy(), L.offset.to_numpy(), st):
        i0, i1 = np.searchsorted(t, [on, off])
        out[i0:i1] = s
    return out


def _write_one(mouse, eid, m_signed):
    t, _ = wk.session_wheel(mouse, eid)
    L = pd.read_parquet(wk.LABEL_DIR / f'labels_K6_{eid}_{mouse}.pqt')
    L = L[L.in_task]
    np.save(OUT['flipped'] / f'most_likely_states_7_{mouse}{eid}.npy', np.array([_fill(t, L, L.c6 + 1), t]))
    np.save(OUT['flipped'] / f'most_likely_states_13_{mouse}{eid}.npy',
            np.array([_fill(t, L, wk.movement_state(L.c6, L.direction)), t]))
    S = _signed_labels(mouse, eid, m_signed)
    S = S[S.in_task]
    np.save(OUT['signed'] / f'most_likely_states_13_{mouse}{eid}.npy',
            np.array([_fill(t, S, wk.movement_state(S.s6, S.balance)), t]))
    return 'ok'


def write_all(n_jobs=8):
    for d in OUT.values():
        d.mkdir(parents=True, exist_ok=True)
    print('labels K6:', wk.label_all(6, n_jobs=n_jobs).to_dict(), flush=True)
    m = cw.fit_signed(6)
    c = wk.sessions()
    return pd.Series(Parallel(n_jobs=n_jobs)(delayed(_write_one)(mo, e, m) for mo, e in zip(c.mouse, c.eid))).value_counts()


def syllables(variant, k_wheel, n_jobs=4):
    import syllable_pipeline as sp
    cfg = sp.resolve('proficient', 'both_paws', 'own', 'standard', k=8, wheel=True, k_wheel=k_wheel,
                     wheel_segmentation=SEG[variant], wheel_binning='separate')
    sessions = sp.sessions_with_inputs(cfg)
    print(sp.describe(cfg))
    print(f'{len(sessions)} sessions with all their states', flush=True)
    print(sp.run_states(cfg, sessions, n_jobs=n_jobs, overwrite=True))
    syl = sp.run_syllables(cfg, sessions, 10, n_jobs=n_jobs)
    path = sp.output_name(cfg, 'syllables', 10)
    syl.to_parquet(path, compression='gzip')
    print(f'{len(syl)} rows -> {path}', flush=True)


if __name__ == '__main__':
    print(write_all())
    if 'syllables' in sys.argv:
        for v, kw in BUILD:
            syllables(v, kw)

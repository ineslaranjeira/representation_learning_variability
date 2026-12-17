"""
Agreement (ARI) between the old wheel13 states (one 6-cluster GMM on SIGNED shapes of Alyx movements x whole-movement
direction) and 2-count options, frame by frame on the 60 Hz design-matrix grid, before rerunning the pipeline:

    new K = 6  : GMM on sign-ALIGNED shapes (wheel_k_selection_2count_all/gmm_K6.pkl), x first-half direction
                 (and x whole-movement direction, for reference)
    new K = 10 : the current paper candidate (gmm_K10.pkl), x first-half direction
    signed K = 6 : a GMM on the SIGNED (not flipped) 2-count shapes, as wheel13 was fitted (own PCA 95 % + log duration,
                 same pool; gmm_K6_signed.pkl), x whole-movement direction -- isolates the effect of flipping

The two segmentations detect movements differently, so ARI is computed on the frames that are inside a movement in BOTH
(undirected: clusters only; directed: cluster x direction), plus the overlap of 'moving' itself.

    python compare_wheel13.py [n_sessions]   -> prints the table; data/wheel_k_selection_2count_all/compare_wheel13.csv
"""
import os
os.environ['WHEEL_DETECTOR'] = '2count'
os.environ['WHEEL_FIT_COHORT'] = 'all'
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pickle
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # segmentation
import wheel_k_selection_2count as wk      # noqa: E402

OLD = wk.PI / 'data' / 'wheel_movement_states'
SIGNED = wk.RES_DIR / 'gmm_K6_signed.pkl'


def fit_signed(k=6):
    """GMM on the signed shapes of pool 0 (no flipping): features = PCA 95 % of the signed shapes + log duration."""
    if SIGNED.exists():
        with open(SIGNED, 'rb') as f:
            return pickle.load(f)
    S0, P0 = wk.load_pool(0)
    d0 = P0.duration.to_numpy()
    fm = wk.wseg.features_fit(S0, d0)
    F = wk.wseg.features(fm, S0, d0)
    gm = wk.wseg.fit_gmm(F, k)
    order = wk.wseg.order_by_peak(gm.predict(F), P0.peak.to_numpy(), k)
    m = dict(gm=gm, fm=fm, order=order, k=k, signed=True)
    with open(SIGNED, 'wb') as f:
        pickle.dump(m, f)
    return m


def predict_signed(m, S, duration):
    return m['order'][m['gm'].predict(wk.wseg.features(m['fm'], S, np.asarray(duration)))]


def _one(mouse, eid, models):
    f = OLD / f'most_likely_states_13_{mouse}{eid}.npy'
    if not f.exists():
        return None
    old, t = np.load(f)
    old = old.astype(np.int8)
    d = pd.read_parquet(wk.LABEL_DIR / f'labels_K10_{eid}_{mouse}.pqt')
    d = d[d.in_task].reset_index(drop=True)
    S = wk.session_shapes(mouse, eid)[wk.shape_rows(mouse, eid, d.movement)]
    lab = {k: (predict_signed(m, S, d.duration.to_numpy()) if k == 's6' else wk.wseg.predict(m, S, d.duration.to_numpy()))
           for k, m in models.items()}
    whole = (d.balance > 0).astype(int).to_numpy()
    first = (d.direction > 0).astype(int).to_numpy()
    frames = {}
    for name, c, dr in [('K6', lab[6], None), ('K6_first', lab[6], first), ('K6_whole', lab[6], whole),
                        ('K10', lab[10], None), ('K10_first', lab[10], first),
                        ('S6', lab['s6'], None), ('S6_whole', lab['s6'], whole)]:
        st = np.zeros(len(t), np.int8)          # int8: ~90 M frames x 8 sets must fit in memory
        v = 1 + (c if dr is None else 2 * c + dr)
        for on, off, s in zip(d.onset.to_numpy(), d.offset.to_numpy(), v):
            i0, i1 = np.searchsorted(t, [on, off])
            st[i0:i1] = s
        frames[name] = st
    return dict(mouse=mouse, eid=eid, old=old, **frames)


def run(n_sessions=None, n_jobs=8):
    from sklearn.metrics import adjusted_rand_score as ari
    c = wk.sessions()
    if n_sessions:
        c = c.sample(n_sessions, random_state=0)
    models = {k: wk.load_model(k) for k in (6, 10)}
    models['s6'] = fit_signed(6)
    print('signed K=6 clusters: share / median peak / CCW share on pool 0:', flush=True)
    S0, P0 = wk.load_pool(0)
    l0 = predict_signed(models['s6'], S0, P0.duration)
    print(pd.DataFrame({'share': pd.Series(l0).value_counts(normalize=True).sort_index(),
                        'peak': P0.peak.groupby(l0).median(),
                        'CCW_share_whole': pd.Series(wk.wseg.wmc.balance(S0) > 0).groupby(l0).mean()}).round(2).to_string(), flush=True)
    out = [o for o in Parallel(n_jobs=n_jobs)(delayed(_one)(m, e, models) for m, e in zip(c.mouse, c.eid)) if o]
    old = np.concatenate([o['old'] for o in out])
    old_c = np.where(old > 0, (old - 1) // 2 + 1, 0)            # wheel13 -> its 6 clusters (wheel7 numbering)
    rows = []
    for name in ('K6', 'K6_first', 'K6_whole', 'K10', 'K10_first', 'S6', 'S6_whole'):
        new = np.concatenate([o[name] for o in out])
        both = (old > 0) & (new > 0)
        ref = old if name.endswith(('first', 'whole')) else old_c
        rows.append(dict(new=name, old='wheel13 (12 directed)' if ref is old else 'wheel13 clusters (6)',
                         ARI_moving_in_both=ari(ref[both], new[both]),
                         ARI_all_frames=ari(ref, new),
                         frac_old_moving_also_new=both.sum() / (old > 0).sum(),
                         frac_new_moving_also_old=both.sum() / (new > 0).sum()))
    # direction alone: old whole-movement direction vs each new rule, on frames moving in both
    od = np.where(old > 0, (old - 1) % 2, -1)
    for name in ('K6_first', 'K6_whole'):
        new = np.concatenate([o[name] for o in out]); nd = np.where(new > 0, (new - 1) % 2, -1)
        m = (od >= 0) & (nd >= 0)
        rows.append(dict(new=f'direction only ({name.split("_")[1]})', old='wheel13 direction (whole)',
                         agreement=np.mean(od[m] == nd[m])))
    R = pd.DataFrame(rows)
    R.to_csv(wk.RES_DIR / 'compare_wheel13.csv', index=False)
    print(f'{len(out)} sessions, {len(old):,} frames')
    return R


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    print(run(int(sys.argv[1]) if len(sys.argv) > 1 else None).round(3).to_string(index=False))

"""
Wheel movement types from K-MEANS (K = 10) on exactly the GMM's features (wheel_k_selection_2count: sign-aligned shapes,
PCA 95 % + log duration, z-scored; pool seed 0, 1500 movements per mouse), for the GMM-vs-k-means comparison in
1_segmentation/wheel_states_K10_kmeans.ipynb. Clusters numbered by median peak speed, as the GMM's.

    python wheel_kmeans_states.py
    -> data/wheel_k_selection_2count/kmeans_K10.pkl
       data/wheel_k_selection_2count/labels/labels_K10_<eid>_<mouse>.pqt gains a column km10
"""
import os
os.environ['WHEEL_DETECTOR'] = '2count'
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
import wheel_k_selection_2count as wk     # noqa: E402

K = 10
N_INIT = 10
PATH = wk.RES_DIR / f'kmeans_K{K}.pkl'


def fit():
    from sklearn.cluster import KMeans
    wseg = wk.wseg
    S0, P0 = wk.load_pool(0)
    SA0, d0 = wseg.align(S0), P0.duration.to_numpy()
    fm = wk.load_model(K)['fm']                         # the GMM's feature map: same features
    F = wseg.features(fm, SA0, d0)
    km = KMeans(K, n_init=N_INIT, random_state=0).fit(F)
    order = wseg.order_by_peak(km.labels_, P0.peak.to_numpy(), K)
    with open(PATH, 'wb') as f:
        pickle.dump(dict(km=km, fm=fm, order=order, k=K), f)


def _label_one(mouse, eid):
    f = wk.LABEL_DIR / f'labels_K{K}_{eid}_{mouse}.pqt'
    d = pd.read_parquet(f)
    with open(PATH, 'rb') as fh:
        M = pickle.load(fh)
    S = wk.session_shapes(mouse, eid)
    lab = np.full(len(d), -1, int)
    ok = ~d.artefact.to_numpy()
    if ok.any():
        F = wk.wseg.features(M['fm'], wk.wseg.align(S[ok]), d.duration.to_numpy()[ok])
        lab[ok] = M['order'][M['km'].predict(F)]
    d[f'km{K}'] = lab
    d.to_parquet(f)
    return 'ok'


def label_all(n_jobs=8):
    c = wk.sessions()          # the fit cohort (WHEEL_FIT_COHORT)
    return pd.Series(Parallel(n_jobs=n_jobs)(delayed(_label_one)(m, e) for m, e in zip(c.mouse, c.eid))).value_counts()


if __name__ == '__main__':
    fit()
    print(label_all())

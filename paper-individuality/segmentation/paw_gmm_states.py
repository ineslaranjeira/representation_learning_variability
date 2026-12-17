"""
Paw states from the Gaussian mixture of paw_gmm_prototype (K = 8, full covariance, raw scale = the production features),
labelled on every frame of every proficient session, next to the production k-means states -- for
1_segmentation/paw_states_gmm_K8.ipynb.

Model: data/paw_gmm_prototype/k8_raw_gmm.pkl (fitted on pool A: 600 frames per session of the 3.2 uniform subsample,
PCA 95 % of the standardised training frames). States are renumbered BY VIGOR as the production states
(wavelet_clusters.fit_states: mean standardised power of the training frames in the state, 0 = stillest).

Labelling = wavelet_clusters.label_session with the GMM in place of the nearest centroid: the session's own full-session
stats (NORM = 'session'), the training PCA, then gm.predict / predict_proba.

    python paw_gmm_states.py [--n-jobs 8]
    -> data/paw_gmm_prototype/states_K8/gmm_states_<eid>_<mouse>.npz  (states, max_post (float16), bins)
       data/paw_gmm_prototype/states_K8/order.npy                      (GMM component -> vigor state)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pickle
import argparse
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
PI = HERE.parent
sys.path.insert(0, str(HERE))
import wavelet_clusters as wc            # noqa: E402
import paw_k_sweep as pk                 # noqa: E402

K = 8
OUT = PI / 'data' / 'paw_gmm_prototype'
STATES = OUT / f'states_K{K}'
PROD_DIR = wc.DATA + wc.states_dir_name(pk.VAR, pk.LOG, pk.NORM)      # production k-means states (vigor-numbered)


def load_model():
    with open(OUT / f'k{K}_raw_gmm.pkl', 'rb') as f:
        return pickle.load(f)


def standardiser():
    tags, subs, eps = wc.load_subsamples(pk.VAR, pk.SETS)
    T = wc.training_frames(pk.VAR, pk.SETS, tags, subs, eps, pk.LOG, pk.NORM, pk.BALANCE, pk.SEED)
    return tags['proficient'], T


def vigor_order(M, T):
    """GMM component -> vigor state (0 = lowest mean standardised power of its pool frames), as fit_states."""
    X = T.X_train[M['pool']]
    power = np.array([X[M['lab'] == c].mean() for c in range(K)])
    order = np.argsort(power)                       # state s = component order[s]
    return np.argsort(order)                        # component -> state


def _one(tag, std, pca, n_pc, gm, comp2state, overwrite=False):
    f = STATES / f'gmm_states_{tag}.npz'
    if f.exists() and not overwrite:
        return 'cached'
    raw, bins, valid = wc.load_session('proficient', pk.VAR, tag)
    P = pca.transform(std.standardise(raw, std.full_stats(raw)))[:, :n_pc]
    post = gm.predict_proba(P)
    np.savez(f, states=comp2state[post.argmax(1)], max_post=post.max(1).astype(np.float16), bins=bins)
    return 'ok'


def label_all(n_jobs=8, overwrite=False):
    STATES.mkdir(parents=True, exist_ok=True)
    M = load_model()
    tags, T = standardiser()
    comp2state = vigor_order(M, T)
    np.save(STATES / 'order.npy', comp2state)
    r = Parallel(n_jobs=n_jobs, verbose=2)(delayed(_one)(t, T.std, M['pca'], M['n_pc'], M['model'], comp2state, overwrite)
                                           for t in tags)
    return pd.Series(r).value_counts()


# ------------------------------------------------------------------------------------------------
# Loading (for the notebook)
# ------------------------------------------------------------------------------------------------
def tags():
    return sorted(f[len('gmm_states_'):-4] for f in os.listdir(STATES) if f.startswith('gmm_states_'))


def session_states(tag):
    """-> DataFrame per valid frame: Bin, gmm (state), max_post, kmeans (production state, same frames)."""
    z = np.load(STATES / f'gmm_states_{tag}.npz')
    d = pd.DataFrame({'Bin': z['bins'], 'gmm': z['states'], 'max_post': z['max_post'].astype(float)})
    eid, mouse = tag[:36], tag[37:]
    p = np.load(PROD_DIR + f'most_likely_states_{K}_{mouse}{eid}.npy')
    km = pd.Series(p[0], index=p[1])
    d['kmeans'] = km.reindex(d.Bin.to_numpy()).to_numpy()
    return d


def session_paw(tag):
    """Raw paw x / y positions and the 20 wavelet features of one session (all frames)."""
    return wc.load_frame('proficient', pk.VAR, tag, extra=('l_paw_x', 'r_paw_x', 'l_paw_y', 'r_paw_y'))


EPOCHS = ['Pre-quiescence', 'Quiescence', 'Choice', 'ITI']


def run_lengths(s):
    """(state, length in frames) of every run of a state sequence."""
    s = np.asarray(s)
    cut = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    return s[cut[:-1]], np.diff(cut)


def session_summary(tag):
    """Per session, for GMM and k-means: frame occupancy, occupancy per paper epoch, median run length (frames) per
    state, the GMM x k-means contingency counts, and the GMM's mean max posterior per state."""
    sys.path.insert(0, str(PI / 'vigor' / 'movement_params'))
    import ld1_wheel_params as lwp
    d = session_states(tag)
    d = d[np.isfinite(d.kmeans)]
    eid, mouse = tag[:36], tag[37:]
    out = dict(tag=tag, eid=eid, mouse=mouse, n=len(d))
    for m in ('gmm', 'kmeans'):
        s = d[m].to_numpy().astype(int)
        out[f'occ_{m}'] = np.bincount(s, minlength=K) / len(s)
        rs, rl = run_lengths(s)          # over valid frames (gaps of invalid tracking frames are not split)
        out[f'run_{m}'] = np.array([np.median(rl[rs == k]) if (rs == k).any() else np.nan for k in range(K)])
    out['cont'] = pd.crosstab(d.gmm, d.kmeans).reindex(index=range(K), columns=range(K), fill_value=0).to_numpy()
    out['post'] = d.groupby('gmm').max_post.mean().reindex(range(K)).to_numpy()
    trf = PI / 'data' / 'design_matrices' / f'session_trials_{eid}_{mouse}'
    if trf.exists():
        ep = lwp.assign_epoch(d.Bin.to_numpy(), lwp.epoch_bounds(pd.read_parquet(trf).reset_index(drop=True)))
        for m in ('gmm', 'kmeans'):
            out[f'ep_{m}'] = np.array([np.bincount(d[m].to_numpy()[ep == e].astype(int), minlength=K) / max((ep == e).sum(), 1)
                                       for e in EPOCHS])
    return out


def summaries(n_jobs=8):
    return Parallel(n_jobs=n_jobs)(delayed(session_summary)(t) for t in tags())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    a = ap.parse_args()
    print(label_all(a.n_jobs))

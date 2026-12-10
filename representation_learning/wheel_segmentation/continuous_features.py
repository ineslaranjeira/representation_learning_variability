"""
Session description from continuous movement properties instead of movement types (representation_learning/
wheel_segmentation/; analysis in 10_continuous_feature_pca.ipynb). Independent of the clustering, so it can be computed
for both detector versions side by side (8-count = current segmentation, 2-count = finer detector).

Per session, movements inside the trials (encoder artefacts dropped), per trial epoch (pre-stim, response,
post-feedback; a movement belongs to the epoch its onset falls in):
    rate_<ep>        movements per trial
    dur_<ep>         median log10 duration (s)
    peak_<ep>        median log10 peak speed (rad/s)
    speed_<ep>       median log10 mean speed (mean |velocity| over the movement itself, rad/s)
    travel_<ep>      median log10 travel (summed |displacement|, rad)
    rev_<ep>         mean reversals per movement (as in the segmentation: wiggles < 10 % of peak ignored)
    mono_<ep>        share of monotonic movements (no reversal)
    straight_<ep>    median net displacement / travel
and per session: pause_all (median log10 pause between consecutive movements) and pause_long (median log10 pause
among pauses > 1 s, the between-bout pause of the sampler).

    features(detector)        one row per cohort session (cached per detector in segmentation<suffix>/)
    weighted_pca(T, cols)     the session PCA of 4_session_wheel_pca (equal weight per mouse x stage, z-scored,
                              signs = increasing along training) on any feature set
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import wheel_cohort as wc               # noqa: E402
import wheel_segmentation as wseg       # noqa: E402

SUFFIX = {'8count': '', '2count': '_2count'}
EPS = {'pre-stim': 'pre', 'response': 'resp', 'post-feedback': 'post'}
PER_EPOCH = ['rate', 'dur', 'peak', 'speed', 'travel', 'rev', 'mono', 'straight']
FEATS = [f'{f}_{e}' for f in PER_EPOCH for e in EPS.values()] + ['pause_all', 'pause_long']
LABELS = {'rate': 'movements per trial', 'dur': 'duration', 'peak': 'peak speed', 'speed': 'mean speed',
          'travel': 'travel', 'rev': 'reversals', 'mono': 'share monotonic', 'straight': 'net / travel',
          'pause_all': 'pause (all)', 'pause_long': 'pause > 1 s'}


def shapes_dir(detector):
    return wseg.ws.TRAIN_DIR / 'wheel_segmentation' / f'shapes{SUFFIX[detector]}'


def out_file(detector):
    return wc.co.OUT / 'wheel' / f'segmentation{SUFFIX[detector]}' / 'continuous_features.pqt'


def _reversals(S, frac=0.1):
    pk = np.abs(S).max(1, keepdims=True)
    sg = np.sign(np.where(np.abs(S) > frac * pk, S, 0))
    out = np.zeros(len(S), int)
    for i, s in enumerate(sg):
        s = s[s != 0]
        out[i] = int((np.diff(s) != 0).sum())
    return out


def _one(mouse, eid, detector):
    d = shapes_dir(detector)
    fs, fi = d / f'shapes_{eid}_{mouse}.npy', d / f'info_{eid}_{mouse}.pqt'
    if not fi.exists():
        return None
    info = pd.read_parquet(fi)
    if not len(info):
        return None
    S = np.load(fs)
    n_tr = int(info.trial.max()) + 1
    keep = ((info.peak < wseg.MAX_PEAK) & (info.trial >= 0) & info.epoch.isin(list(EPS))).to_numpy()
    info, S = info[keep].reset_index(drop=True), S[keep]
    if len(info) < 10 or n_tr < 10:
        return None
    nt = S.shape[1]
    dur = info.duration.to_numpy()
    dt = (dur + 2 * wc.PAD) / nt
    pad = np.round(nt * wc.PAD / (dur + 2 * wc.PAD)).astype(int)
    idx = np.arange(nt)
    inside = (idx[None, :] >= pad[:, None]) & (idx[None, :] < nt - pad[:, None])
    travel = np.abs(S).sum(1) * dt
    m = pd.DataFrame(dict(epoch=info.epoch, dur=np.log10(dur), peak=np.log10(info.peak),
                          speed=np.log10((np.abs(S) * inside).sum(1) / inside.sum(1)), travel=np.log10(travel),
                          rev=_reversals(S), straight=np.abs(S.sum(1) * dt) / travel))
    m['mono'] = (m.rev == 0).astype(float)
    row = dict(eid=eid, mouse=mouse, n_moves=len(m), n_trials=n_tr)
    for ep, sh in EPS.items():
        x = m[m.epoch == ep]
        row[f'rate_{sh}'] = len(x) / n_tr
        for f in ('dur', 'peak', 'speed', 'travel', 'straight'):
            row[f'{f}_{sh}'] = x[f].median() if len(x) else np.nan
        row[f'rev_{sh}'] = x.rev.mean() if len(x) else np.nan
        row[f'mono_{sh}'] = x.mono.mean() if len(x) else np.nan
    on, off = np.sort(info.onset.to_numpy()), info.offset.to_numpy()[np.argsort(info.onset.to_numpy())]
    g = on[1:] - off[:-1]; g = g[g > 0]
    row['pause_all'] = np.log10(np.median(g)) if len(g) else np.nan
    row['pause_long'] = np.log10(np.median(g[g > 1])) if (g > 1).any() else np.nan
    return row


def features(detector='8count', overwrite=False, n_jobs=8):
    f = out_file(detector)
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = wc.cohort()
    rows = Parallel(n_jobs=n_jobs)(delayed(_one)(m, e, detector) for m, e in zip(c.mouse, c.eid))
    T = pd.DataFrame([r for r in rows if r is not None])
    f.parent.mkdir(parents=True, exist_ok=True)
    T.to_parquet(f)
    return T


def weighted_pca(T, cols, n_pc=6, position='position', groups=('subject', 'stage')):
    """Same procedure as wheel_cohort.session_pcs (4_session_wheel_pca) on T[cols]. Returns (scores DataFrame PC1..,
    loadings DataFrame cols x PC, explained-variance ratios)."""
    from scipy import stats
    X = T[cols].to_numpy(float)
    w = 1 / T.groupby(list(groups)).eid.transform('size').to_numpy(float); w /= w.sum()
    mu = np.nansum(X * w[:, None], 0) / np.sum(w[:, None] * np.isfinite(X), 0)
    X = np.where(np.isnan(X), mu, X)
    sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(0)); Z = (X - mu) / sd
    ev, V = np.linalg.eigh((Z * w[:, None]).T @ Z); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
    P = Z @ V[:, :n_pc]
    for i in range(n_pc):
        if stats.spearmanr(P[:, i], T[position])[0] < 0:
            P[:, i] *= -1; V[:, i] *= -1
    pcs = [f'PC{i + 1}' for i in range(n_pc)]
    return pd.DataFrame(P, columns=pcs, index=T.index), pd.DataFrame(V[:, :n_pc], index=cols, columns=pcs), ev / ev.sum()

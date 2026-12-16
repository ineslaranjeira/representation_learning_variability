"""
Encoding model of the neuromodulator signal per fibre and session, and a split of the relative pre-stimulus level
into event components (2_ach_contrast_components.ipynb).

Signal: isosbestic-corrected dF/F (%), 60 s rolling mean, 50 Hz, task period (nm_data.signal).
Regressors (raised-cosine basis, ridge, all fitted together):
    stim        stimulus onset, 0 to 1.5 s
    move_resp   response movement onset (first wheel onset after the stimulus, before feedback), -0.5 to 1.5 s
    move_other  all other wheel movement onsets, -0.5 to 1.5 s
    reward      correct feedback, 0 to 2.5 s
    error       error feedback, 0 to 2.5 s

Split: rel (pre-stimulus mean minus session mean) = sum over event types of
(component in the pre-stimulus windows minus component session mean) + the same for the residual.
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nm_data as nd            # noqa: E402
import nm_arousal as na         # noqa: E402

EVENTS = {'stim': (0., 1.5), 'move_resp': (-.5, 1.5), 'move_other': (-.5, 1.5), 'reward': (0., 2.5), 'error': (0., 2.5)}
NB = 10
ALPHA = 1.


def _basis(n_samples, nb=NB):
    x = np.linspace(0, np.pi * (nb - 1) / 2, n_samples)
    c = np.arange(nb) * np.pi / 2
    B = np.zeros((n_samples, nb))
    for k in range(nb):
        d = x - c[k]
        B[:, k] = np.where(np.abs(d) < np.pi, (np.cos(d) + 1) / 2, 0.)
    return B


def events(eid):
    tr = nd.trials(eid)
    st = tr.stimOn_times.to_numpy(float) if 'stimOn_times' in tr else np.full(len(tr), np.nan)
    gc = tr.goCue_times.to_numpy(float)
    st = np.where(np.isfinite(st) & (np.abs(st - gc) < .5), st, gc)
    fb = tr.feedback_times.to_numpy(float)
    ok = tr.feedbackType.to_numpy() > 0
    w = nd.wheel(eid)
    on, _ = na._moves(w['timestamps'], w['position'])
    j = np.searchsorted(on, st)
    resp = np.where((j < len(on)) & (on[np.minimum(j, len(on) - 1)] < fb), on[np.minimum(j, len(on) - 1)], np.nan)
    resp = resp[np.isfinite(resp)]
    other = on[~np.isin(on, resp)]
    return dict(stim=st[np.isfinite(st)], move_resp=resp, move_other=other,
                reward=fb[ok & np.isfinite(fb)], error=fb[~ok & np.isfinite(fb)]), st


def fit(eid):
    """-> list of dicts, one per fibre: r2, kernel mean / peak per event, and the split of rel."""
    from sklearn.linear_model import Ridge
    ev, st = events(eid)
    S, roi = nd.signal(eid, method='isosbestic', window_s=60.)
    t = S.times.to_numpy(); n = len(t); fs = nd.FS
    cols, blocks = [], {}
    for name, (a, b) in EVENTS.items():
        L = int(round((b - a) * fs)); B = _basis(L)
        X = np.zeros((n, NB))
        idx = np.searchsorted(t, ev[name] + a)
        for lag in range(L):
            i = idx + lag
            i = i[(i >= 0) & (i < n)]
            np.add.at(X, i, B[lag])
        blocks[name] = (len(cols) * 0 + sum(c.shape[1] for c in cols), X.shape[1], B)
        cols.append(X)
    X = np.hstack(cols)
    pre = np.zeros(n, bool)
    for s in st[np.isfinite(st)]:
        pre[np.searchsorted(t, s - .5):np.searchsorted(t, s)] = True
    out = []
    for col in roi.index:
        y = S[col].to_numpy()
        m = np.isfinite(y)
        r = Ridge(alpha=ALPHA).fit(X[m], y[m])
        yhat = r.predict(X)
        row = dict(eid=eid, col=col, roi=str(roi.loc[col, 'brain_region']), r2=r.score(X[m], y[m]),
                   rel=y[m & pre].mean() - y[m].mean())
        for name, (j0, k, B) in blocks.items():
            comp = X[:, j0:j0 + k] @ r.coef_[j0:j0 + k]
            kern = B @ r.coef_[j0:j0 + k]
            row[f'{name}_kmean'] = kern.mean(); row[f'{name}_kpeak'] = kern[np.argmax(np.abs(kern))]
            row[f'{name}_term'] = comp[m & pre].mean() - comp[m].mean()
            row[f'{name}_n'] = len(ev[name])
        res = y - yhat
        row['resid_term'] = res[m & pre].mean() - res[m].mean()
        out.append(row)
    return out


def _one(r):
    try:
        return [dict(x, subject=r.subject, day=r.day) for x in fit(r.eid)]
    except Exception as e:
        return [dict(eid=r.eid, subject=r.subject, day=r.day, error=f'{type(e).__name__}: {e}'[:200])]


def sessions(nm='ACh', days=(1, 2, 3, 4, 5), overwrite=False, n_jobs=8):
    f = nd.OUT / f'kernels_{nm}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    S = nd.session_table()
    S = S[(S.nm == nm) & S.day.isin(days) & S.has_signal & S.n_trials.notna()]
    S = S[[(nd.ALF / e / 'photometry.signal.pqt').exists() and (nd.ALF / e / '_ibl_wheel.position.npy').exists() for e in S.eid]]
    K = pd.DataFrame([x for xs in Parallel(n_jobs=n_jobs)(delayed(_one)(r) for r in S.itertuples()) for x in xs])
    K.to_parquet(f)
    return K

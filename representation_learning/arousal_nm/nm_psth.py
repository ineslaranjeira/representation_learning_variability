"""
Peri-event traces per trial and fibre (3_ach_psths.ipynb).

Signal: isosbestic-corrected dF/F (%), 60 s rolling mean (nm_data.signal). Traces from -1 to +2 s at 20 Hz around the
stimulus onset, the first movement (trials table firstMovement_times) and the feedback. Every trace is baseline-subtracted
with the same trial's mean in the 0.5 s before the stimulus, so the three alignments share one baseline.

    peri(eid)            -> (meta DataFrame: one row per trial x fibre, dict of arrays [rows x time] per alignment)
    sessions(nm, days)   all sessions of a neuromodulator, cached (OUT / psth_<nm>.pkl)
"""
import sys
import pathlib
import pickle
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nm_data as nd            # noqa: E402

TG = np.round(np.arange(-1., 2. + 1e-9, .05), 3)
ALIGN = ('stim', 'move', 'fb')


def peri(eid):
    tr = nd.trials(eid)
    st = tr.stimOn_times.to_numpy(float) if 'stimOn_times' in tr else np.full(len(tr), np.nan)
    gc = tr.goCue_times.to_numpy(float)
    st = np.where(np.isfinite(st) & (np.abs(st - gc) < .5), st, gc)
    fm = tr.firstMovement_times.to_numpy(float) if 'firstMovement_times' in tr else np.full(len(tr), np.nan)
    ev = dict(stim=st, move=fm, fb=tr.feedback_times.to_numpy(float))
    S, roi = nd.signal(eid, method='isosbestic', window_s=60.)
    t = S.times.to_numpy()
    metas, arrs = [], {a: [] for a in ALIGN}
    for col in roi.index:
        v = S[col].to_numpy(); ok = np.isfinite(v)
        f = lambda x: np.interp(x, t[ok], v[ok], left=np.nan, right=np.nan)
        base = np.array([np.nanmean(f(s + np.arange(-.5, 0, .02))) if np.isfinite(s) else np.nan for s in st])
        for a in ALIGN:
            e = ev[a]
            M = np.where(np.isfinite(e)[:, None], f(e[:, None] + TG[None, :]), np.nan)
            arrs[a].append(M - base[:, None])
        metas.append(pd.DataFrame(dict(eid=eid, col=col, roi=str(roi.loc[col, 'brain_region']), trial=np.arange(len(tr)),
                                       contrast_left=tr.contrastLeft.to_numpy(float), contrast_right=tr.contrastRight.to_numpy(float),
                                       choice=tr.choice.to_numpy(), correct=tr.feedbackType.to_numpy() > 0, rt=fm - st)))
    return pd.concat(metas, ignore_index=True), {a: np.vstack(x) for a, x in arrs.items()}


def sessions(nm='ACh', days=(1, 2, 3), overwrite=False):
    f = nd.OUT / f'psth_{nm}.pkl'
    if f.exists() and not overwrite:
        return pickle.load(open(f, 'rb'))
    S = nd.session_table()
    S = S[(S.nm == nm) & S.day.isin(days) & S.has_signal & S.n_trials.notna()]
    S = S[[(nd.ALF / e / 'photometry.signal.pqt').exists() for e in S.eid]]
    metas, arrs, errs = [], {a: [] for a in ALIGN}, []
    for r in S.itertuples():
        try:
            m, A = peri(r.eid)
        except Exception as e:
            errs.append((r.eid, f'{type(e).__name__}: {e}'[:200])); continue
        metas.append(m.assign(subject=r.subject, day=r.day))
        for a in ALIGN:
            arrs[a].append(A[a])
    out = (pd.concat(metas, ignore_index=True), {a: np.vstack(x) for a, x in arrs.items()}, errs)
    pickle.dump(out, open(f, 'wb'))
    return out

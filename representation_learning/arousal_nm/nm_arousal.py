"""
Pre-stimulus neuromodulator levels, movement and performance, training days 1-5 (1_baseline_arousal.ipynb).

Signals (nm_data.signal), per fibre, dF/F in %:
    'fast'  as the Bougrova / Pan default: 470 nm against its centred 60 s rolling mean (method 'paper')
    'slow'  isosbestic-corrected, against a 300 s rolling mean: keeps fluctuations up to a few minutes (the timescale
            of arousal states) while removing bleaching and the 415-shared (movement / haemodynamic) component
Neither is an absolute level: dF/F is relative to the fibre's own mean fluorescence (which includes background), so
levels are comparable within a session, not between mice.

    trial_table(eid, subject, day)  one row per trial (responded or not): stimulus onset (stimOn, else go cue), contrast,
                       choice, correct, log10 RT (first movement - stimulus), previous outcome, time since the previous
                       feedback; per fibre: pre-stimulus baseline (mean -0.5-0 s before the stimulus) in both signals,
                       feedback response in both signals (fb_fast: 470 only; fb_slow: isosbestic-corrected; 0.1-0.6 s
                       after feedback minus -0.3-0 s; sanity check: licking at reward moves the 415 channel too), mean raw
                       470 / 415 fluorescence over the task (raw470 / raw415, expression / background level);
                       wheel: onsets (8-count IBL detector, brainbox) in the 3 s before the stimulus, still at stimulus
    propensity(eid)    movement onsets per minute of stillness over the session (task period)
    sessions(overwrite)  both for every training day 1-5 session with photometry, cached (OUT / arousal_*.pqt)
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nm_data as nd            # noqa: E402

PRE = (-.5, 0.)
WHEEL_PRE_S = 3.
DT = .05


def _moves(t, p, counts=(8, 1.5)):
    import brainbox.behavior.wheel as wh
    th = wh.cm_to_rad(wh.samples_to_cm(np.array(counts, float), resolution=1024))
    pos, tt = wh.interpolate_position(t, p.astype(float), freq=1000)
    on, off, *_ = wh.movements(tt, pos, freq=1000, pos_thresh=th[0], pos_thresh_onset=th[1])
    o = np.argsort(on)
    return on[o], off[o]


def _win(t, v, ev, a, b):
    i0 = np.searchsorted(t, ev + a); i1 = np.searchsorted(t, ev + b)
    cs = np.r_[0, np.cumsum(np.nan_to_num(v))]
    n = i1 - i0
    out = np.where(n > 0, (cs[np.minimum(i1, len(v))] - cs[np.minimum(i0, len(v))]) / np.maximum(n, 1), np.nan)
    return np.where(np.isfinite(ev) & (ev + a > t[0]) & (ev + b < t[-1]), out, np.nan)


def trial_table(eid, subject, day, src=None):
    src = src or nd                 # any object with trials / wheel / signal / photometry (nm_data; dopamine/da_baseline)
    tr = src.trials(eid)
    st = tr.stimOn_times.to_numpy(float) if 'stimOn_times' in tr else np.full(len(tr), np.nan)
    gc = tr.goCue_times.to_numpy(float)
    st = np.where(np.isfinite(st) & (np.abs(st - gc) < .5), st, gc)
    fb = tr.feedback_times.to_numpy(float)
    c = np.nan_to_num(tr.contrastLeft.to_numpy(float)) + np.nan_to_num(tr.contrastRight.to_numpy(float))
    rt = tr.firstMovement_times.to_numpy(float) - st if 'firstMovement_times' in tr else np.full(len(tr), np.nan)
    prev_fb = np.r_[np.nan, fb[:-1]]
    T = pd.DataFrame(dict(subject=subject, day=day, eid=eid, trial=np.arange(len(tr)), stim=st, contrast=c,
                          choice=tr.choice.to_numpy(), correct=(tr.feedbackType.to_numpy() > 0).astype(float),
                          log_rt=np.log10(np.where((rt > 0) & (rt < 60), rt, np.nan)),
                          prev_correct=np.r_[np.nan, (tr.feedbackType.to_numpy()[:-1] > 0).astype(float)],
                          since_fb=st - prev_fb))
    w = src.wheel(eid)
    on, off = _moves(w['timestamps'], w['position'])
    T['pre_onsets'] = np.searchsorted(on, st) - np.searchsorted(on, st - WHEEL_PRE_S)
    k = np.searchsorted(on, st, side='right') - 1
    T['moving_at_stim'] = ((k >= 0) & (off[np.maximum(k, 0)] > st)).astype(float)
    for kind, kw in (('fast', dict(method='paper', window_s=60.)), ('slow', dict(method='isosbestic', window_s=300.))):
        S, roi = src.signal(eid, **kw)
        t = S.times.to_numpy()
        for col in roi.index:
            v = S[col].to_numpy()
            T[f'{col}|base_{kind}'] = _win(t, v, st, *PRE)
            T[f'{col}|fb_{kind}'] = _win(t, v, fb, .1, .6) - _win(t, v, fb, -.3, 0.)
    sig, _ = src.photometry(eid)
    ok = sig.valid if 'valid' in sig else sig.include if 'include' in sig else True
    task = sig.times.between(np.nanmin(st) - 60, np.nanmax(fb) + 60) & (ok.astype(bool) if not isinstance(ok, bool) else ok)
    for col in roi.index:
        a, b = (sig.loc[task & (sig.wavelength == w), col].to_numpy(float) for w in (470, 415))
        T[f'{col}|raw470'] = np.nanmean(a); T[f'{col}|raw415'] = np.nanmean(b)
    T.attrs['rois'] = {c: str(r) for c, r in roi.brain_region.items()}
    return T


def propensity(eid, src=None):
    src = src or nd
    tr = src.trials(eid)
    w = src.wheel(eid)
    on, off = _moves(w['timestamps'], w['position'])
    t0, t1 = np.nanmin(tr.intervals_0), np.nanmax(tr.feedback_times) + 2.5
    grid = np.arange(t0, t1, DT)
    k = np.searchsorted(on, grid, side='right') - 1
    still = ~((k >= 0) & (off[np.maximum(k, 0)] > grid))
    n_on = ((on >= t0) & (on < t1)).sum()
    return dict(minutes=(t1 - t0) / 60, onsets_per_min_still=n_on / (still.sum() * DT / 60),
                frac_moving=1 - still.mean())


def _one(r, src=None):
    try:
        T = trial_table(r.eid, r.subject, r.day, src)
        rois = T.attrs['rois']
        long = []
        for col, reg in rois.items():
            cols = [c for c in T if c.startswith(f'{col}|')]
            x = T.drop(columns=[c for c in T if '|' in c]).copy()
            for c in cols:
                x[c.split('|')[1]] = T[c].to_numpy()
            long.append(x.assign(fibre=f'{r.subject}|{col}', roi=reg))
        P = dict(eid=r.eid, subject=r.subject, day=r.day, **propensity(r.eid, src))
        return pd.concat(long, ignore_index=True), P, None
    except Exception as e:
        return None, None, dict(eid=r.eid, subject=r.subject, day=r.day, error=f'{type(e).__name__}: {e}'[:200])


def sessions(overwrite=False, n_jobs=8):
    fs = [nd.OUT / f'arousal_{n}.pqt' for n in ('trials', 'propensity', 'errors')]
    if all(f.exists() for f in fs[:2]) and not overwrite:
        return tuple(pd.read_parquet(f) for f in fs)
    from joblib import Parallel, delayed
    S = nd.session_table()
    S = S[(S.day <= 5) & S.has_signal & S.n_trials.notna()]
    S = S[[(nd.ALF / e / 'photometry.signal.pqt').exists() and (nd.ALF / e / '_ibl_wheel.position.npy').exists() for e in S.eid]]
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(r) for r in S.itertuples())
    T = pd.concat([a for a, _, _ in res if a is not None], ignore_index=True)
    P = pd.DataFrame([b for _, b, _ in res if b is not None])
    E = pd.DataFrame([c for _, _, c in res if c is not None] or [dict(eid=None, error=None)])
    for f, x in zip(fs, (T, P, E)):
        x.to_parquet(f)
    return T, P, E

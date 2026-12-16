"""
After the outcome: how soon does the mouse start its next wheel movement after a reward vs after an error?
Learning cohort, wheel sessions up to the trained date (representation_learning/movement_propensity/; session 1 in
1_feedback_next_movement.ipynb, over training days in 2_restart_over_training.ipynb).

Responded trials only (no-go trials left out: the mouse was not moving). Everything is measured from the feedback time
and CENSORED at the next stimulus onset (after it, a movement can be a response to the stimulus). The next stimulus is
never earlier than ~2.5 s after a reward and ~3 s after an error: the task timing differs (the stimulus stays on 1 s
after a reward, 2 s after an error, then the inter-trial interval and the quiescence period).

Almost every feedback falls inside a movement (the movement triggers it), so "the next movement" is split in two:
    stopping     is the wheel still moving at time t after feedback?  (p_moving)
    restarting   while the wheel is still, how often does a new movement start?  onset rate = movement onsets per
                 second of stillness (a hazard of starting to move; it does not depend on how long the mouse kept
                 moving before)

    T                       time grid (s from feedback, bins of DT)
    time_course(mouse, eid, det)   per outcome: in each bin, trials observed (before the next stimulus), trials moving,
                                   trials still, onsets from stillness
    trial_table(mouse, eid, det)   per trial: first new movement (lat: the ongoing one does not count), the end of the
                                   ongoing movement (carry), censoring time (cens), and in the window WIN the onsets
                                   from stillness (n_on) and the seconds still and observed (still_s); covariates:
                                   contrast, log10 RT, trial index, previous outcome, movement onsets/min in the 30 s
                                   before the stimulus (pre_rate)
    propensity(mouse, eid, det)    movement onsets per minute of stillness during the session, (a) everywhere and (b)
                                   OUTSIDE the 0 - WIN[1] s after every feedback, so that a mouse's movement propensity
                                   is not built from the post-outcome restarts it is compared with
    sessions(det, which)           the three tables for every session 1 (which='session1') or every training session
                                   (which='all', with the session's order = training session index) of the wheel
                                   cohort, cached per detector
    restart_rates(D, by)           onset rate from stillness in WIN = sum n_on / sum still_s per group
"""
import sys
import pathlib
import importlib.util
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
# learning_milestones/milestones.py by path: learning_overview/milestones.py has the same module name
if 'lm_milestones' in sys.modules:
    mm = sys.modules['lm_milestones']
else:
    _spec = importlib.util.spec_from_file_location('lm_milestones', HERE.parent / 'learning_milestones' / 'milestones.py')
    mm = importlib.util.module_from_spec(_spec)
    sys.modules['lm_milestones'] = mm
    _spec.loader.exec_module(mm)

OUT = mm.OUT.parent / 'movement_propensity'      # data/training/learning_cohort/movement_propensity
DT = .05
T = np.round(np.arange(-1., 4., DT), 3)        # bin starts
WIN = (.6, 2.5)                                # restart window: after the post-error movement has mostly ended,
                                               # before the earliest next stimulus
PRE_RATE_S = 30.


def _load(mouse, eid, det):
    tr = mm.session_trials(mouse, eid)
    d = pd.read_parquet(mm.label_dir(det) / f'labels_{eid}_{mouse}.pqt').sort_values('onset')
    d = d[~d.artefact]
    tr['next_stim'] = tr.stim_times.shift(-1)
    tr['prev_reward'] = (tr.feedbackType.shift(1) == 1).astype(float).where(tr.index > 0)
    t = tr[(tr.choice != 0) & tr.feedback_times.notna() & tr.stim_times.notna()]
    fb = t.feedback_times.to_numpy(float)
    cens = np.nan_to_num(t.next_stim.to_numpy(float) - fb, nan=np.inf)
    return t, fb, cens, d.onset.to_numpy(float), d.offset.to_numpy(float)


def _grid(fb, cens, on, off, edges):
    """moving at each bin start, onset within each bin from stillness, observed (bin start before censoring)."""
    tt = fb[:, None] + edges[None, :-1]
    k = np.searchsorted(on, tt, side='right') - 1
    moving = (k >= 0) & (off[np.maximum(k, 0)] > tt)
    k2 = np.searchsorted(on, fb[:, None] + edges[None, 1:], side='right') - 1
    onset = (k2 > k) & ~moving
    seen = edges[None, :-1] < cens[:, None]
    return moving, onset, seen


def time_course(mouse, eid, det=mm.DET):
    t, fb, cens, on, off = _load(mouse, eid, det)
    moving, onset, seen = _grid(fb, cens, on, off, np.r_[T, T[-1] + DT])
    rows = []
    for r in (True, False):
        s = (t.feedbackType == 1).to_numpy() == r
        rows.append(pd.DataFrame(dict(mouse=mouse, eid=eid, reward=r, t=T, n=seen[s].sum(0),
                                      moving=(moving & seen)[s].sum(0), still=(~moving & seen)[s].sum(0),
                                      onsets=(onset & seen)[s].sum(0))))
    return pd.concat(rows, ignore_index=True)


def trial_table(mouse, eid, det=mm.DET):
    t, fb, cens, on, off = _load(mouse, eid, det)
    i = np.searchsorted(on, fb, side='right')                   # first onset strictly after feedback
    nxt = np.where(i < len(on), on[np.minimum(i, len(on) - 1)], np.inf)
    prev = np.maximum(i - 1, 0)
    ongoing = (i > 0) & (off[prev] > fb)
    end = np.where(ongoing, off[prev], fb)
    edges = np.round(np.arange(WIN[0], WIN[1] + DT / 2, DT), 3)
    moving, onset, seen = _grid(fb, cens, on, off, edges)
    st = t.stim_times.to_numpy(float)
    pre = (np.searchsorted(on, st) - np.searchsorted(on, st - PRE_RATE_S)) / (PRE_RATE_S / 60)
    rt = (t.response_times - t.stim_times).to_numpy(float)
    return pd.DataFrame(dict(
        mouse=mouse, eid=eid, trial=t.index.to_numpy(), reward=(t.feedbackType == 1).to_numpy(),
        contrast=np.nan_to_num(t.contrastLeft.to_numpy(float)) + np.nan_to_num(t.contrastRight.to_numpy(float)),
        log_rt=np.log10(np.clip(rt, 1e-3, None)), prev_reward=t.prev_reward.to_numpy(), pre_rate=pre,
        ongoing=ongoing, carry=end - fb, lat=nxt - fb, cens=cens,
        n_on=(onset & seen).sum(1), still_s=(~moving & seen).sum(1) * DT))


def propensity(mouse, eid, det=mm.DET):
    tr = mm.session_trials(mouse, eid)
    d = pd.read_parquet(mm.label_dir(det) / f'labels_{eid}_{mouse}.pqt').sort_values('onset')
    d = d[~d.artefact & (d.trial >= 0)]
    on, off = d.onset.to_numpy(float), d.offset.to_numpy(float)
    fb = tr.feedback_times.dropna().to_numpy(float)
    t0, t1 = tr.intervals_0.min(), fb.max() + WIN[1]     # (intervals_1 can be corrupt: one session ends at 1e12 s)
    if not 0 < t1 - t0 < 4 * 3600:
        return pd.DataFrame([dict(mouse=mouse, eid=eid, minutes=np.nan, rate_all=np.nan, rate_outside=np.nan)])
    grid = np.arange(t0, t1, DT)
    k = np.searchsorted(on, grid, side='right') - 1
    still = ~((k >= 0) & (off[np.maximum(k, 0)] > grid))
    j = np.searchsorted(fb, grid, side='right') - 1
    post = (j >= 0) & (grid - fb[np.maximum(j, 0)] < WIN[1])
    ons = np.zeros(len(grid), bool)
    idx = np.searchsorted(grid, on[(on >= t0) & (on < t1)], side='right') - 1
    ons[idx] = True
    ons &= np.r_[True, still[:-1]] | still            # onset preceded by stillness
    out = dict(mouse=mouse, eid=eid, minutes=(t1 - t0) / 60,
               rate_all=ons.sum() / (still.sum() * DT / 60),
               rate_outside=(ons & ~post).sum() / ((still & ~post).sum() * DT / 60))
    return pd.DataFrame([out])


def _one(mouse, eid, det, order):
    try:
        D = trial_table(mouse, eid, det)
        if not len(D):                      # no usable trial (e.g. no stimulus times)
            return None
        return tuple(x.assign(order=order) for x in (time_course(mouse, eid, det), D, propensity(mouse, eid, det)))
    except FileNotFoundError:
        return None


def sessions(det=mm.DET, which='session1', n_jobs=12, overwrite=False):
    """-> (time course, trial table, propensity) for every session 1 ('session1') or every session ('all')."""
    fs_ = [OUT / f'{which}_{n}_{det}.pqt' for n in ('time_course', 'trials', 'propensity')]
    if all(f.exists() for f in fs_) and not overwrite:
        return tuple(pd.read_parquet(f) for f in fs_)
    from joblib import Parallel, delayed
    c = mm.wc.cohort()
    c = c[c.order == 1] if which == 'session1' else c
    res = [r for r in Parallel(n_jobs=n_jobs)(delayed(_one)(m, e, det, o) for m, e, o in zip(c.mouse, c.eid, c.order))
           if r is not None]
    tabs = tuple(pd.concat([r[i] for r in res], ignore_index=True) for i in range(3))
    OUT.mkdir(parents=True, exist_ok=True)
    for f, x in zip(fs_, tabs):
        x.to_parquet(f)
    return tabs


def restart_rates(D, by=('mouse', 'reward')):
    g = D.groupby(list(by))
    R = pd.DataFrame(dict(onsets=g.n_on.sum(), still_s=g.still_s.sum(), trials=g.size()))
    R['rate'] = R.onsets / R.still_s
    return R

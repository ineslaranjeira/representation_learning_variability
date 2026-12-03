"""
Trial timings in the first training sessions, trial by trial (representation_learning/timings/).

    trials()          every trial of training dates 1-3 (same-day sessions kept in order; trial = index within the
                      date), descriptive cohort without not-naive mice:
                        rt      reaction time = first wheel movement - stimulus onset (go cue if stimOn missing), s
                        resp    response time = choice registered - stimulus onset, s (60 s on no-go trials)
                        elong   trial elongation = go cue - planned quiescence - trial start, s (time lost to moving
                                before the stimulus; a rig floor of ~0.03-0.1 s when the mouse kept still)
                        nogo, correct, contrast, start / end (trial interval, s), quiescence (planned, s)
    change_table()    per mouse, day 1: how each timing changes within the session
                        <x>_early / <x>_late   median over trials 1-50 / trials 101-150 (log10 for rt, resp)
                        <x>_drop               early - late (positive = got faster / shorter)
                        <x>_slope              Theil-Sen slope of the per-trial value over trials 1-150, per 100 trials
                        <x>_p                  permutation p of that slope (trial order shuffled, 1000x)
                        direction              'faster' / 'slower' / 'no change' (p < .05 by the permutation test)
                      only mice with >= 150 day-1 trials (a fixed window, so session length does not decide the
                      size of the change)
Cache: data/training/learning_cohort/timings/.
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', RL / 'learning_overview'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402

OUT = co.OUT / 'timings'
N_DAYS = 3
WIN = 150


def _one(m):
    import warnings
    warnings.filterwarnings('ignore')
    T = co.subject_trials(m)
    if T is None:
        return None
    T = T[T.task_protocol.map(co._protocol) == 'training'].copy()
    if not len(T):
        return None
    st = pd.to_datetime(T.session_start_time, format='ISO8601')
    T['date'] = st.dt.strftime('%Y-%m-%d')
    T['_st'] = st
    T = T.sort_values(['_st', 'intervals_0'])
    dates = sorted(T.date.unique())[:N_DAYS]
    T = T[T.date.isin(dates)].copy()
    stim = T.stimOn_times.fillna(T.goCue_times)
    rt = (T.firstMovement_times - stim).to_numpy(float)
    resp = (T.response_times - stim).to_numpy(float)
    elong = (T.goCue_times - T.quiescence - T.intervals_0).to_numpy(float) if 'quiescence' in T else np.full(len(T), np.nan)
    D = pd.DataFrame(dict(subject=m, date=T.date.to_numpy(), day=T.date.map({d: i + 1 for i, d in enumerate(dates)}).to_numpy(),
                          session=T.session.astype(str).to_numpy(),
                          rt=np.where((rt > 0) & (rt < 60), rt, np.nan), resp=np.where((resp > 0) & (resp <= 61), resp, np.nan),
                          elong=np.where((elong > -1) & (elong < 120), elong, np.nan),
                          nogo=(T.choice == 0).to_numpy(), correct=(T.feedbackType > 0).to_numpy(),
                          contrast=T.contrastLeft.fillna(T.contrastRight).to_numpy(float),
                          start=T.intervals_0.to_numpy(float), end=T.intervals_1.to_numpy(float),
                          quiescence=T.quiescence.to_numpy(float) if 'quiescence' in T else np.nan))
    D['trial'] = D.groupby('day').cumcount()
    return D


def trials(overwrite=False, n_jobs=6):
    f = OUT / 'trials_days1to3.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    M = co.mouse_table()
    M = M[M.use_descriptive & ~M.flag_not_naive]
    T = pd.concat([r for r in Parallel(n_jobs=n_jobs)(delayed(_one)(m) for m in M.index) if r is not None],
                  ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_parquet(f)
    return T


def _theil(y, n_perm=1000, rng=None):
    from scipy.stats import theilslopes
    x = np.arange(len(y), dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 30:
        return np.nan, np.nan
    xs, ys = x[ok], y[ok]
    s = theilslopes(ys, xs)[0]
    rng = rng or np.random.default_rng(0)
    # permutation null: Pearson slope as the (fast) statistic, trial order shuffled
    b = np.polyfit(xs, ys, 1)[0]
    null = np.array([np.polyfit(xs, rng.permutation(ys), 1)[0] for _ in range(n_perm)])
    p = (np.sum(np.abs(null) >= abs(b)) + 1) / (n_perm + 1)
    return s * 100, p


def change_table(T=None, day=1, overwrite=False):
    f = OUT / f'change_day{day}.pqt'
    if f.exists() and not overwrite and T is None:
        return pd.read_parquet(f)
    T = trials() if T is None else T
    rows = []
    rng = np.random.default_rng(0)
    for m, d in T[T.day == day].groupby('subject'):
        d = d.sort_values('trial')
        row = dict(subject=m, n_trials=len(d))
        if len(d) >= WIN:
            w = d.iloc[:WIN]
            for x, tf in (('rt', np.log10), ('resp', np.log10), ('elong', lambda v: v)):
                y = tf(w[x].to_numpy(float))
                e, l = np.nanmedian(y[:50]), np.nanmedian(y[100:150])
                s, p = _theil(y, rng=rng)
                row.update({f'{x}_early': e, f'{x}_late': l, f'{x}_drop': e - l, f'{x}_slope': s, f'{x}_p': p})
            row['direction'] = ('no change' if not (row['rt_p'] < .05) else
                                'faster' if row['rt_slope'] < 0 else 'slower')
            row['acc_early'] = w.correct.iloc[:50].mean()
            row['acc_late'] = w.correct.iloc[100:150].mean()
        rows.append(row)
    C = pd.DataFrame(rows).set_index('subject')
    M = co.mouse_table()
    import learning_curves as lc
    C = C.join(M[['group', 'days_to_trained', 'lab', 'use_learning_speed']])
    C['speed_group'] = lc.speed_groups(M).reindex(C.index)
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_parquet(f)
    return C


DM_DIR = co.OUT.parent / 'training_wheel_200Hz'     # paper-individuality/data/training/training_wheel_200Hz


def day1_wheel_sessions():
    """(mouse, eid, group) of first training sessions whose 200 Hz wheel design matrix is on disk."""
    import learning_curves as lc
    M = co.mouse_table()
    T = trials()
    s = T[T.day == 1][['subject', 'session']].drop_duplicates()
    s = s[[(DM_DIR / f'design_matrix_{e}_{m}').exists() for m, e in zip(s.subject, s.session)]]
    return s.assign(group=s.subject.map(lc.speed_groups(M)))


def wheel_aligned(mouse, eid, align='start', window=(-1., 6.), dt=.01):
    """Wheel speed of every trial of a session on a common grid around an event.
    align: 'start' (trial start) or 'stim' (stimulus onset, go cue if missing).
    -> (time grid, |velocity| matrix trials x time (rad/s), signed velocity matrix (+ = toward the side finally
    chosen), trial table of that session in order, signed displacement matrix (rad from the position at the
    alignment event, + = toward the side finally chosen))."""
    X = pd.read_parquet(DM_DIR / f'design_matrix_{eid}_{mouse}')
    tw, v, pos = X.times.to_numpy(float), X.velocity.to_numpy(float), X.position.to_numpy(float)
    T = co.subject_trials(mouse)
    T = T[T.session.astype(str) == str(eid)].sort_values('intervals_0').reset_index(drop=True)
    stim = T.stimOn_times.fillna(T.goCue_times).to_numpy(float)
    t0 = T.intervals_0.to_numpy(float) if align == 'start' else stim
    grid = np.arange(window[0], window[1] + 1e-9, dt)
    tt = t0[:, None] + grid[None, :]
    V = np.interp(tt, tw, v, left=np.nan, right=np.nan)
    # sign: direction of the net wheel displacement from stimulus onset to the response (the choice movement)
    resp = T.response_times.to_numpy(float)
    disp = np.interp(resp, tw, pos) - np.interp(stim, tw, pos)
    sgn = np.sign(np.where(np.isfinite(disp) & (T.choice != 0).to_numpy(), disp, np.nan))
    P = np.interp(tt, tw, pos, left=np.nan, right=np.nan)
    P = (P - np.interp(t0, tw, pos)[:, None]) * sgn[:, None]
    return grid, np.abs(V), V * sgn[:, None], T, P

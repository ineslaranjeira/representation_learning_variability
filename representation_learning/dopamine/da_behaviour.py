"""
Behaviour of the dopamine-photometry mice, processed like the BWM learning cohort (analysis in
2_day1_movement_vs_learning.ipynb). No photometry here.

    COHORT              the 2025-26 mice with DA (ZFM-08xxx / 09xxx, iblrig 8) + the 2021-22 mice (ZFM-034xx / 040xx,
                        iblrig 6.5 photometry rig; ~100-140 day-1 trials vs ~350, so analysed as a separate cohort;
                        same gain / reward rules). `cohort` column in every table
    STOPPED             mice culled before reaching a milestone (Alyx, checked 2026-12-15): censored, not non-learners
    sessions()          training sessions of COHORT (inventory), with day = training date rank and order = session rank
    session_table()     per session from da_performance.csv (no Alyx queries): n_trials, n_rewards, min_contrast,
                        perf_easy (|contrast| >= .5, go trials), median response time, duration
    day_table()         the same per mouse x training date (sessions of a date pooled)
    milestones()        per mouse: day of the first 25 % contrast (c25, as learning_overview/milestones.py), first day at
                        >= 80 % easy with >= 200 trials (e80), last training day, censored flags
    movements(eid)      the session's wheel movements exactly as the BWM pipeline builds the sampler library:
                        wheel (ONE) -> 1 kHz interpolation -> 200 Hz position / velocity (20 Hz low-pass), as
                        wheel_design_matrices -> movement intervals with the fixed 8-count detector (as
                        wheel_segmentation.fixed_intervals) -> 60 Hz shapes and epochs (wheel_movement_clusters) ->
                        core shape, travel, peak, reversals, direction (as movement_sampler._lib_one). Cached per session
    session_theta(days) the sampler's THETA (movement_sampler.session_theta definitions) of the first session of each
                        of the given training days. Cached
"""
import os
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', RL / 'learning_overview', RL / 'wheel_segmentation', RL / 'movement_simulation', RL, HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

OUT = RL.parent / 'paper-individuality' / 'data' / 'training' / 'dopamine_cohort'
COHORT_2025 = ['ZFM-08488', 'ZFM-08554', 'ZFM-08689', 'ZFM-08818', 'ZFM-08827', 'ZFM-08828', 'ZFM-09044', 'ZFM-09139',
          'ZFM-09140', 'ZFM-09343', 'ZFM-09346', 'ZFM-09350', 'ZFM-09394', 'ZFM-09826', 'ZFM-09980', 'ZFM-09983']
COHORT_2021 = ['ZFM-03447', 'ZFM-03448', 'ZFM-03450', 'ZFM-04019', 'ZFM-04022', 'ZFM-04026']   # iblrig 6.5 photometry rig
COHORT = COHORT_2025 + COHORT_2021
STOPPED = {'ZFM-08488': '2025-04-06', 'ZFM-08689': '2025-04-06', 'ZFM-09980': '2026-08-05', 'ZFM-09983': '2026-08-05'}
EASY = 0.5


def _one():
    from one.api import ONE
    return ONE(base_url='https://alyx.internationalbrainlab.org', silent=True)


def sessions():
    import da_data
    s, m = da_data.load_inventory()
    s = s[s.subject.isin(COHORT) & (s.session_class == 'training')].copy()
    s['date'] = pd.to_datetime(s.date)
    s = s.sort_values(['subject', 'date', 'number']).reset_index(drop=True)
    s['order'] = s.groupby('subject').cumcount() + 1
    s['day'] = s.groupby('subject').date.rank(method='dense').astype(int)
    s['cohort'] = np.where(s.subject.isin(COHORT_2021), '2021-22', '2025-26')
    return s.merge(m[['subject', 'target']], on='subject')


def _load(eid, obj, one):
    """ALF object from 'alf' (iblrig <= 7) or 'alf/task_00' (iblrig 8)."""
    from one.alf.exceptions import ALFObjectNotFound
    for col in ('alf', 'alf/task_00'):
        try:
            return one.load_object(eid, obj, collection=col)
        except ALFObjectNotFound:
            continue
    raise ALFObjectNotFound(obj)


def _trials(eid, one):
    t = _load(eid, 'trials', one)
    n = len(t['intervals'])
    return type(t)({k: v for k, v in t.items() if len(v) == n}).to_df()


def _session_row(eid, one):
    row = dict(eid=eid)
    try:
        t = _trials(eid, one)
        c = np.nan_to_num(t.contrastLeft.to_numpy(float)) + np.nan_to_num(t.contrastRight.to_numpy(float))
        go = t.choice.to_numpy() != 0
        ok = t.feedbackType.to_numpy() == 1
        st = (t.stimOn_times if 'stimOn_times' in t else t.goCue_times).fillna(t.goCue_times).to_numpy()
        rt = t.firstMovement_times.to_numpy() - st if 'firstMovement_times' in t else np.full(len(t), np.nan)
        resp = t.response_times.to_numpy() - st
        row.update(n_trials=len(t), n_rewards=int(ok.sum()), n_go=int(go.sum()), min_contrast=float(c.min()),
                   n_contrasts=len(np.unique(c)), perf_easy=ok[go & (c >= EASY)].mean() if (go & (c >= EASY)).any() else np.nan,
                   frac_correct=ok[go].mean() if go.any() else np.nan, p_nogo=1 - go.mean(),
                   rt_median=np.nanmedian(rt[go]) if go.any() else np.nan, resp_median=np.nanmedian(resp[go]) if go.any() else np.nan,
                   duration=(t.intervals_1.max() - t.intervals_0.min()))
    except Exception as e:
        row['error'] = f'{type(e).__name__}: {e}'[:200]
    return row


def session_table():
    """Per session, from da_performance.csv (already computed for every training session, no Alyx queries):
    n_trials, n_rewards (= go trials x fraction correct), min_contrast (from the number of contrasts shown: 2 -> 0.5,
    3 -> 0.25, ...), perf_easy, p_nogo, resp_median (response - go cue), duration."""
    P = pd.read_csv(HERE / 'da_performance.csv')
    s = sessions()
    T = s.merge(P, on='eid', how='left')
    ladder = {2: .5, 3: .25, 4: .125, 5: .0625, 6: 0.}
    T['min_contrast'] = T.n_contrasts.map(ladder)
    T['n_go'] = np.round(T.n_trials * (1 - T.p_nogo))
    T['n_rewards'] = np.round(T.n_go * T.p_correct)
    T['perf_easy'] = T.p_correct_easy
    T['resp_median'] = T.median_rt
    T['rt_median'] = np.nan
    T['duration'] = T.session_minutes * 60
    return T


def day_table():
    T = session_table()
    T = T[T.n_trials.notna()]
    g = T.groupby(['subject', 'day'])
    D = pd.DataFrame(dict(date=g.date.first(), n_sessions=g.size(), n_trials=g.n_trials.sum(), n_rewards=g.n_rewards.sum(),
                          min_contrast=g.min_contrast.min(), duration=g.duration.sum(),
                          perf_easy=(T.perf_easy * T.n_go).groupby([T.subject, T.day]).sum() / g.n_go.sum(),
                          rt_median=g.rt_median.median(), resp_median=g.resp_median.median(),
                          target=g.target.first())).reset_index()
    return D


def milestones():
    D = day_table()
    rows = []
    for s, g in D.groupby('subject'):
        c25 = g[g.min_contrast <= .25 + 1e-6].day.min()
        e80 = g[(g.perf_easy >= .8) & (g.n_trials >= 200)].day.min()
        rows.append(dict(subject=s, target=g.target.iloc[0], cohort='2021-22' if s in COHORT_2021 else '2025-26',
                         last_day=g.day.max(), c25=c25, e80=e80, stopped=s in STOPPED))
    M = pd.DataFrame(rows).set_index('subject')
    M['days_to_c25'] = M.c25 - 1
    M['days_to_e80'] = M.e80 - 1
    return M


# ------------------------------------------------------------------------------------------------
# Wheel movements, as the BWM sampler library
# ------------------------------------------------------------------------------------------------
def _wheel_200(eid, one, wheel=None):
    from brainbox.behavior.wheel import interpolate_position, velocity_filtered
    w = _load(eid, 'wheel', one) if wheel is None else wheel       # wheel: dict(timestamps=, position=) already loaded
    pos, t = interpolate_position(w['timestamps'], w['position'], freq=1000)
    vel, _ = velocity_filtered(pos, fs=1000, corner_frequency=20, order=8)
    return t[::5].astype(np.float64), pos[::5].astype(np.float32), vel[::5].astype(np.float32)


def movements(eid, mouse, one=None, overwrite=False, wheel=None, trials=None):
    f = OUT / 'movements' / f'{eid}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    import brainbox.behavior.wheel as wh
    import wheel_segmentation as wseg
    wmc, ws = wseg.wmc, wseg.ws
    if wheel is None or trials is None:
        one = one or _one()
    t, p, v = _wheel_200(eid, one, wheel)
    tr = _trials(eid, one) if trials is None else trials
    # fixed 8-count intervals from the 200 Hz position (as wheel_segmentation.fixed_intervals)
    th, th_on = wseg.movement_thresholds()
    pos, tt = wh.interpolate_position(t, p.astype(float), freq=1000)
    on, off, *_ = wh.movements(tt, pos, freq=1000, pos_thresh=th, pos_thresh_onset=th_on)
    iv = np.c_[on, off]
    # 60 Hz bin-averaged velocity (as wheel_states_stages.load_stage_session)
    edges = np.arange(t[0], t[-1], 1 / ws.FS_OUT)
    idx = np.searchsorted(edges, t, side='right') - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    v60 = np.bincount(idx[ok], v[ok], minlength=len(edges) - 1) / np.maximum(np.bincount(idx[ok], minlength=len(edges) - 1), 1)
    t60 = edges[:-1] + 0.5 / ws.FS_OUT
    S, info = wmc.shapes(t60, v60, iv)
    if not len(info):
        M = pd.DataFrame()
    else:
        ep = [wmc.epoch_of(o, tr) for o in info.onset]
        info['epoch'] = [a for a, _ in ep]; info['trial'] = [b for _, b in ep]
        info['artefact'] = info.peak >= wseg.MAX_PEAK
        info['direction'] = wseg.direction(S)
        # as movement_sampler._lib_one: core shape without the pads, travel, peak, reversals
        n = S.shape[1]; dur = info.duration.to_numpy()
        k0 = np.round(wmc.PAD_S / (dur + 2 * wmc.PAD_S) * n).astype(int)      # wheel_cohort.PAD = the shapes' pad
        travel = np.empty(len(S)); rev = np.empty(len(S), int)
        for i in range(len(S)):
            c = S[i, k0[i]:n - k0[i]]
            if len(c) < 2:
                c = S[i]
            c = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(c)), c)
            travel[i] = np.abs(c).mean() * dur[i]
            rev[i] = wseg.wmc.reversals(c)
        info['travel'] = travel; info['reversals'] = rev
        M = info.sort_values('onset').reset_index(drop=True)
        M['gap_after'] = np.r_[M.onset.to_numpy()[1:] - M.offset.to_numpy()[:-1], np.nan]
        M.insert(0, 'eid', eid); M.insert(1, 'mouse', mouse)
    (OUT / 'movements').mkdir(parents=True, exist_ok=True)
    M.to_parquet(f)
    return M


def _theta_one(eid, mouse):
    import movement_sampler as ms
    try:
        M = movements(eid, mouse)
    except Exception as e:
        return dict(eid=eid, mouse=mouse, error=f'{type(e).__name__}: {e}'[:200])
    if not len(M):
        return dict(eid=eid, mouse=mouse, error='no movements')
    g = M[~M.artefact & (M.trial >= 0)].sort_values('onset')
    if len(g) < 20:
        return dict(eid=eid, mouse=mouse, error=f'{len(g)} movements')
    gaps = (g.onset.to_numpy()[1:] - g.offset.to_numpy()[:-1]); gaps = gaps[gaps > 0]
    minutes = (g.offset.max() - g.onset.min()) / 60
    return dict(eid=eid, mouse=mouse, n_moves=len(g), minutes=minutes, log_rate=np.log10(len(g) / minutes),
                gap_mu=np.log10(gaps).mean(), gap_sd=np.log10(gaps).std(), **ms.pause_mixture(gaps),
                speed=np.log10(g.travel / g.duration).mean(), length=np.log10(g.duration).mean(),
                monotonic=(g.reversals == 0).mean(), p_dir=(g.direction > 0).mean(), dir_bias=abs((g.direction > 0).mean() - .5))


def session_theta(days=range(1, 6), overwrite=False, n_jobs=6):
    f = OUT / 'session_theta.pqt'
    s = sessions()
    s = s[s.day.isin(days)].groupby(['subject', 'day']).first().reset_index()
    if f.exists() and not overwrite:
        Th = pd.read_parquet(f)
        if set(s.eid) <= set(Th.eid):
            return Th[Th.eid.isin(s.eid)]
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=n_jobs)(delayed(_theta_one)(e, m) for e, m in zip(s.eid, s.subject))
    Th = pd.DataFrame(rows).merge(s[['eid', 'day', 'order', 'target']], on='eid')
    Th.to_parquet(f)
    return Th


# ------------------------------------------------------------------------------------------------
# Photometry (dopamine/bougrova/)
# ------------------------------------------------------------------------------------------------
def photometry(eid, one=None):
    """(signal DataFrame, ROI table) of a session from Alyx (ONE cache after the first call)."""
    one = one or _one()
    sig = one.load_dataset(eid, 'photometry.signal.pqt', collection='alf/photometry')
    roi = one.load_dataset(eid, 'photometryROI.locations.pqt', collection='alf/photometry')
    return sig, roi

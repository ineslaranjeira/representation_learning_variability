"""
Response interval vs inter-trial interval over learning (representation_learning/timings/, notebook 4).

Every training trial of the learning cohort (descriptive mice, not-naive mice left out), times from the trial events:

    stim        stimulus onset: photodiode stimOn, else the go cue. stimOn is also replaced by the go cue when it is
                more than STIM_TOL s away from it (a few sessions log stimOn at the response; see the notebook)
    T           response interval = feedback - stim (s): stimulus -> feedback (60 s timeout on no-go trials)
    iti         inter-trial interval = stim of the NEXT trial - feedback (s), same session only (last trial NaN).
                Split exactly into its parts (they add up to iti):
                  fb_period   feedback -> end of trial (intervals_1): feedback sound / reward + post-feedback delay,
                              1 s longer after errors
                  gap         end of trial -> start of the next (intervals_0): rig inter-trial gap (~0.4-0.6 s)
                  quiescence  planned quiescence period of the next trial (task draw, 0.2-0.5 s + rig floor)
                  elong       trial elongation of the next trial: go cue - planned quiescence - trial start
                              (the mouse moved, the still period restarted)
                  stim_delay  go cue -> stim of the next trial (~0; photodiode latency)
                iti_fixed = fb_period + gap + quiescence + stim_delay (set by the task / rig, plus the 1 s error
                penalty); elong = the part the mouse controls
    log_ratio   log10(T / iti)

    trials()     per trial: subject, date, session, T, iti and parts, correct, nogo, contrast, reward (uL)
    sessions()   per mouse x training date (same-day sessions pooled, as the day table), choice trials only
                 (no-go trials end at the 60 s timeout):
                   ratio_med    median of the per-trial log_ratio
                   ratio_tot    log10(sum T / sum iti) over the same trials (time-weighted)
                   T_med, iti_med, iti_fixed_med, elong_med, fb_period_med (medians, s)
                   info         Gallistel & Balsam informativeness log10(C / T_rew): C = mean time between rewards
                                (summed session time / rewards), T_rew = mean stimulus -> reward on rewarded trials
                   frac_nogo, n_choice
                 + day, rel_day, position, perf_easy, min_contrast, rt_median, group from the day table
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
import learning_curves as lc         # noqa: E402

OUT = co.OUT / 'timings'
STIM_TOL = 0.5          # s; stimOn further than this from the go cue -> use the go cue
MAX_ITI = 300           # s; longer gaps (pauses / rig stops) left out of the ratio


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
    T = T.sort_values(['_st', 'intervals_0']).reset_index(drop=True)
    go = T.goCue_times
    bad_stim = T.stimOn_times.isna() | ((T.stimOn_times - go).abs() > STIM_TOL)
    stim = T.stimOn_times.where(~bad_stim, go)
    q = T.quiescence if 'quiescence' in T else pd.Series(np.nan, index=T.index)
    g = T.groupby('session', sort=False)
    nxt = lambda s: s.groupby(T.session, sort=False).shift(-1)    # noqa: E731  next trial, same session
    stim_n, go_n, start_n, q_n = nxt(stim), nxt(go), nxt(T.intervals_0), nxt(q)
    D = pd.DataFrame(dict(
        subject=m, date=T.date.to_numpy(), session=T.session.astype(str).to_numpy(), trial=g.cumcount().to_numpy(),
        T=(T.feedback_times - stim).to_numpy(float),
        iti=(stim_n - T.feedback_times).to_numpy(float),
        fb_period=(T.intervals_1 - T.feedback_times).to_numpy(float),
        gap=(start_n - T.intervals_1).to_numpy(float),
        quiescence=q_n.to_numpy(float),
        elong=(go_n - q_n - start_n).to_numpy(float),
        stim_delay=(stim_n - go_n).to_numpy(float),
        stim_from_go=bad_stim.to_numpy() & T.stimOn_times.notna().to_numpy(),
        correct=(T.feedbackType > 0).to_numpy(), nogo=(T.choice == 0).to_numpy(),
        contrast=np.abs(np.nan_to_num(T.contrastLeft.to_numpy(float)) - np.nan_to_num(T.contrastRight.to_numpy(float))),
        reward=T.rewardVolume.to_numpy(float) if 'rewardVolume' in T else np.nan))
    return D


def trials(overwrite=False, n_jobs=8):
    f = OUT / 'iti_ratio_trials.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    M = co.mouse_table()
    M = M[M.use_descriptive & ~M.flag_not_naive]
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(m) for m in M.index)
    T = pd.concat([r for r in res if r is not None], ignore_index=True)
    for c in T.columns:
        if T[c].dtype == np.float64:
            T[c] = T[c].astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_parquet(f)
    return T


def _valid(T):
    """Choice trials with a usable response interval and inter-trial interval."""
    return (~T.nogo) & (T['T'] > 0) & (T['T'] <= 61) & (T.iti > 0) & (T.iti <= MAX_ITI)


def _session_info(d):
    """Informativeness per session: C = session time (first stim -> last feedback) / rewards; T_rew = mean stim ->
    reward on rewarded trials. Summed over the date's sessions."""
    rows = []
    for _, s in d.groupby('session'):
        n_rew = int(s.correct.sum())
        dur = np.nansum(s['T'].to_numpy()) + np.nansum(s.iti.to_numpy())     # stim(1) -> feedback(last)
        rows.append((dur, n_rew, s.loc[s.correct, 'T'].sum()))
    dur, n_rew, t_rew = np.array(rows).sum(0)
    if n_rew < 5:
        return np.nan
    return np.log10((dur / n_rew) / (t_rew / n_rew))


def sessions(overwrite=False):
    f = OUT / 'iti_ratio_sessions.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    T = trials()
    T['ok'] = _valid(T)
    T['log_ratio'] = np.where(T.ok, np.log10(T['T'] / T.iti), np.nan)
    T['iti_fixed'] = T.fb_period + T.gap + T.quiescence + T.stim_delay
    V = T[T.ok]
    g = V.groupby(['subject', 'date'])
    S = pd.DataFrame(dict(
        ratio_med=g.log_ratio.median(),
        ratio_tot=np.log10(g['T'].sum() / g.iti.sum()),
        T_med=g['T'].median(), iti_med=g.iti.median(), iti_fixed_med=g.iti_fixed.median(),
        elong_med=g.elong.median(), fb_period_med=g.fb_period.median(), n_choice=g.size()))
    S['frac_nogo'] = T.groupby(['subject', 'date']).nogo.mean()
    S['info'] = T.groupby(['subject', 'date']).apply(_session_info)
    S = S.reset_index()
    D = lc.day_table()
    S = S.merge(D[['subject', 'date', 'day', 'rel_day', 'position', 'perf_easy', 'frac_correct', 'min_contrast',
                   'rt_median', 'n_trials', 'group', 'days_to_trained']], on=['subject', 'date'], how='inner')
    S.to_parquet(f)
    return S


def lead_lag(S, x, y, lags=range(-5, 6), min_days=8):
    """Within-mouse cross-correlation of day-to-day CHANGES: corr(dx(t), dy(t + lag)) per mouse, days up to the
    trained date (learners) / all days (others). Positive lag = y changes AFTER x. Returns long table subject x lag."""
    rows = []
    for m, d in S.sort_values('day').groupby('subject'):
        d = d[d.rel_day.isna() | (d.rel_day <= 0)]
        if len(d) < min_days:
            continue
        dx = d[x].diff().to_numpy()
        dy = d[y].diff().to_numpy()
        for L in lags:
            a, b = (dx[:len(dx) - L], dy[L:]) if L >= 0 else (dx[-L:], dy[:len(dy) + L])
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 5:
                rows.append((m, L, np.corrcoef(a[ok], b[ok])[0, 1]))
    return pd.DataFrame(rows, columns=['subject', 'lag', 'r'])


def reward_days(overwrite=False):
    """Per mouse x training date, for the time-between-rewards test (notebook 6):
        duration     s in the task: per session first stimulus -> last feedback, summed over the date's sessions
        n_rewards    rewarded trials; n_trials all trials
        reward_ul    total water delivered (uL; rewardVolume of rewarded trials)
        iri          duration / n_rewards (s): mean time between rewards (Burke et al. 2026's IRI)
        T_mean       mean stimulus -> feedback (choice trials); fixed_mean mean task-set part of the ITI
                     (feedback period + rig gap + planned quiescence), fixed_rew the same after rewarded trials only
                     (no error penalty: set by the task / rig, not by the mouse), elong_mean mean elongation (s / trial)
    + day, rel_day, perf_easy, min_contrast, group from the day table. Cached."""
    f = OUT / 'reward_days.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    T = trials()
    T['fixed'] = T.fb_period + T.gap + T.quiescence
    T['rew_ul'] = np.where(T.correct, T.reward, 0.)
    # duration per session = sum of (T + iti) over trials (stim(1) -> feedback(last)); iti NaN only on the last trial
    T['cyc'] = T['T'].clip(lower=0).fillna(0) + T.iti.clip(lower=0).fillna(0)
    ok = ~T.nogo & (T['T'] > 0) & (T['T'] <= 61)
    g = T.groupby(['subject', 'date'])
    R = pd.DataFrame(dict(
        duration=g.cyc.sum(), n_rewards=g.correct.sum(), n_trials=g.size(), reward_ul=g.rew_ul.sum(),
        T_mean=T['T'].where(ok).groupby([T.subject, T.date]).mean(),
        fixed_mean=T.fixed.where((T.fixed > 0) & (T.fixed < 30)).groupby([T.subject, T.date]).mean(),
        elong_mean=T.elong.where((T.elong >= 0) & (T.elong < 120)).groupby([T.subject, T.date]).mean(),
        fixed_rew=T.fixed.where(T.correct & (T.fixed > 0) & (T.fixed < 30)).groupby([T.subject, T.date]).mean())).reset_index()
    R['iri'] = R.duration / R.n_rewards.replace(0, np.nan)
    D = lc.day_table()
    R = R.merge(D[['subject', 'date', 'day', 'rel_day', 'perf_easy', 'frac_correct', 'min_contrast', 'group']],
                on=['subject', 'date'], how='inner')
    R.to_parquet(f)
    return R

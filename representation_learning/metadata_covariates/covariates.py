"""
Mouse metadata as covariates of training (representation_learning/metadata_covariates/): thirst proxies, sex, age.

Alyx records, per mouse of the learning cohort (representation_learning/learning_cohort/cohort.py):
    weighings              date_time, weight (g)
    water restrictions     start / end, reference_weight (the pre-restriction weight the welfare limits refer to)
    water administrations  date_time, volume (ml), water type, session (rewards logged by the rig), adlib flag

    fetch(n_jobs=8)        downloads and caches the three tables (data/training/thirst/*.pqt)
    session1_table()       one row per mouse, its first training session (cohort session table):
        weight              weighing on the session's date (the last one before the session start if several; else
                            the closest within 1 day)
        reference_weight    of the water restriction active at the session
        pct_reference       weight / reference_weight (thirst proxy: lower = more water-deprived)
        days_restricted     days since that restriction started
        water_prev_day      ml given on the previous calendar day (all administrations)
        sex, age_days       from the subject record / birth date
        n_trials            day-1 trials (cohort day table; same-day sessions merged)
"""
import sys
import time
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                     # noqa: E402

OUT = co.OUT.parent / 'metadata_covariates'


def _one_mouse(m):
    import requests
    from one.api import ONE
    one = ONE(mode='remote')
    out = {}
    for key, ep, kw in (('weighings', 'weighings', dict(nickname=m)),
                        ('restrictions', 'water-restriction', dict(subject=m)),
                        ('water', 'water-administrations', dict(nickname=m))):
        for i in range(8):
            try:
                out[key] = list(one.alyx.rest(ep, 'list', **kw))
                break
            except requests.HTTPError:
                time.sleep(2 + i)
        else:
            out[key] = None
    return m, out


def fetch(n_jobs=8, overwrite=False):
    fs = {k: OUT / f'{k}.pqt' for k in ('weighings', 'restrictions', 'water')}
    if all(f.exists() for f in fs.values()) and not overwrite:
        return {k: pd.read_parquet(f) for k, f in fs.items()}
    from joblib import Parallel, delayed
    mice = co.fetch_subjects().subject.tolist()
    res = Parallel(n_jobs=n_jobs, backend='threading')(delayed(_one_mouse)(m) for m in mice)
    W, R, A = [], [], []
    for m, o in res:
        for x in o['weighings'] or []:
            W.append(dict(subject=m, date_time=x['date_time'], weight=x['weight']))
        for x in o['restrictions'] or []:
            R.append(dict(subject=m, start_time=x['start_time'], end_time=x.get('end_time'),
                          reference_weight=x.get('reference_weight'), water_type=x.get('water_type')))
        for x in o['water'] or []:
            A.append(dict(subject=m, date_time=x['date_time'], ml=x['water_administered'], water_type=x.get('water_type'),
                          session=x.get('session'), adlib=x.get('adlib')))
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = dict(weighings=pd.DataFrame(W), restrictions=pd.DataFrame(R), water=pd.DataFrame(A))
    for k, d in tabs.items():
        d.to_parquet(fs[k])
    print({k: (len(d), d.subject.nunique()) for k, d in tabs.items()}, 'failed:', [m for m, o in res if None in o.values()])
    return tabs


def session1_table():
    import learning_curves as lc
    tabs = fetch()
    W, R, A = tabs['weighings'].copy(), tabs['restrictions'].copy(), tabs['water'].copy()
    W['t'] = pd.to_datetime(W.date_time, format='ISO8601')
    R['t0'] = pd.to_datetime(R.start_time, format='ISO8601')
    R['t1'] = pd.to_datetime(R.end_time, format='ISO8601', errors='coerce')
    A['t'] = pd.to_datetime(A.date_time, format='ISO8601')
    Q = pd.read_parquet(co.OUT / 'session_table.pqt')
    Q = Q[Q.has_trials].sort_values('start_time')
    first = Q.groupby('subject').first()
    S = co.fetch_subjects().set_index('subject')
    D = lc.day_table()
    d1 = D[D.day == 1].set_index('subject')
    rows = []
    for m, r in first.iterrows():
        t = pd.Timestamp(r.start_time)
        day = t.normalize()
        w = W[W.subject == m]
        same = w[w.t.dt.normalize() == day]
        if len(same):
            before = same[same.t <= t]
            wt = (before if len(before) else same).sort_values('t').weight.iloc[-1 if len(before) else 0]
        else:
            near = w[(w.t - t).abs() <= pd.Timedelta(days=1)]
            wt = near.loc[(near.t - t).abs().idxmin(), 'weight'] if len(near) else np.nan
        rr = R[(R.subject == m) & (R.t0 <= t) & (R.t1.isna() | (R.t1 >= t))].sort_values('t0')
        ref = rr.reference_weight.iloc[-1] if len(rr) else np.nan
        a = A[(A.subject == m) & (A.t.dt.normalize() == day - pd.Timedelta(days=1))]
        bd = pd.to_datetime(S.birth_date.get(m), errors='coerce')
        rows.append(dict(subject=m, lab=S.lab.get(m), sex=S.sex.get(m), date=day.date(), weight=wt, reference_weight=ref,
                         pct_reference=wt / ref if ref and np.isfinite(ref) and ref > 0 else np.nan,
                         days_restricted=(t - rr.t0.iloc[-1]).days if len(rr) else np.nan,
                         water_prev_day=a.ml.sum() if len(a) else np.nan,
                         age_days=(t - bd).days if pd.notna(bd) else np.nan,
                         n_trials=d1.n_trials.get(m), perf_easy=d1.perf_easy.get(m)))
    return pd.DataFrame(rows).set_index('subject')


def daily_table():
    """One row per mouse x calendar date with a training session (learning_overview day table), plus:
        weight            mean of that date's weighings (g)
        reference_weight  of the water restriction active that date; pct_reference = weight / reference_weight
        pct_initial       weight / weight on the first training date (or the closest weighing within 3 days before it)
        water_session     ml earned in task sessions that date (administrations linked to a session)
        water_supp        ml given outside sessions that date (supplements; ad-lib entries excluded)
        water_prev_total  session + supplement ml on the PREVIOUS calendar date; adlib_prev = an ad-lib entry then"""
    import learning_curves as lc
    tabs = fetch()
    W, R, A = tabs['weighings'].copy(), tabs['restrictions'].copy(), tabs['water'].copy()
    W['date'] = pd.to_datetime(W.date_time, format='ISO8601').dt.strftime('%Y-%m-%d')
    Wd = W.groupby(['subject', 'date']).weight.mean().rename('weight').reset_index()
    A['date'] = pd.to_datetime(A.date_time, format='ISO8601').dt.strftime('%Y-%m-%d')
    A['in_session'] = A.session.notna()
    A['adlib'] = A.adlib.fillna(False).astype(bool)
    Ad = (A.assign(ses=np.where(A.in_session, A.ml, 0.), sup=np.where(~A.in_session & ~A.adlib, A.ml, 0.))
          .groupby(['subject', 'date']).agg(water_session=('ses', 'sum'), water_supp=('sup', 'sum'), adlib=('adlib', 'any'))
          .reset_index())
    D = lc.day_table()[['subject', 'date', 'day', 'rel_day', 'position', 'group', 'n_trials', 'perf_easy', 'rt_median']]
    D = D.merge(Wd, on=['subject', 'date'], how='left').merge(Ad, on=['subject', 'date'], how='left')
    prev = Ad.assign(date=(pd.to_datetime(Ad.date) + pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d'))
    prev = prev.assign(water_prev_total=prev.water_session + prev.water_supp, adlib_prev=prev.adlib)[
        ['subject', 'date', 'water_prev_total', 'adlib_prev']]
    D = D.merge(prev, on=['subject', 'date'], how='left')
    R['t0'] = pd.to_datetime(R.start_time, format='ISO8601').dt.normalize()
    R['t1'] = pd.to_datetime(R.end_time, format='ISO8601', errors='coerce').dt.normalize()
    ref = []
    for r in D[['subject', 'date']].itertuples():
        t = pd.Timestamp(r.date)
        rr = R[(R.subject == r.subject) & (R.t0 <= t) & (R.t1.isna() | (R.t1 >= t))]
        ref.append(rr.sort_values('t0').reference_weight.iloc[-1] if len(rr) else np.nan)
    D['reference_weight'] = ref
    D['pct_reference'] = D.weight / D.reference_weight
    W['t'] = pd.to_datetime(W.date)
    init = {}
    for m, d in D[D.day == 1].groupby('subject'):
        t = pd.Timestamp(d.date.iloc[0])
        w = W[(W.subject == m) & (W.t <= t) & (W.t >= t - pd.Timedelta(days=3))].sort_values('t')
        init[m] = w.weight.iloc[-1] if len(w) else np.nan
    D['initial_weight'] = D.subject.map(init)
    D['pct_initial'] = D.weight / D.initial_weight
    return _clean_daily(D)


def _clean_daily(D):
    """Alyx entry errors: weights outside 10-45 g, % reference outside 0.6-1.4, daily water > 6 ml -> NaN."""
    D = D.copy()
    bad_w = ~D.weight.between(10, 45)
    D.loc[bad_w, ['weight', 'pct_reference', 'pct_initial']] = np.nan
    D.loc[~D.pct_reference.between(.6, 1.4), 'pct_reference'] = np.nan
    D.loc[~D.pct_initial.between(.6, 1.4), 'pct_initial'] = np.nan
    for c in ('water_session', 'water_supp', 'water_prev_total'):
        D.loc[D[c] > 6, c] = np.nan
    return D


def session1_orofacial():
    """First training session (the 'Early' 1-camera timepoint of the 102-mouse cohort), per mouse:
        whisk_frac, lick_frac   fraction of time-warped trial bins in the whisking / licking HMM state (legacy
                                left-paw+wheel syllable file: code = paw + 8 * (whisk + 2 * lick))
        lick_rate               licks / s over the session (raw lick count of the design matrix)
        lick_rate_reward        licks / s in the 2 s after feedback on correct trials (consumption)
        lick_rate_prestim       licks / s from trial start to stimulus (anticipatory)
        whisk_me                mean whisker motion energy (raw; camera-dependent, compare within lab only)"""
    sys.path.insert(0, str(HERE.parents[1] / 'paper-individuality' / 'learning_individuality'))
    sys.path.insert(0, str(HERE.parent / 'raw_signals'))
    import whisk_wheel_data as wwd
    import raw_signals as rs
    syl = pd.read_parquet(wwd.SYL_FILES['Early'])
    codes = np.vstack([np.asarray(x, float) for x in syl.binned_sequence])
    ok = ~np.isnan(codes); ci = np.nan_to_num(codes).astype(int)
    syl['wf'] = np.where(ok, (ci // 8) % 2, 0).sum(1) / np.maximum(ok.sum(1), 1)
    syl['lf'] = np.where(ok, (ci // 16) % 2, 0).sum(1) / np.maximum(ok.sum(1), 1)
    syl['nb'] = ok.sum(1)
    hmm = syl.groupby('mouse_name').apply(lambda d: pd.Series(dict(whisk_frac=np.average(d.wf, weights=d.nb),
                                                                     lick_frac=np.average(d.lf, weights=d.nb))))
    rows = []
    for m, e in rs.sessions('Early'):
        t, X, tr = rs.load('Early', m, e)
        dt = np.nanmedian(np.diff(t))
        fb = tr.feedback_times.to_numpy(float); ok_c = (tr.feedbackType > 0).to_numpy()
        stim = tr.stimOn_times.fillna(tr.goCue_times).to_numpy(float); st = tr.intervals_0.to_numpy(float)
        def rate(starts, ends):
            n = d = 0.
            for a, b in zip(starts, ends):
                if np.isfinite(a) and np.isfinite(b) and b > a:
                    k = (t >= a) & (t < b); n += np.nansum(X.lick.to_numpy()[k]); d += k.sum() * dt
            return n / d if d else np.nan
        rows.append(dict(subject=m, lick_rate=np.nansum(X.lick) / (len(t) * dt), whisk_me=np.nanmean(X.whisk),
                         lick_rate_reward=rate(fb[ok_c], fb[ok_c] + 2), lick_rate_prestim=rate(st, stim)))
    return pd.DataFrame(rows).set_index('subject').join(hmm, how='outer')


PSTH_T = np.arange(-1, 4.001, 0.1)     # s around feedback


def lick_psth(stage='Early', signal='lick'):
    """Per session of a video timepoint (raw_signals stages: 'Early' = first training session, 'Late' = last training
    session): lick rate (licks / s) in 100 ms bins from -1 to +4 s around feedback, separately for correct (rewarded)
    and incorrect trials, + the session's eid / date / lick rates. -> (meta DataFrame, psth array sessions x 2 x bins).
    signal='whisk': whisker motion energy instead, z-scored within the session (raw ME depends on the camera, so only
    the shape / size of the response relative to the session's own spread is compared)."""
    sys.path.insert(0, str(HERE.parent / 'raw_signals'))
    import raw_signals as rs
    Q = co.fetch_sessions_by_subject().set_index('eid')          # all Alyx sessions of the BWM mice (dates)
    meta, P = [], []
    if stage == 'Habituation':
        sess, load = _hab_sessions(signal), _hab_load
    else:
        sess, load = rs.sessions(stage), (lambda m, e: rs.load(stage, m, e))
    edges = np.append(PSTH_T, PSTH_T[-1] + .1)
    for m, e in sess:
        t, X, tr = load(m, e)
        dt = np.nanmedian(np.diff(t))
        if signal == 'lick':
            lick = X.lick.to_numpy(float)
        else:
            w = X.whisk.to_numpy(float)
            lick = (w - np.nanmean(w)) / np.nanstd(w)
        fb = tr.feedback_times.to_numpy(float); cor = (tr.feedbackType > 0).to_numpy()
        out = np.full((2, len(PSTH_T)), np.nan)
        for k, sel in enumerate((cor, ~cor)):
            f = fb[sel & np.isfinite(fb)]
            if len(f) < 10:
                continue
            rel = (t[None, :] - f[:, None])
            ok = (rel >= edges[0]) & (rel < edges[-1])
            idx = np.floor((rel[ok] - edges[0]) / .1).astype(int)
            vals = np.broadcast_to(lick, rel.shape)[ok]; good = np.isfinite(vals)
            counts = np.bincount(idx[good], weights=vals[good], minlength=len(PSTH_T))[:len(PSTH_T)]
            occ = np.bincount(idx[good], minlength=len(PSTH_T))[:len(PSTH_T)]
            out[k] = counts / np.maximum(occ * (dt if signal == 'lick' else 1), 1e-9)
        date = Q.date.get(e) if e in Q.index else None
        meta.append(dict(subject=m, eid=e, stage=stage, date=date, total_licks=np.nansum(lick)))
        P.append(out)
    return pd.DataFrame(meta), np.array(P)


HAB_DIR = HERE.parents[1] / 'data' / 'individuality' / 'habituation'


def _hab_sessions(signal):
    """Habituation sessions with a design matrix, reward times and a usable lick / whisk signal (processing_log)."""
    log = pd.read_csv(HAB_DIR / 'processing_log.csv')
    log = log[log[f'{signal}_ok'].fillna(False).astype(bool)]
    return [(r.mouse_name, r.eid) for r in log.itertuples()
            if (HAB_DIR / f'design_matrix_{r.eid}_{r.mouse_name}').exists()
            and (HAB_DIR / 'trial_window_reference' / f'session_trials_{r.eid}_{r.mouse_name}').exists()]


def _hab_load(m, e):
    dm = pd.read_parquet(HAB_DIR / f'design_matrix_{e}_{m}', columns=['Bin', 'Lick count', 'whisker_me'])
    tr = pd.read_parquet(HAB_DIR / 'trial_window_reference' / f'session_trials_{e}_{m}')
    t = dm.Bin.to_numpy(float)
    X = pd.DataFrame({'lick': dm['Lick count'].to_numpy(float), 'whisk': dm.whisker_me.to_numpy(float)})
    keep = (t >= np.nanmin(tr.intervals_0)) & (t <= np.nanmax(tr.intervals_1))
    return t[keep], X[keep].reset_index(drop=True), tr


def weight_on(pairs):
    """pairs: DataFrame with subject, date (YYYY-MM-DD) -> + weight (mean of that date's weighings; entry errors outside
    10-45 g removed), reference_weight (active water restriction), pct_reference (0.6-1.4 kept)."""
    tabs = fetch()
    W, R = tabs['weighings'].copy(), tabs['restrictions'].copy()
    W['date'] = pd.to_datetime(W.date_time, format='ISO8601').dt.strftime('%Y-%m-%d')
    W = W[W.weight.between(10, 45)].groupby(['subject', 'date']).weight.mean().reset_index()
    out = pairs.merge(W, on=['subject', 'date'], how='left')
    R['t0'] = pd.to_datetime(R.start_time, format='ISO8601').dt.normalize()
    R['t1'] = pd.to_datetime(R.end_time, format='ISO8601', errors='coerce').dt.normalize()
    ref = []
    for r in out.itertuples():
        t = pd.Timestamp(r.date) if isinstance(r.date, str) else pd.NaT
        rr = R[(R.subject == r.subject) & (R.t0 <= t) & (R.t1.isna() | (R.t1 >= t))] if pd.notna(t) else R.iloc[:0]
        ref.append(rr.sort_values('t0').reference_weight.iloc[-1] if len(rr) else np.nan)
    out['reference_weight'] = ref
    out['pct_reference'] = (out.weight / out.reference_weight).where(lambda v: v.between(.6, 1.4))
    return out


if __name__ == '__main__':
    fetch(overwrite='--overwrite' in sys.argv)

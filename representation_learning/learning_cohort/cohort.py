"""
The learning cohort (selection and QC only; analyses are in representation_learning/learning_overview/): every Brainwide Map mouse (Alyx project tag `ibl_neuropixel_brainwide_01`, taken from the SUBJECT's
project list), its training sessions and its training-status dates (representation_learning/learning_cohort/).

Steps (each cached in data/training/learning_cohort/):
    fetch_subjects()   BWM subjects + their Alyx training-status history (subject json `trained_criteria`:
                       in_training, trained_1a, trained_1b, ready4ephysrig, ...; dates are NOT strictly ordered, e.g.
                       a mouse can be flagged `untrainable` and later reach trained_1b)
    fetch_sessions()   all trainingChoiceWorld / biasedChoiceWorld / ephysChoiceWorld sessions of those subjects
    fetch_trials()     per subject, IBL's aggregate trials table (`_ibl_subjectTrials.table`: every session's trials,
                       tagged or not) and IBL's own aggregate training-status table (`_ibl_subjectTraining.table`)
                       -> trials/<subject>.pqt, training_alyx/<subject>.pqt
    fetch_sessions_by_subject()  every Alyx session of each subject (any protocol, any project) -> sessions_all.pqt,
                       to find sessions with no extracted trials
    training_status()  the IBL criterion recomputed from the trials (brainbox.behavior.training): for every training
                       date, the window of that date and the two previous training dates (same-day sessions merged),
                       criterion_1a and criterion_1b -> status.pqt
    mouse_table()      per mouse: first training date, trained date (trained_1a, else trained_1b), training sessions /
                       days up to and including the trained date, learner flag, non-learner flag (no trained date and
                       >= MIN_NONLEARNER_SESSIONS training sessions), and everything the QC needs.

Alyx sometimes refuses a request from an older ONE with HTTP 426 ('ONE out of date'); `_retry` repeats it.
"""
import sys
import time
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'paper-individuality' / 'data' / 'training' / 'learning_cohort'
PROJECT = 'ibl_neuropixel_brainwide_01'
PROTOCOLS = ('trainingChoiceWorld', 'biasedChoiceWorld', 'ephysChoiceWorld')
MIN_NONLEARNER_SESSIONS = 40


def _one():
    from one.api import ONE
    return ONE(mode='remote')


def _retry(fn, *a, tries=10, **k):
    import requests
    for i in range(tries):
        try:
            return fn(*a, **k)
        except requests.HTTPError:
            time.sleep(2 + i)
    raise RuntimeError(f'Alyx refused {tries} times')


def _collect(lazy):
    import requests
    out, i, n = [], 0, len(lazy)
    while i < n:
        try:
            x = lazy[i]
        except requests.HTTPError:
            time.sleep(2)
            continue
        out.append(x)
        i += 1
    return out


def fetch_subjects(overwrite=False):
    f = OUT / 'subjects.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    one = _one()
    subs = _collect(_retry(one.alyx.rest, 'subjects', 'list', project=PROJECT))
    rows = []
    for s in subs:
        d = _retry(one.alyx.rest, 'subjects', 'read', id=s['nickname'])
        tc = (d.get('json') or {}).get('trained_criteria') or {}
        row = dict(subject=s['nickname'], lab=s['lab'], sex=s['sex'], birth_date=s['birth_date'], death_date=s['death_date'],
                   projects=','.join(s.get('projects') or []))
        for k, v in tc.items():
            row[f'status_{k}'] = v[0] if isinstance(v, (list, tuple)) and v else None
            row[f'status_{k}_eid'] = v[1] if isinstance(v, (list, tuple)) and len(v) > 1 else None
        rows.append(row)
    S = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_parquet(f)
    return S


def fetch_sessions(overwrite=False):
    f = OUT / 'sessions.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    one = _one()
    subjects = set(fetch_subjects().subject)
    rows = []
    for proto in PROTOCOLS:
        for x in _collect(_retry(one.alyx.rest, 'sessions', 'list', task_protocol=proto, projects=PROJECT)):
            rows.append(dict(subject=x['subject'], lab=x['lab'], eid=x['id'], start_time=x['start_time'], date=x['start_time'][:10],
                             number=x.get('number'), protocol=proto, task_protocol=x['task_protocol']))
    S = pd.DataFrame(rows)
    S = S[S.subject.isin(subjects)].drop_duplicates('eid').sort_values(['subject', 'start_time']).reset_index(drop=True)
    S.to_parquet(f)
    return S


TRIAL_COLS = ['session', 'session_start_time', 'task_protocol', 'protocol_number', 'intervals_0', 'intervals_1',
              'stimOn_times', 'goCue_times', 'response_times', 'feedback_times', 'firstMovement_times', 'choice',
              'feedbackType', 'contrastLeft', 'contrastRight', 'probabilityLeft', 'rewardVolume', 'quiescence']


def _fetch_one_subject(m):
    import warnings
    warnings.filterwarnings('ignore')
    ft, fg = OUT / 'trials' / f'{m}.pqt', OUT / 'training_alyx' / f'{m}.pqt'
    if ft.exists() and fg.exists():
        return m, 'cached'
    one = _one()
    msg = []
    for f, name in ((ft, '_ibl_subjectTrials.table'), (fg, '_ibl_subjectTraining.table')):
        if f.exists():
            continue
        for i in range(6):
            try:
                d = one.load_aggregate('subjects', m, name)
                d = d[[c for c in TRIAL_COLS if c in d]] if 'Trials' in name else d.reset_index()
                f.parent.mkdir(parents=True, exist_ok=True)
                d.to_parquet(f)
                msg.append('ok')
                break
            except Exception as e:
                err = f'{type(e).__name__}: {e}'[:120]
                if 'HTTP' not in err and '426' not in err:
                    msg.append(err); break
                time.sleep(3 + 2 * i)
        else:
            msg.append('alyx refused')
    return m, '; '.join(msg)


def fetch_trials(n_jobs=8):
    from joblib import Parallel, delayed
    subs = fetch_subjects().subject.tolist()
    res = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_fetch_one_subject)(m) for m in subs)
    log = pd.DataFrame(res, columns=['subject', 'fetch'])
    log.to_parquet(OUT / 'fetch_log.pqt')
    return log


def fetch_sessions_by_subject(overwrite=False):
    f = OUT / 'sessions_all.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    one = _one()
    rows = []
    for m in fetch_subjects().subject:
        for x in _collect(_retry(one.alyx.rest, 'sessions', 'list', subject=m)):
            rows.append(dict(subject=x['subject'], lab=x['lab'], eid=x['id'], start_time=x['start_time'],
                             date=x['start_time'][:10], number=x.get('number'), task_protocol=x.get('task_protocol') or '',
                             projects=','.join(x.get('projects') or [])))
    S = pd.DataFrame(rows).drop_duplicates('eid').sort_values(['subject', 'start_time']).reset_index(drop=True)
    S.to_parquet(f)
    return S


def _fetch_session_trials(m, eid, start_time, task_protocol):
    """Trials of one session (for mice / sessions missing from IBL's aggregate table) -> trials_sessions/<eid>.pqt."""
    import warnings
    warnings.filterwarnings('ignore')
    f = OUT / 'trials_sessions' / f'{eid}.pqt'
    if f.exists():
        return eid, 'cached'
    one = _one()
    for i in range(6):
        try:
            tr = one.load_object(eid, 'trials', collection='alf', query_type='remote')
            cols = {}
            for k, v in tr.items():
                v = np.asarray(v)
                if k == 'intervals' and v.ndim == 2:
                    cols['intervals_0'], cols['intervals_1'] = v[:, 0], v[:, 1]
                elif k == 'quiescencePeriod' and v.ndim == 1:      # aggregate tables call it 'quiescence'
                    cols['quiescence'] = v
                elif k in TRIAL_COLS and v.ndim == 1:
                    cols[k] = v
            n = len(cols.get('choice', []))
            d = pd.DataFrame({k: v for k, v in cols.items() if len(v) == n})
            d['session'], d['session_start_time'], d['task_protocol'] = eid, start_time, task_protocol
            f.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(f)
            return eid, 'ok'
        except Exception as e:
            err = f'{type(e).__name__}: {e}'[:120]
            if 'HTTP' not in err:
                return eid, err
            time.sleep(3 + 2 * i)
    return eid, 'alyx refused'


def fetch_missing_trials(n_jobs=8):
    """Every Alyx training session of a BWM mouse that is absent from the aggregate tables."""
    from joblib import Parallel, delayed
    A = fetch_sessions_by_subject()
    A = A[A.task_protocol.map(_protocol) == 'training']
    have = set()
    for f in (OUT / 'trials').glob('*.pqt'):
        have |= set(pd.read_parquet(f, columns=['session']).session.astype(str))
    todo = A[~A.eid.isin(have)]
    res = Parallel(n_jobs=n_jobs)(delayed(_fetch_session_trials)(r.subject, r.eid, r.start_time, r.task_protocol)
                                  for r in todo.itertuples())
    log = todo[['subject', 'eid']].assign(fetch=[x for _, x in res])
    log.to_parquet(OUT / 'fetch_sessions_log.pqt')
    return log


def _backfill_quiescence_one(eid):
    f = OUT / 'trials_sessions' / f'{eid}.pqt'
    d = pd.read_parquet(f)
    if 'quiescence' in d:
        return 'has'
    one = _one()
    for i in range(6):
        try:
            q = np.asarray(one.load_dataset(eid, '_ibl_trials.quiescencePeriod.npy', collection='alf'))
            if len(q) != len(d):
                return 'length mismatch'
            d['quiescence'] = q
            d.to_parquet(f)
            return 'ok'
        except Exception as e:
            err = f'{type(e).__name__}: {e}'[:80]
            if 'HTTP' not in err:
                return err
            time.sleep(3 + 2 * i)
    return 'alyx refused'


def backfill_quiescence(n_jobs=12):
    """Per-session loads made before the quiescencePeriod -> quiescence fix lack the column; add it."""
    from joblib import Parallel, delayed
    eids = [f.stem for f in (OUT / 'trials_sessions').glob('*.pqt')]
    return pd.Series(Parallel(n_jobs=n_jobs)(delayed(_backfill_quiescence_one)(e) for e in eids), index=eids)


ONE_CACHE = pathlib.Path.home() / 'Downloads' / 'ONE' / 'alyx.internationalbrainlab.org'


def backfill_quiescence_local():
    """As backfill_quiescence, but reading _ibl_trials.quiescencePeriod.npy from the local ONE cache (the per-session
    loads downloaded it): session folder lab/Subjects/subject/date/number, date = Alyx date or +-1 day (Alyx start
    times can be UTC); accepted only when its length matches the trials table."""
    A = fetch_sessions_by_subject().set_index('eid')
    out = {}
    for f in (OUT / 'trials_sessions').glob('*.pqt'):
        e = f.stem
        d = pd.read_parquet(f)
        if 'quiescence' in d:
            out[e] = 'has'; continue
        r = A.loc[e]
        day = pd.Timestamp(r.date)
        res = 'not in cache'
        for dd in (day, day + pd.Timedelta(days=1), day - pd.Timedelta(days=1)):
            base = ONE_CACHE / r.lab / 'Subjects' / r.subject / dd.strftime('%Y-%m-%d') / f'{int(r.number):03d}' / 'alf'
            c = sorted(base.glob('**/_ibl_trials.quiescencePeriod*.npy'))
            if c:
                q = np.load(c[-1])
                if len(q) == len(d):
                    d['quiescence'] = q; d.to_parquet(f); res = 'ok'
                else:
                    res = 'length mismatch'
                break
        out[e] = res
    return pd.Series(out)


QC_CHECKS = ['_task_audio_pre_trial', '_task_correct_trial_event_sequence', '_task_detected_wheel_moves', '_task_errorCue_delays',
             '_task_error_trial_event_sequence', '_task_goCue_delays', '_task_iti_delays', '_task_n_trial_events',
             '_task_negative_feedback_stimOff_delays', '_task_passed_trial_checks', '_task_positive_feedback_stimOff_delays',
             '_task_response_feedback_delays', '_task_response_stimFreeze_delays', '_task_reward_volume_set',
             '_task_reward_volumes', '_task_stimFreeze_delays', '_task_stimOff_delays', '_task_stimOff_itiIn_delays',
             '_task_stimOn_delays', '_task_stimOn_goCue_delays', '_task_stimulus_move_before_goCue', '_task_trial_length',
             '_task_wheel_freeze_during_quiescence', '_task_wheel_integrity', '_task_wheel_move_before_feedback',
             '_task_wheel_move_during_closed_loop', '_task_wheel_move_during_closed_loop_bpod']
QC_BINS = (0.5, 0.9, 0.99)               # IBL convention: >= 0.99 PASS, >= 0.9 WARNING
QC_ENUM = {0: 'NOT_SET', 10: 'PASS', 30: 'WARNING', 40: 'FAIL', 50: 'CRITICAL'}


def _qc_subject(m):
    """Reading each session's extended_qc is slow (~30-40 s per session on Alyx), so the values are binned with
    server-side filters instead: per subject and check, the sessions below each threshold in QC_BINS (fast list
    queries); plus the overall session qc."""
    import requests
    from one.api import ONE
    one = ONE(mode='remote')

    def q(dj):
        for i in range(8):
            try:
                return {x['id'] for x in one.alyx.rest('sessions', 'list', subject=m, django=dj)}
            except requests.HTTPError:
                time.sleep(2 + i)
        return None
    out = {}
    for v, name in QC_ENUM.items():
        for e in q(f'qc,{v}') or ():
            out.setdefault(e, {})['qc'] = name
    for c in QC_CHECKS:
        for th in QC_BINS:
            for e in q(f'extended_qc__{c}__lt,{th}') or ():
                d = out.setdefault(e, {})
                d[c] = min(d.get(c, 1.0), th)                 # value is below th (smallest threshold it fails)
        for e in q(f'extended_qc__{c}__gte,{QC_BINS[-1]}') or ():
            out.setdefault(e, {}).setdefault(c, 1.0)          # >= 0.99
    return [dict(eid=e, subject=m, **d) for e, d in out.items()]


def fetch_session_qc(n_jobs=8, overwrite=False):
    """IBL's session QC for every session of the BWM subjects: overall `qc` (PASS / WARNING / FAIL / CRITICAL / NOT_SET)
    and, per `_task_*` check of extended_qc, the bin of its value (fraction of trials passing): 1.0 = >= 0.99,
    0.99 = [0.9, 0.99), 0.9 = [0.5, 0.9), 0.5 = < 0.5, NaN = check not computed. -> session_qc.pqt"""
    f = OUT / 'session_qc.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, backend='threading')(delayed(_qc_subject)(m) for m in fetch_subjects().subject)
    R = pd.DataFrame([r for rr in res for r in rr])
    R.to_parquet(f)
    return R


def subject_trials(m):
    """Aggregate table + any separately fetched sessions of mouse m."""
    parts = []
    f = OUT / 'trials' / f'{m}.pqt'
    if f.exists():
        parts.append(pd.read_parquet(f))
    A = fetch_sessions_by_subject()
    for e in A.eid[A.subject == m]:
        g = OUT / 'trials_sessions' / f'{e}.pqt'
        if g.exists():
            parts.append(pd.read_parquet(g))
    if not parts:
        return None
    T = pd.concat(parts, ignore_index=True)
    T['session'] = T.session.astype(str)
    # aggregate tables hold datetimes, per-session loads Alyx strings; Alyx sometimes stores a placeholder start of
    # exactly 22:00 / 23:00 UTC on the previous day (14 of ~5000 sessions) -> move those to the next midnight
    st = pd.to_datetime(T.session_start_time.astype(str), format='ISO8601')
    ph = (st.dt.minute == 0) & (st.dt.second == 0) & (st.dt.microsecond == 0) & st.dt.hour.isin([22, 23])
    T['session_start_time'] = st.where(~ph, st.dt.normalize() + pd.Timedelta(days=1))
    return T


def load_trials(m):
    return pd.read_parquet(OUT / 'trials' / f'{m}.pqt')


def _protocol(tp):
    tp = str(tp)
    return 'training' if 'trainingChoiceWorld' in tp else 'biased' if 'biasedChoiceWorld' in tp else \
        'ephys' if 'ephysChoiceWorld' in tp else 'habituation' if 'habituation' in tp else 'other'


def _status_one(m):
    """Every training date of mouse m: the IBL 3-date window ending there, criterion_1a / 1b."""
    import warnings
    warnings.filterwarnings('ignore')
    from iblutil.util import Bunch
    from brainbox.behavior import training as bt
    T = subject_trials(m)
    if T is None:
        return []
    T['protocol'] = T.task_protocol.map(_protocol)
    T['date'] = pd.to_datetime(T.session_start_time).dt.strftime('%Y-%m-%d')
    T = T[T.protocol == 'training']
    dates = sorted(T.date.unique())
    by_date = {d: Bunch({k: g[k].to_numpy(float) for k in bt.TRIALS_KEYS}) for d, g in T.groupby('date')}
    rows = []
    for i, d in enumerate(dates):
        w = dates[max(0, i - 2):i + 1]
        row = dict(subject=m, date=d, training_day=i + 1, n_sessions_date=T[T.date == d].session.nunique(),
                   n_trials_date=len(by_date[d].choice), window=','.join(w))
        if len(w) == 3:
            tri = {k: by_date[k] for k in w}
            try:
                allt = bt.concatenate_trials(tri)
                sc = np.unique(bt.get_signed_contrast(allt))
                perf, n, psych, rt = bt.compute_training_info(tri, allt)
                p1a, _ = bt.criterion_1a(psych, n, perf, sc)
                p1b, _ = bt.criterion_1b(psych, n, perf, rt, sc)
                row.update(pass_1a=bool(p1a), pass_1b=bool(p1b), bias=psych[0], threshold=psych[1], lapse_low=psych[2],
                           lapse_high=psych[3], perf_easy_min=float(np.min(perf)), n_trials_min=int(np.min(n)), rt0=rt,
                           has_zero=bool(np.any(sc == 0)))
            except Exception as e:
                row.update(error=f'{type(e).__name__}: {e}'[:120])
        rows.append(row)
    return rows


def training_status(n_jobs=12, overwrite=False):
    f = OUT / 'status.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(_status_one)(m) for m in fetch_subjects().subject)
    S = pd.DataFrame([r for rr in res for r in rr])
    S.to_parquet(f)
    return S


GAP_DAYS = 10                # a gap between consecutive training dates longer than this is flagged
MIN_SESSION_TRIALS = 50       # sessions below this are flagged as aborted


def session_table():
    """One row per training session of a BWM mouse, with its trial-level QC. A session is a training session if its
    trials table says trainingChoiceWorld, or (no trials) if Alyx does. Alyx's task_protocol is empty for some sessions
    and its start_time is sometimes a midnight placeholder in UTC (the previous day), so dates and protocols come from
    the trials table whenever there is one."""
    A = fetch_sessions_by_subject()
    rows = []
    for m, a in A.groupby('subject'):
        T = subject_trials(m)
        have = {} if T is None else {e: x for e, x in T.groupby('session')}
        for r in a.itertuples():
            x = have.get(r.eid)
            proto = _protocol(x.task_protocol.iloc[0] if x is not None else r.task_protocol)
            if proto != 'training':
                continue
            row = dict(subject=m, lab=r.lab, eid=r.eid, alyx_start_time=r.start_time, has_trials=x is not None,
                       date=pd.Timestamp(x.session_start_time.iloc[0]).strftime('%Y-%m-%d') if x is not None else r.date,
                       start_time=str(x.session_start_time.iloc[0]) if x is not None else r.start_time)
            if x is not None:
                sc = np.abs(np.nan_to_num(x.contrastLeft.to_numpy(float)) - np.nan_to_num(x.contrastRight.to_numpy(float)))
                dur = (x.intervals_1 - x.intervals_0).to_numpy(float)
                row.update(n_trials=len(x), frac_correct=float((x.feedbackType > 0).mean()),
                           perf_easy=float((x.feedbackType[sc >= .5] > 0).mean()) if (sc >= .5).any() else np.nan,
                           min_contrast=float(sc.min()), n_contrasts=int(len(np.unique(sc))),
                           frac_nan_choice=float(x.choice.isna().mean()), frac_nan_stimon=float(x.stimOn_times.isna().mean()),
                           frac_bad_interval=float(1 - (np.isfinite(dur) & (dur > 0)).mean()) if len(dur) else 1.0,
                           minutes=float((np.nanmax(x.intervals_1) - np.nanmin(x.intervals_0)) / 60))
            rows.append(row)
        for e in set(have) - set(a.eid):            # in the aggregate but not in the Alyx list (should not happen)
            x = have[e]
            if _protocol(x.task_protocol.iloc[0]) == 'training':
                rows.append(dict(subject=m, lab=a.lab.iloc[0], eid=e, has_trials=True, not_in_alyx_list=True,
                                 date=pd.Timestamp(x.session_start_time.iloc[0]).strftime('%Y-%m-%d'),
                                 start_time=str(x.session_start_time.iloc[0]), n_trials=len(x)))
    Q = pd.DataFrame(rows)
    Q['n_same_date'] = Q.groupby(['subject', 'date']).eid.transform('size')
    Q['dup_start'] = Q.duplicated(['subject', 'start_time'], keep=False)
    Q['aborted'] = Q.has_trials & (Q.n_trials < MIN_SESSION_TRIALS)
    Q['bad_trials'] = Q.has_trials & ((Q.frac_nan_choice > .05) | (Q.frac_bad_interval > .05))
    Q['session_ok'] = Q.has_trials & ~Q.aborted & ~Q.bad_trials & ~Q.dup_start
    return Q.sort_values(['subject', 'start_time']).reset_index(drop=True)


def mouse_table(Q=None):
    """One row per BWM mouse with training sessions: recomputed trained date (first date whose 3-date window passes
    criterion_1a, else 1b), learning speed, Alyx comparison and mouse-level QC flags."""
    subs = fetch_subjects().set_index('subject')
    St = training_status()
    Q = session_table() if Q is None else Q
    A = fetch_sessions_by_subject()
    A['protocol'] = A.task_protocol.map(_protocol)
    rows = []
    for m, q in Q.groupby('subject'):
        s = subs.loc[m]
        st = St[St.subject == m].sort_values('date')
        p1a = st[st.pass_1a == True]
        p1b = st[st.pass_1b == True]
        pas = p1a if len(p1a) else p1b
        d_tr = pas.date.iloc[0] if len(pas) else None
        if not q.has_trials.any():
            continue
        dates = sorted(set(q.date[q.has_trials]) | set(st.date))      # same as the status table's dates
        upto = [d for d in dates if d_tr is None or d <= d_tr]
        gaps = np.diff(pd.to_datetime(pd.Series(upto)).values).astype('timedelta64[D]').astype(int) if len(upto) > 1 else np.array([0])
        a = A[A.subject == m]
        later = a[a.protocol.isin(['biased', 'ephys'])]
        first = q[q.has_trials].iloc[0]
        alyx = s.get('status_trained_1a') if isinstance(s.get('status_trained_1a'), str) else s.get('status_trained_1b')
        alyx = alyx if isinstance(alyx, str) else None
        qq = q[q.date.isin(upto)]
        rows.append(dict(
            subject=m, lab=s.lab, sex=s.sex, first_training=dates[0], last_training=dates[-1],
            n_training_dates=len(dates), n_training_sessions=len(q),
            trained_date=d_tr, trained_criterion=('1a' if len(p1a) else '1b') if d_tr else None,
            trained_1a_date=p1a.date.iloc[0] if len(p1a) else None, trained_1b_date=p1b.date.iloc[0] if len(p1b) else None,
            days_to_trained=dates.index(d_tr) if d_tr in dates else np.nan,          # training dates strictly before it
            alyx_trained_date=alyx,
            alyx_delta_days=(pd.Timestamp(d_tr) - pd.Timestamp(alyx)).days if d_tr and alyx else np.nan,
            first_biased=later.date.min() if len(later) else None,
            # QC
            biased_before_training=bool(len(later) and later.date.min() < dates[0]),
            n_habituation=int(((a.protocol == 'habituation') & (a.date <= dates[0])).sum()),
            first_min_contrast=first.get('min_contrast'), first_perf_easy=first.get('perf_easy'),
            first_n_contrasts=first.get('n_contrasts'),
            n_missing_trials_upto=int((~qq.has_trials).sum()), n_aborted_upto=int(qq.aborted.sum()),
            n_bad_upto=int((~qq.session_ok).sum()), max_gap_days=int(gaps.max()) if len(gaps) else 0,
            n_gaps_upto=int((gaps > GAP_DAYS).sum()),
        ))
    M = pd.DataFrame(rows).set_index('subject')
    M['learner'] = M.trained_date.notna()
    M['nonlearner'] = ~M.learner & (M.n_training_dates >= MIN_NONLEARNER_SESSIONS)
    # promoted: never passed on training sessions but moved on to biased / ephys by the experimenter. Their best window
    # among the last 5 training dates: how many of the 1a criteria it fails (1 = near-learner, e.g. only the threshold)
    M['promoted'] = ~M.learner & M.first_biased.notna()
    M['promoted_n_fail'] = np.nan
    for m in M.index[M.promoted]:
        w = St[(St.subject == m) & St.pass_1a.notna()].sort_values('date').tail(5)
        if len(w):
            b = w.iloc[int(np.argmax(w.perf_easy_min.values))]
            # (python ints: numpy bool + numpy bool is a logical OR, not a count)
            M.loc[m, 'promoted_n_fail'] = sum(int(bool(x)) for x in (
                b.perf_easy_min <= .8, b.n_trials_min <= 200, not b.has_zero, abs(b.bias) >= 16, b.threshold >= 19,
                max(b.lapse_low, b.lapse_high) >= .2))
    M['promoted_near'] = M.promoted & (M.promoted_n_fail == 1)
    # groups (decided with Ines, 2026-12-02): non-learners = never passed with >= 40 training sessions, promoted or not;
    # promoted near-learners with < 40 sessions are kept for descriptive analyses (e.g. tensor) but not learning speed;
    # other promoted mice (< 40 sessions, clearly not learned) and mice that stopped before 40 sessions are dropped
    M['group'] = np.select([M.learner, M.nonlearner, M.promoted_near, M.promoted],
                           ['learner', 'nonlearner', 'promoted_near', 'promoted_excluded'], 'stopped_early')
    M['use_learning_speed'] = M.group.isin(['learner', 'nonlearner'])
    M['use_descriptive'] = M.group.isin(['learner', 'nonlearner', 'promoted_near'])
    # naive start. NOT the contrast set: the staircase can add 25 % / 12.5 % within the first session (DY_007, DY_010,
    # PL034-37 all start day 1 on 100 / 50 % only and progress mid-session). Flagged instead: a biased session before
    # training, or day-1 easy performance > 85 % (cohort 99th percentile 0.79; PL034-37, which also have no
    # habituation session on Alyx -> trained before, under another name or rig)
    M['flag_not_naive'] = M.biased_before_training | (M.first_perf_easy > .85)
    M['flag_missing'] = M.n_missing_trials_upto > 0
    M['flag_gap'] = M.n_gaps_upto > 0
    M['flag_alyx_mismatch'] = M.alyx_delta_days.abs() > 0
    M['flag_too_short'] = ~M.learner & ~M.nonlearner
    # incomplete learning curve (decided with Ines, 2026-12-06; exclude from every learning analysis): the curve does not
    # start at the beginning of training = not naive at the first recorded training session (PL034-37). Training dates
    # or sessions without trial data are fine (flag_missing is mostly an empty second session on a date that has data).
    M['flag_incomplete_curve'] = M.flag_not_naive
    return M


if __name__ == '__main__':
    t = time.time()
    S = fetch_subjects(overwrite='--overwrite' in sys.argv); print(len(S), 'subjects', round(time.time() - t), 's', flush=True)
    E = fetch_sessions(overwrite='--overwrite' in sys.argv); print(len(E), 'sessions', round(time.time() - t), 's', flush=True)
    if '--trials' in sys.argv:
        print(fetch_trials().fetch.value_counts().to_string(), round(time.time() - t), 's', flush=True)
        A = fetch_sessions_by_subject(overwrite='--overwrite' in sys.argv); print(len(A), 'Alyx sessions (by subject)', round(time.time() - t), 's', flush=True)
        print(fetch_missing_trials().fetch.str[:40].value_counts().to_string(), flush=True)
        St = training_status(overwrite=True); print(len(St), 'training dates scored', round(time.time() - t), 's', flush=True)
    else:
        M = mouse_table()
        print(M[['learner', 'nonlearner']].value_counts().to_string())

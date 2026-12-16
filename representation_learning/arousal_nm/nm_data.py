"""
Arousal-related neuromodulators during training: serotonin (Sert-Cre), noradrenaline (Dbh-Cre, Th-Cre) and
acetylcholine (ChAT-Cre) photometry mice of the Mainen lab (Ai148 x Cre, GCaMP6f), processed like the Bougrova dopamine
mice (dopamine/bougrova/bg_photometry.py). Analyses in arousal_nm/*.ipynb.

Data are loaded with the standard ONE API (one.load_dataset, files cached in the ONE cache directory).

    LINES                    Alyx line -> neuromodulator
    inventory(overwrite)     every session of every mouse of LINES that has photometry in at least one session:
                             protocol, class (habituation / training / biased / ephys / passive / other), date, number.
                             Cached: OUT / inventory_sessions.pqt
    trials(eid)              trials table (alf or alf/task_00)
    session_table(overwrite) per training session: n_trials, n_rewards, contrasts shown, easy accuracy (|c| >= .5),
                             median response time, minutes, has_signal; day = training-date rank, order = session rank.
                             Cached
    day_table(), milestones()  as dopamine/da_behaviour: per mouse x date; c25 = first day with the 25 % contrast,
                             e80 = first day >= 80 % easy with >= 200 trials (days_to_* = day - 1)
    signal(eid, method)      per fibre, dF/F (%) at 50 Hz over the task period (first trial start - 60 s .. last trial
                             end + 60 s), `valid` samples only, as bg_photometry.signal: 'paper' = 470 nm vs its centred
                             60 s rolling mean; 'isosbestic' = the same for 470 and 415, 415 regressed out of 470;
                             window_s sets the rolling window (a longer window keeps slower fluctuations)
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
OUT = RL.parent / 'paper-individuality' / 'data' / 'training' / 'nm_cohort'
LINES = {'Ai148xSert': '5HT', 'Ai148xDbh': 'NE', 'Ai148xTh': 'NE', 'Ai148xChat': 'ACh', 'Ai148xChAT': 'ACh'}
CLASSES = ['habituation', 'training', 'biased', 'ephys', 'passive']
FS = 50.
EASY = .5

_ONE = None


def one():
    global _ONE
    if _ONE is None:
        from one.api import ONE
        _ONE = ONE(base_url='https://alyx.internationalbrainlab.org', silent=True)
    return _ONE


def session_class(protocol):
    p = str(protocol).lower()
    return next((k for k in CLASSES if k in p), 'other')


def inventory(overwrite=False):
    f = OUT / 'inventory_sessions.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    o = one()
    subs = [s for s in o.alyx.rest('subjects', 'list', lab='mainenlab') if s.get('line') in LINES]
    rows = []
    for s in subs:
        sig = o.alyx.rest('datasets', 'list', subject=s['nickname'], name='photometry.signal.pqt') or []
        has = {d['session'].split('/')[-1] for d in sig if d.get('session')}
        if not has:
            continue
        for x in o.alyx.rest('sessions', 'list', subject=s['nickname']):
            rows.append(dict(subject=s['nickname'], line=s['line'], nm=LINES[s['line']], sex=s.get('sex'),
                             eid=x['id'], start_time=x['start_time'], date=x['start_time'][:10], number=x['number'],
                             protocol=x['task_protocol'], session_class=session_class(x['task_protocol']),
                             has_signal=x['id'] in has))
    S = pd.DataFrame(rows).sort_values(['subject', 'start_time']).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_parquet(f)
    return S


def trials(eid):
    f = ALF / eid / '_ibl_trials.table.pqt'
    if f.exists():
        return pd.read_parquet(f)
    from one.alf.exceptions import ALFObjectNotFound
    o = one()
    for col in ('alf', 'alf/task_00'):
        try:
            return o.load_dataset(eid, '_ibl_trials.table.pqt', collection=col)
        except (ALFObjectNotFound, Exception):
            continue
    t = None
    for col in ('alf', 'alf/task_00'):
        try:
            t = o.load_object(eid, 'trials', collection=col)
            break
        except Exception:
            continue
    if t is None:
        raise FileNotFoundError(f'no trials for {eid}')
    n = len(t['intervals'])
    return type(t)({k: v for k, v in t.items() if len(v) == n}).to_df()


def _perf(eid):
    row = dict(eid=eid)
    try:
        t = trials(eid)
        c = np.nan_to_num(t.contrastLeft.to_numpy(float)) + np.nan_to_num(t.contrastRight.to_numpy(float))
        go = t.choice.to_numpy() != 0
        ok = t.feedbackType.to_numpy() == 1
        easy = go & (c >= EASY)
        rt = (t.response_times - t.goCue_times).to_numpy()
        i0 = t.intervals_0 if 'intervals_0' in t else t['intervals'][:, 0]
        i1 = t.intervals_1 if 'intervals_1' in t else t['intervals'][:, 1]
        row.update(n_trials=len(t), n_go=int(go.sum()), n_rewards=int(ok.sum()),
                   contrasts=','.join(str(x) for x in np.unique(np.round(c, 4))), min_contrast=float(c[c > 0].min()) if (c > 0).any() else np.nan,
                   has_zero=bool((c == 0).any()), perf_easy=ok[easy].mean() if easy.any() else np.nan,
                   frac_correct=ok[go].mean() if go.any() else np.nan, p_nogo=1 - go.mean(),
                   rt_median=np.nanmedian(rt[go]) if go.any() else np.nan, minutes=(np.nanmax(i1) - np.nanmin(i0)) / 60)
    except Exception as e:
        row['error'] = f'{type(e).__name__}: {e}'[:200]
    return row


def session_table(overwrite=False):
    f = OUT / 'session_table.pqt'
    S = inventory()
    S = S[S.session_class == 'training'].copy()
    if f.exists() and not overwrite:
        P = pd.read_parquet(f)
        todo = [e for e in S.eid if e not in set(P.eid)]
    else:
        P, todo = pd.DataFrame(), list(S.eid)
    if todo:
        P = pd.concat([P, pd.DataFrame([_perf(e) for e in todo])], ignore_index=True)
        P.to_parquet(f)
    T = S.merge(P, on='eid', how='left')
    T['date'] = pd.to_datetime(T.date)
    T = T.sort_values(['subject', 'start_time']).reset_index(drop=True)
    T['order'] = T.groupby('subject').cumcount() + 1
    T['day'] = T.groupby('subject').date.rank(method='dense').astype(int)
    return T


def day_table():
    T = session_table()
    T = T[T.n_trials.notna()]
    g = T.groupby(['subject', 'day'])
    return pd.DataFrame(dict(nm=g.nm.first(), date=g.date.first(), n_sessions=g.size(), n_trials=g.n_trials.sum(),
                             n_rewards=g.n_rewards.sum(), min_contrast=g.min_contrast.min(), minutes=g.minutes.sum(),
                             perf_easy=(T.perf_easy * T.n_go).groupby([T.subject, T.day]).sum() / g.n_go.sum(),
                             rt_median=g.rt_median.median(), has_signal=g.has_signal.any(),
                             protocol=g.protocol.first())).reset_index()


def milestones():
    D = day_table()
    rows = []
    for s, g in D.groupby('subject'):
        c25 = g[g.min_contrast <= .25 + 1e-6].day.min()
        e80 = g[(g.perf_easy >= .8) & (g.n_trials >= 200)].day.min()
        rows.append(dict(subject=s, nm=g.nm.iloc[0], last_day=g.day.max(), c25=c25, e80=e80))
    M = pd.DataFrame(rows).set_index('subject')
    M['days_to_c25'] = M.c25 - 1
    M['days_to_e80'] = M.e80 - 1
    return M


def photometry(eid):
    a = ALF / eid
    if (a / 'photometry.signal.pqt').exists():
        return pd.read_parquet(a / 'photometry.signal.pqt'), pd.read_parquet(a / 'photometryROI.locations.pqt')
    o = one()
    sig = o.load_dataset(eid, 'photometry.signal.pqt', collection='alf/photometry')
    roi = o.load_dataset(eid, 'photometryROI.locations.pqt', collection='alf/photometry')
    return sig, roi


def _dff(v, t, window_s=60.):
    fr = 1 / np.median(np.diff(t))
    F = pd.Series(v).rolling(int(window_s * fr), center=True, min_periods=int(window_s * fr) // 2).mean().to_numpy()
    return (v - F) / F


def signal(eid, method='paper', window_s=60., pad=60., loaded=None):
    """-> (DataFrame(times, <one column per fibre ROI>), ROI table). dF/F in %. loaded = (signal, roi, trials) from
    another data store (dopamine/da_baseline); 'include' is used as the valid flag when there is no 'valid' column."""
    sig, roi, tr = loaded if loaded is not None else (*photometry(eid), trials(eid))
    t0, t1 = np.nanmin(tr.intervals_0) - pad, np.nanmax(tr.intervals_1) + pad
    ok = sig.valid.astype(bool) if 'valid' in sig else sig.include.astype(bool) if 'include' in sig else np.ones(len(sig), bool)
    out = None
    for col in roi.index:
        s470 = sig[(sig.wavelength == 470) & ok & sig.times.between(t0 - 2 * window_s, t1 + 2 * window_s)]
        t = s470.times.to_numpy(); d = _dff(s470[col].to_numpy(float), t, window_s)
        if method == 'isosbestic':
            s415 = sig[(sig.wavelength == 415) & ok & sig.times.between(t0 - 2 * window_s, t1 + 2 * window_s)]
            d415 = np.interp(t, s415.times.to_numpy(), _dff(s415[col].to_numpy(float), s415.times.to_numpy(), window_s))
            m = np.isfinite(d) & np.isfinite(d415) & (t >= t0) & (t <= t1)
            d = d - np.polyval(np.polyfit(d415[m], d[m], 1), d415)
        if out is None:
            grid = np.arange(max(t0, t[0]), min(t1, t[-1]), 1 / FS)
            out = pd.DataFrame(dict(times=grid))
        m = np.isfinite(d)
        out[col] = 100 * np.interp(out.times.to_numpy(), t[m], d[m])
    return out, roi


# ------------------------------------------------------------------------------------------------
# Files: dataset records per mouse (one list query per dataset name), downloaded with AlyxClient.download_file
# ------------------------------------------------------------------------------------------------
NAMES = ['_ibl_trials.table.pqt', '_ibl_wheel.position.npy', '_ibl_wheel.timestamps.npy',
         'photometry.signal.pqt', 'photometryROI.locations.pqt']
ALF = OUT / 'alf'


def file_records(overwrite=False, subjects=None, f=None):
    """subjects / f: another set of mice and its own cache file (default: the inventory mice)."""
    f = f or OUT / 'inventory_files.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    o = one()
    rows = []
    for s in (subjects if subjects is not None else inventory().subject.unique()):
        for name in NAMES:
            for d in o.alyx.rest('datasets', 'list', subject=s, name=name) or []:
                fr = [r for r in d.get('file_records', []) if r.get('data_url') and r.get('exists')
                      and 'flatiron' in r.get('data_repository', '')]
                if not fr or not d.get('session'):
                    continue
                rows.append(dict(subject=s, eid=d['session'].split('/')[-1], name=name, collection=d.get('collection'),
                                 revision=d.get('revision'), default=d.get('default_dataset', True),
                                 file_size=d.get('file_size'), url=fr[0]['data_url']))
    F = pd.DataFrame(rows)
    F = F[F.default.fillna(True).astype(bool)]
    F.to_parquet(f)
    return F


def fetch(eids, names=NAMES, n_threads=8, records=None, alf=None):
    """Download the default dataset of each name for each session to ALF / eid / name (skips existing files).
    records / alf: another file-record table and target folder."""
    from concurrent.futures import ThreadPoolExecutor
    o = one()
    F = file_records() if records is None else records
    ALF_ = alf or ALF
    F = F[F.eid.isin(set(eids)) & F.name.isin(names)].drop_duplicates(['eid', 'name'], keep='last')

    def get(r):
        dst = ALF_ / r.eid / r.name
        if dst.exists():
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                p = o.alyx.download_file(r.url, target_dir=dst.parent, silent=True, clobber=True)
                pathlib.Path(p).rename(dst)
                return True
            except Exception:
                import time
                time.sleep(5 * (attempt + 1))
        return False
    with ThreadPoolExecutor(n_threads) as pool:
        ok = list(pool.map(get, F.itertuples()))
    return len(ok), sum(ok)


def wheel(eid):
    a = ALF / eid
    return dict(timestamps=np.load(a / '_ibl_wheel.timestamps.npy'), position=np.load(a / '_ibl_wheel.position.npy'))


NM_REGIONS = {'5HT': ('DR', 'DRN', 'MR'), 'NE': ('LC',), 'ACh': ('NBM', 'SI')}


def is_nm_roi(nm, roi):
    """True when the fibre's ROI label is the neuromodulator's own nucleus (not thalamus / striatum controls)."""
    return any(str(roi).split('-')[0].strip() == r for r in NM_REGIONS[nm])


def cohort():
    """Per mouse: protocol checks up to the 25 % contrast (or to the last day if never reached), as for the Bougrova
    mice. standard = iblrig 8 trainingChoiceWorld only (trainingPhaseChoiceWorld manual sessions allowed, flagged),
    the 25 % contrast is the first one added after 50 / 100 %. Breaks between sessions are reported, not excluded."""
    T, D, M = session_table(), day_table(), milestones()
    rows = []
    for s, g in D.groupby('subject'):
        c25 = M.loc[s, 'c25']
        end = c25 if np.isfinite(c25) else g.day.max()
        pre = g[g.day <= end]
        t = T[(T.subject == s) & (T.day <= end)]
        added = pre.min_contrast[pre.min_contrast < .5]
        prot = t.protocol.str.replace(r'\d+\.\d+.*', '', regex=True)
        rows.append(dict(subject=s, nm=g.nm.iloc[0], first_day=g.date.min(), year=g.date.min().year, n_days=g.day.max(),
                         d1_trials=g.n_trials.iloc[0], nph=bool(prot.str.contains('NPH').any()),
                         phase_sessions=int(prot.str.contains('Phase').sum()),
                         first_added=added.iloc[0] if len(added) else np.nan,
                         max_gap_days=float(g.date.diff().dt.days.max()),
                         max_gap_before_c25=float(pre.date.diff().dt.days.max()) if len(pre) > 1 else 0.,
                         missing_trials=int(t.n_trials.isna().sum())))
    C = pd.DataFrame(rows).set_index('subject').join(M[['c25', 'e80', 'days_to_c25', 'days_to_e80', 'last_day']])
    C['seq_ok'] = C.first_added.isna() | np.isclose(C.first_added, .25)
    C['standard'] = ~C.nph & C.seq_ok & (C.year >= 2023)
    return C

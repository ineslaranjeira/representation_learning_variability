"""
Behaviour of the Witten-lab dopamine-photometry mice of Pan-Vazquez, Sanchez Araujo, McMannon et al. 2024 (Current
Biology; github YSanchezAraujo/PRE_VIS_DA_CURR_BIO, alex_figure_1_4_supp_1/download_data.py), for
4_panvazquez_behaviour.ipynb. Data on the public IBL database (openalyx, lab wittenlab); the session list and the
training-day map (all_subjects_training_day.pqt, day 0 = pre-exposure without reward) come from the paper's repo and are
copied to DATA.

Task: iblrig 6.4 `FPChoiceWorld` (IBL rig and rules), but without shaping or de-biasing: all contrasts from day 1,
no adaptive contrast schedule. ~20 training days per mouse (fixed length), so many mice end before any criterion:
days-to-criterion is right-censored at the last day, and late performance (days 16-20) is the second speed measure.

    GROUPS              paper mice (fip_13-16, fip_26-43: 22) and the optogenetics cohort (fip_9xx: stimulation
                        during training, so analysed apart)
    sessions()          eid, subject, training_day, group (training days >= 1)
    fetch()             trials tables (all days) + wheel (days 1-5) from flatiron via the internal ONE cache tables
                        (the openalyx REST route is rate-limited to ~8 sessions / min). Files in DATA/alf/<eid>/
    session_table()     per session from its ALF trials: n_trials, n_rewards, minutes, perf_easy (|contrast|
                        >= .5, i.e. 100 %), rt_median (firstMovement - stimOn), frac_nogo, contrasts shown. Cached
    day_table()         per subject x training day (sessions of a day pooled)
    session_theta(days) the movement sampler's day-1..5 parameters, wheel processed exactly as the BWM / DA cohorts
                        (da_behaviour.movements with the openalyx ONE). Cached
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
DATA = HERE.parents[1] / 'paper-individuality' / 'data' / 'external' / 'panvazquez2024'


def one_open(tries=10):
    """ONE on openalyx. Parallel workers instantiating ONE at the same moment can read the params file while another
    rewrites it (JSONDecodeError): retry after a random pause."""
    import time, random
    from one.api import ONE
    for i in range(tries):
        try:
            return ONE(base_url='https://openalyx.internationalbrainlab.org', password='international', silent=True)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(random.uniform(1, 5))


def sessions():
    T = pd.read_parquet(DATA / 'all_subjects_training_day.pqt')
    T = T[T.training_day >= 1].copy()
    T['group'] = np.where(T.subject.str.match(r'fip_9\d\d'), 'opto', 'paper')
    return T.sort_values(['subject', 'training_day', 'number']).reset_index(drop=True)


def fetch(days_wheel=range(1, 6), n_threads=16, days_photometry=(), day0=False):
    """Download each session's trials table (all training days), wheel (days_wheel) and photometry signal + ROI table
    (days_photometry; day0=True adds the two pre-exposure sessions) from flatiron through the internal ONE cache tables
    (no Alyx REST queries, so no rate limit): DATA/alf/<eid>/<file>."""
    from concurrent.futures import ThreadPoolExecutor
    from one.api import ONE
    from one.webclient import http_download_file
    one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='local', silent=True)
    par = one.alyx._par
    s = sessions()
    want = {e: ['alf/_ibl_trials.table.pqt'] for e in s.eid}
    for e in s.eid[s.training_day.isin(days_wheel)]:
        want[e] += ['alf/_ibl_wheel.position.npy', 'alf/_ibl_wheel.timestamps.npy']
    ph = ['alf/photometry/photometry.signal.pqt', 'alf/photometry/photometryROI.locations.pqt']
    for e in s.eid[s.training_day.isin(days_photometry)]:
        want[e] += ph
    if day0:
        T0 = pd.read_parquet(DATA / 'all_subjects_training_day.pqt'); T0 = T0[T0.training_day == 0]
        for e in T0.eid.astype(str):
            want.setdefault(e, []).extend(ph + ['alf/_ibl_trials.table.pqt', 'alf/_ibl_wheel.position.npy', 'alf/_ibl_wheel.timestamps.npy'])
    Dt = one._cache['datasets']
    Dt = Dt[Dt.index.get_level_values(0).astype(str).isin(want)]
    jobs = []
    for k in range(len(Dt)):
        eid = str(Dt.index[k][0]); rel = Dt.rel_path.iloc[k]
        if rel in want[eid] and not (DATA / 'alf' / eid / rel.split('/')[-1]).exists():
            jobs.append((eid, rel, one.record2url(Dt.iloc[[k]])[0]))

    def get(job):
        eid, rel, url = job
        out = DATA / 'alf' / eid; out.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                f = http_download_file(url, target_dir=out, username=par.HTTP_DATA_SERVER_LOGIN,
                                       password=par.HTTP_DATA_SERVER_PWD, silent=True, clobber=True)
                pathlib.Path(f).rename(out / rel.split('/')[-1])
                return True
            except Exception:
                import time
                time.sleep(5 * (attempt + 1))
        return False
    with ThreadPoolExecutor(n_threads) as pool:
        ok = list(pool.map(get, jobs))
    return len(jobs), sum(ok)


def _trials_local(eid):
    return pd.read_parquet(DATA / 'alf' / eid / '_ibl_trials.table.pqt')


def _row(eid):
    row = dict(eid=eid)
    try:
        t = _trials_local(eid)
        c = np.nan_to_num(t.contrastLeft.to_numpy(float)) + np.nan_to_num(t.contrastRight.to_numpy(float))
        go = t.choice.to_numpy() != 0
        ok = t.feedbackType.to_numpy() == 1
        st = t.stimOn_times.fillna(t.goCue_times).to_numpy() if 'stimOn_times' in t else t.goCue_times.to_numpy()
        rt = t.firstMovement_times.to_numpy() - st
        rt = rt[go & (rt > 0) & (rt < 60)]
        easy = go & (c >= .5)
        row.update(n_trials=len(t), n_rewards=int(ok.sum()), n_go=int(go.sum()),
                   minutes=(t.intervals_1.max() - t.intervals_0.min()) / 60,
                   perf_easy=ok[easy].mean() if easy.any() else np.nan, frac_correct=ok[go].mean() if go.any() else np.nan,
                   rt_median=np.median(rt) if len(rt) else np.nan, frac_nogo=1 - go.mean(),
                   contrasts=','.join(str(x) for x in np.unique(np.round(c, 4))))
    except Exception as e:
        row['error'] = f'{type(e).__name__}: {e}'[:200]
    return row


def session_table(overwrite=False):
    f = DATA / 'session_table.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    s = sessions()
    T = s.merge(pd.DataFrame([_row(e) for e in s.eid]), on='eid')
    T.to_parquet(f)
    return T


def day_table():
    T = session_table()
    T = T[T.n_trials.notna()]
    g = T.groupby(['subject', 'training_day'])
    D = pd.DataFrame(dict(group=g.group.first(), n_trials=g.n_trials.sum(), n_rewards=g.n_rewards.sum(),
                          minutes=g.minutes.sum(), rt_median=g.rt_median.median(), frac_nogo=g.frac_nogo.mean(),
                          perf_easy=(T.perf_easy * T.n_go).groupby([T.subject, T.training_day]).sum() / g.n_go.sum(),
                          frac_correct=(T.frac_correct * T.n_go).groupby([T.subject, T.training_day]).sum() / g.n_go.sum())).reset_index()
    D = D.rename(columns={'training_day': 'day'})
    D['trials_per_min'] = D.n_trials / D.minutes
    D['duration'] = D.minutes * 60
    return D


def session_theta(days=range(1, 6), overwrite=False):
    import da_behaviour as db
    f = DATA / 'session_theta.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    s = sessions(); s = s[s.training_day.isin(days)].groupby(['subject', 'training_day']).first().reset_index()
    rows = []
    for e, m, d, g in zip(s.eid, s.subject, s.training_day, s.group):
        try:
            a = DATA / 'alf' / e
            w = dict(timestamps=np.load(a / '_ibl_wheel.timestamps.npy'), position=np.load(a / '_ibl_wheel.position.npy'))
            db.movements(e, m, wheel=w, trials=_trials_local(e))
            r = db._theta_one(e, m)
        except Exception as ex:
            r = dict(eid=e, mouse=m, error=f'{type(ex).__name__}: {ex}'[:200])
        rows.append(dict(r, day=d, group=g))
    Th = pd.DataFrame(rows)
    Th.to_parquet(f)
    return Th


# ------------------------------------------------------------------------------------------------
# Photometry (5_pan_photometry_day0.ipynb)
# ------------------------------------------------------------------------------------------------
# fibre side relative to the stimulus, from the paper's pipeline/base/constants.jl: the DMS fibre is contralateral
# to this stimulus side; DLS and NAc fibres sit in the other hemisphere (their contra side is the opposite one)
DMS_CONTRA = {13: 'left', 14: 'left', 15: 'left', 16: 'left', 26: 'right', 27: 'right', 28: 'right', 29: 'right',
              30: 'left', 31: 'left', 32: 'left', 33: 'left', 34: 'left', 35: 'left', 36: 'left', 37: 'right',
              38: 'right', 39: 'left', 40: 'right', 41: 'right', 42: 'left', 43: 'left'}
FS_PHOT = 50.          # Hz, 470 nm samples (interleaved with dark frames at 100 Hz)


def contra_side(subject, region):
    n = int(subject.split('_')[1])
    if n not in DMS_CONTRA:
        return None
    s = DMS_CONTRA[n]
    return s if region == 'DMS' else ('right' if s == 'left' else 'left')


def day0_sessions():
    """The two pre-exposure sessions per mouse with their protocol: unconditionedA (wheel locked) / B (wheel free)."""
    S = pd.read_parquet(pathlib.Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/sessions.pqt').reset_index()
    S['eid'] = S['id'].astype(str)
    T = pd.read_parquet(DATA / 'all_subjects_training_day.pqt'); T['eid'] = T.eid.astype(str)
    T = T[T.training_day == 0].merge(S[['eid', 'task_protocol']], on='eid', how='left')
    T['kind'] = np.where(T.task_protocol.str.contains('unconditionedA'), 'A_wheel_locked',
                         np.where(T.task_protocol.str.contains('unconditionedB'), 'B_wheel_free', 'other'))
    return T


def load_signal(eid, window_s=60.):
    """470 nm signal per region (DMS / DLS / NAcc), photobleaching-corrected as in the paper's download script
    (dF/F against a centred rolling mean of window_s), then z-scored over the task period (include == True).
    -> DataFrame(times, DMS, DLS, NAcc)."""
    a = DATA / 'alf' / eid
    x = pd.read_parquet(a / 'photometry.signal.pqt')
    roi = pd.read_parquet(a / 'photometryROI.locations.pqt')
    x = x[x.wavelength == 470].reset_index(drop=True)
    out = pd.DataFrame(dict(times=x.times.to_numpy()))
    w = int(window_s * FS_PHOT)
    for r, reg in roi.brain_region.items():
        v = x[r].astype(float)
        F = v.rolling(w, center=True, min_periods=w // 2).mean()
        d = (v - F) / F
        ok = x.include.to_numpy().astype(bool)
        d = (d - d[ok].mean()) / d[ok].std()
        out[reg] = d.to_numpy()
    out['include'] = x.include.to_numpy()
    return out


def peri_event(sig, col, events, pre=.5, post=1., fs=FS_PHOT):
    """Signal around each event time (rows = events), on a common grid by linear interpolation; NaN for events
    outside the recording."""
    grid = np.arange(-pre, post + 1e-9, 1 / fs)
    t, v = sig.times.to_numpy(), sig[col].to_numpy()
    ok = np.isfinite(v)
    out = np.full((len(events), len(grid)), np.nan)
    for i, e in enumerate(events):
        if np.isfinite(e) and t[0] < e - pre and e + post < t[-1]:
            out[i] = np.interp(e + grid, t[ok], v[ok])
    return grid, out


def stim_times(tr):
    """Stimulus onset: stimOn where it is within 0.5 s of the go cue, else the go cue (some first trials carry a
    stimOn at ~0 s)."""
    st, gc = tr.stimOn_times.to_numpy(), tr.goCue_times.to_numpy()
    return np.where(np.isfinite(st) & (np.abs(st - gc) < .5), st, gc)

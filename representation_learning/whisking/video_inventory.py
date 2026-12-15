"""
Left-camera video inventory for every training session of the learning-curve cohort
(the 102 mice / 1923 sessions of data/training/training_wheel_200Hz/manifest.csv).

Per session, from Alyx:
  * IBL video QC for the left camera (extended_qc `_videoLeft_*`) and the Lightning Pose QC
    (`_lightningPoseLeft_*`), where they were run;
  * which left-camera datasets exist (raw mp4 + its size, camera times, whisker-pad motion
    energy, Lightning Pose, DLC);
  * if the camera times exist, the times themselves (and the motion energy, if it exists),
    summarised against the session's trials (the local ALF trials table): frame rate, gaps,
    and how many trials fall inside the video.

Nothing is computed from the video itself. One JSON per session is cached in OUT_DIR, so the
run can be stopped and resumed; `load()` returns the table.

A second pass (`--xcorr`) checks alignment independently of IBL's QC, for sessions with camera
times + motion energy: whisker-pad ME x wheel speed cross-correlation, whole session and in
thirds (see `me_wheel_alignment`).

Run (serial: Alyx answers 429 to parallel requests):
    python video_inventory.py [--test]
    python video_inventory.py --xcorr [--test]
"""
import sys
import json
import time
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
DM = REPO / 'paper-individuality' / 'data' / 'training' / 'training_wheel_200Hz'
OUT_DIR = REPO / 'paper-individuality' / 'data' / 'training' / 'video_inventory'

DATASETS = {'mp4': '_iblrig_leftCamera.raw.mp4', 'times': '_ibl_leftCamera.times.npy',
            'me': 'leftCamera.ROIMotionEnergy.npy', 'lp': '_ibl_leftCamera.lightningPose.pqt',
            'dlc': '_ibl_leftCamera.dlc.pqt', 'bonsai_ts': '_iblrig_leftCamera.timestamps.ssv'}
VIDEO_CHECKS = ['timestamps', 'camera_times', 'framerate', 'dropped_frames', 'pin_state', 'wheel_alignment',
                'resolution', 'file_headers', 'focus', 'position', 'brightness']
GAP_S = 0.5          # a jump in camera times longer than this is a gap (no frames)
PAD_S = 1.0          # trial window = [stimOn - PAD_S, feedback + PAD_S]
N_THREADS = 1


def manifest():
    return pd.read_csv(DM / 'manifest.csv').sort_values(['mouse', 'session_index']).reset_index(drop=True)


def _load(one, eid, name, tries=6):
    for k in range(tries):
        try:
            return one.load_dataset(eid, name, collection='alf')
        except Exception:                            # 429 / transient network errors
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def _rest(one, *args, tries=6, **kwargs):
    for k in range(tries):
        try:
            return one.alyx.rest(*args, **kwargs)
        except Exception:                            # 429 / transient network errors
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def _split_qc(v):
    """extended_qc values are 'PASS' or ['PASS', value, ...]."""
    if isinstance(v, list):
        return v[0], (v[1] if len(v) > 1 else None), (v[2] if len(v) > 2 else None)
    return v, None, None


def times_summary(t, me, trials):
    """Camera times against the trials. `me` (one value per video frame) gives the video length."""
    out = {}
    t = np.asarray(t, dtype=float)
    out['n_times'] = int(t.size)
    out['times_nan'] = int(np.isnan(t).sum())
    tt = t[np.isfinite(t)]
    if tt.size < 2:
        return out
    d = np.diff(tt)
    out['times_monotonic'] = bool(np.all(d > 0))
    out['fps_median'] = float(1 / np.median(d))
    out['t_first'], out['t_last'] = float(tt[0]), float(tt[-1])
    out['n_gaps'] = int((d > GAP_S).sum())
    out['gap_total_s'] = float(d[d > GAP_S].sum())
    out['gap_max_s'] = float(d.max())
    big = np.where(d > GAP_S)[0]
    if big.size:                                  # where the first gap is (trailing extrapolated frames?)
        out['first_gap_frac'] = float((big[0] + 1) / tt.size)
        out['t_before_first_gap'] = float(tt[big[0]])
    if me is not None:
        out['n_frames_me'] = int(len(me))
        out['me_nan_frac'] = float(np.mean(~np.isfinite(me)))
        out['me_zero_frac'] = float(np.mean(np.asarray(me) == 0))
    # trials inside the video: window fully within [first, last] frame and containing no gap
    if trials is not None and len(trials):
        a = trials['stimOn_times'].fillna(trials['intervals_0']).to_numpy() - PAD_S
        b = trials['feedback_times'].fillna(trials['intervals_1']).to_numpy() + PAD_S
        inside = (a >= tt[0]) & (b <= tt[-1])
        gap_starts, gap_ends = tt[:-1][d > GAP_S], tt[1:][d > GAP_S]
        for g0, g1 in zip(gap_starts, gap_ends):
            inside &= ~((a < g1) & (b > g0))
        out['n_trials'] = int(len(trials))
        out['trials_in_video'] = int(inside.sum())
        out['trial_t_first'] = float(np.nanmin(a))
        out['trial_t_last'] = float(np.nanmax(b))
    return out


def inventory_session(one, eid, mouse):
    rec = {'eid': eid, 'mouse': mouse}
    s = _rest(one, 'sessions', 'read', id=eid)
    rec['task_protocol'] = s.get('task_protocol')
    rec['session_qc'] = s.get('qc')
    eq = s.get('extended_qc') or {}
    rec['qc_videoLeft'] = eq.get('videoLeft')
    rec['qc_lightningPoseLeft'] = eq.get('lightningPoseLeft')
    rec['qc_dlcLeft'] = eq.get('dlcLeft')
    for c in VIDEO_CHECKS:
        o, v1, v2 = _split_qc(eq.get(f'_videoLeft_{c}'))
        rec[f'qc_{c}'] = o
        if v1 is not None:
            rec[f'qc_{c}_val'] = v1
        if v2 is not None:
            rec[f'qc_{c}_val2'] = v2
    for k, v in eq.items():
        if k.startswith('_lightningPoseLeft_'):
            rec['qc_lp_' + k.replace('_lightningPoseLeft_', '')] = _split_qc(v)[0]

    ds = _rest(one, 'datasets', 'list', session=eid, django='name__icontains,leftCamera')
    have = {}
    for d in ds:
        if not any(fr.get('exists') for fr in d.get('file_records', [])):
            continue
        for key, name in DATASETS.items():
            if d['name'] == name:
                have.setdefault(key, []).append(d)
    for key in DATASETS:
        rec[f'has_{key}'] = key in have
    if 'mp4' in have:
        rec['mp4_bytes'] = max(d.get('file_size') or 0 for d in have['mp4'])

    if rec['has_times']:
        t = _load(one, eid, DATASETS['times'])
        me = _load(one, eid, DATASETS['me']) if rec['has_me'] else None
        tf = DM / f'trials_{eid}_{mouse}'
        trials = pd.read_parquet(tf) if tf.exists() else None
        rec.update(times_summary(t, me, trials))
    return rec


XC_FS = 100          # Hz; common grid for the whisker-pad ME x wheel cross-correlation
XC_MAXLAG = 10.0     # s; wide, so offsets of several seconds are still found
XC_PIECES = 3        # the session is split in this many pieces (drift = lag change between them)


def xcorr_curve(a, b, fs, maxlag):
    """corr(a(t), b(t + lag)) for lag in [-maxlag, maxlag]; positive lag = b (wheel) follows a (video)."""
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    n = len(a)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(b, nfft), nfft) / n
    L = int(maxlag * fs)
    return np.arange(-L, L + 1) / fs, np.concatenate([c[-L:], c[:L + 1]])


def _xcorr_lag(a, b, fs, maxlag):
    lags, c = xcorr_curve(a, b, fs, maxlag)
    i = int(np.argmax(c))
    return float(lags[i]), float(c[i])


def me_wheel_signals(one, eid, mouse, fs=XC_FS):
    """Whisker-pad motion energy (on the camera times) and wheel speed (200 Hz design matrix, task
    clock) on a common `fs` grid over their overlap; camera gaps are NaN. Returns a status string
    instead when that is not possible."""
    t = np.asarray(_load(one, eid, DATASETS['times']), dtype=float)
    me = np.asarray(_load(one, eid, DATASETS['me']), dtype=float)
    if len(t) > len(me):                          # SessionLoader's fix: drop the first timestamps
        t = t[-len(me):]
    elif len(t) < len(me):
        return 'times_shorter_than_video'
    w = pd.read_parquet(DM / f'design_matrix_{eid}_{mouse}')
    wt, ws = w['times'].to_numpy(), np.abs(w['velocity'].to_numpy())
    ok = np.isfinite(t) & np.isfinite(me)
    t, me = t[ok], me[ok]
    t0, t1 = max(t[0], wt[0]), min(t[-1], wt[-1])
    if t1 - t0 < 120:
        return 'no_overlap'
    grid = np.arange(t0, t1, 1 / fs)
    a = np.interp(grid, t, me)
    b = np.interp(grid, wt, ws)
    # blank camera gaps (no frames): interpolation would fabricate signal there
    for g in np.where(np.diff(t) > GAP_S)[0]:
        m = (grid > t[g]) & (grid < t[g + 1])
        a[m], b[m] = np.nan, np.nan
    return grid, a, b


def me_wheel_alignment(one, eid, mouse, fs=XC_FS, maxlag=XC_MAXLAG, pieces=XC_PIECES):
    """Independent alignment check from data that need no video: cross-correlate the whisker-pad
    motion energy with wheel speed. Movement of the mouse shows in the whisker-pad ROI, so in a
    well-aligned session the peak sits near a common lag; a constant offset shifts it, a wrong
    camera clock makes it drift across the session (lag differs between the pieces) or destroys
    it (low peak correlation)."""
    sig = me_wheel_signals(one, eid, mouse, fs)
    if isinstance(sig, str):
        return {'xc_status': sig}
    grid, a, b = sig
    keep = np.isfinite(a) & np.isfinite(b)
    rec = {'xc_status': 'ok'}
    rec['xc_lag'], rec['xc_peak'] = _xcorr_lag(a[keep], b[keep], fs, maxlag)
    edges = np.linspace(0, len(grid), pieces + 1).astype(int)
    for k in range(pieces):
        s = slice(edges[k], edges[k + 1])
        kk = keep[s]
        rec[f'xc_lag_{k}'], rec[f'xc_peak_{k}'] = _xcorr_lag(a[s][kk], b[s][kk], fs, maxlag)
    return rec


def run_xcorr(test=False, force=False):
    """Adds the ME x wheel alignment to the cached JSONs of sessions with times + ME."""
    from one.api import ONE
    one = ONE(mode='remote')
    inv = load()
    todo = inv[(inv.has_times == True) & (inv.has_me == True)]
    if test:
        todo = todo.head(5)
    for i, r in enumerate(todo.itertuples()):
        f = OUT_DIR / f'{r.eid}.json'
        rec = json.load(open(f))
        if not str(rec.get('xc_status', 'error')).startswith('error') and not (test or force):
            continue
        try:
            rec.update(me_wheel_alignment(one, r.eid, r.mouse))
        except Exception as e:
            rec['xc_status'] = 'error: ' + repr(e)[:200]
        with open(f, 'w') as fh:
            json.dump(rec, fh, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        if i % 100 == 0:
            print(f'xcorr {i}/{len(todo)}', flush=True)
    print('xcorr done', flush=True)


def run(test=False):
    from one.api import ONE
    one = ONE(mode='remote')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = manifest()
    if test:
        man = man.groupby('mouse').head(1).head(5)
    todo = [(r.mouse, r.eid) for r in man.itertuples() if not (OUT_DIR / f'{r.eid}.json').exists()]
    print(f'{len(man)} sessions, {len(todo)} to do', flush=True)
    t0 = time.time()

    def one_session(i, mouse, eid):
        try:
            rec = inventory_session(one, eid, mouse)
        except Exception as e:
            rec = {'eid': eid, 'mouse': mouse, 'error': repr(e)[:300]}
        with open(OUT_DIR / f'{eid}.json', 'w') as f:
            json.dump(rec, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        if i % 50 == 0:
            print(f'{i}/{len(todo)}  {time.time() - t0:.0f} s', flush=True)

    # a few threads: the time goes into S3 downloads (~1 MB/s each); REST calls retry on 429
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(N_THREADS) as ex:
        list(ex.map(lambda a: one_session(*a), [(i, m, e) for i, (m, e) in enumerate(todo)]))
    print('done', flush=True)


def run_times_detail():
    """Recompute the camera-times summary from the local ONE cache (no Alyx calls), e.g. after
    adding fields to `times_summary`."""
    from one.api import ONE
    one = ONE(mode='local')
    for f in OUT_DIR.glob('*.json'):
        rec = json.load(open(f))
        if not rec.get('has_times'):
            continue
        if 'first_gap_frac' in rec or rec.get('n_gaps', 0) == 0:
            continue                              # already refreshed / nothing new to compute
        try:
            t = one.load_dataset(rec['eid'], DATASETS['times'], collection='alf')
        except Exception:
            print('not in local cache:', rec['eid'], flush=True)
            continue
        try:
            me = one.load_dataset(rec['eid'], DATASETS['me'], collection='alf') if rec.get('has_me') else None
        except Exception:
            me = None                             # keeps the ME fields already in the record
        tf = DM / f"trials_{rec['eid']}_{rec['mouse']}"
        rec.update(times_summary(t, me, pd.read_parquet(tf) if tf.exists() else None))
        with open(f, 'w') as fh:
            json.dump(rec, fh, default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def load():
    """One row per training session: manifest columns + inventory."""
    man = manifest().rename(columns={'n_trials': 'n_trials_manifest'})
    recs = [json.load(open(f)) for f in OUT_DIR.glob('*.json')]
    inv = pd.DataFrame(recs).drop(columns=['mouse'])
    return man.merge(inv, on='eid', how='left')


# ------------------------------------------------------------------------------------------------
# Classification
# ------------------------------------------------------------------------------------------------
QC_COLS = ['qc_videoLeft'] + [f'qc_{c}' for c in VIDEO_CHECKS]
END_TOL_S = 120          # camera times may run past the end of the wheel recording by this much
MIN_TRIALS_IN = 0.9      # fraction of trials that must fall inside the video
TRAIL_MAX = 0.05         # gaps confined to the last 5 % of frames = trailing extrapolated frames
XC_LAG0 = 0.04           # s; median ME x wheel lag of the clean sessions (wheel follows the face)
XC_LAG_TOL = 0.10        # s; |lag - XC_LAG0| within this = aligned
XC_DRIFT_TOL = 0.15      # s; max - min lag over the session thirds
XC_MIN_PEAK = 0.10       # smallest peak correlation (over thirds) that counts as a measurable coupling


def _norm_qc(v):
    """Alyx stores old outcomes as booleans; a few entries are bare numbers (no outcome)."""
    if isinstance(v, (bool, np.bool_)):
        return 'PASS' if v else 'FAIL'
    if isinstance(v, str):
        return v
    return np.nan


def timing_category(r):
    """Camera times vs the task clock, from the times alone (no video)."""
    if r.get('has_mp4') is not True:
        return 'no video'
    if r.get('has_times') is not True:
        return 'no camera times'
    if r['times_nan'] > 0 or r['times_monotonic'] is not True:
        return 'times corrupt'
    long_ = (r['t_last'] - r['duration_s']) >= END_TOL_S
    if long_ and r['n_gaps'] > 0 and (1 - r['first_gap_frac']) <= TRAIL_MAX \
            and r['t_before_first_gap'] >= r['trial_t_last'] - END_TOL_S:
        return 'trailing junk frames'
    if long_ and r['n_gaps'] == 0:
        return 'clock stretched'
    if long_:
        return 'gaps'
    if (r['trials_in_video'] / r['n_trials']) < MIN_TRIALS_IN:
        return 'video misses trials'
    return 'ok'


def xc_category(r):
    """Whisker-pad ME x wheel speed cross-correlation (sessions with motion energy only)."""
    if r.get('xc_status') != 'ok':
        return np.nan
    lags = [r[f'xc_lag_{k}'] for k in range(XC_PIECES)]
    peaks = [r[f'xc_peak_{k}'] for k in range(XC_PIECES)]
    if min(peaks) < XC_MIN_PEAK:
        return 'no coupling'
    if max(lags) - min(lags) > XC_DRIFT_TOL:
        return 'drifting'
    if abs(r['xc_lag'] - XC_LAG0) > XC_LAG_TOL:
        return 'constant offset'
    return 'aligned'


def video_quality(r):
    """IBL image checks that matter for the whisker pad: focus and camera position (brightness is
    WARNING/FAIL on most dark training rigs and is left out). NaN = no QC on Alyx."""
    f, p = r['qc_focus'], r['qc_position']
    if pd.isna(f) and pd.isna(p):
        return 'no QC'
    return 'ok' if f == 'PASS' and p in ('PASS', 'WARNING') else 'FAIL'


ALIGN_ORDER = ['aligned (verified)', 'aligned (repairable, verified)', 'constant offset (verified)',
               'plausible (unverified)', 'suspect (unverified)', 'clock stretched',
               'drifting / no coupling', 'not alignable']


def alignment(r):
    """Overall verdict. The ME x wheel check overrides the times-only check where it exists."""
    tc, xc = r['timing'], r['xc']
    if tc in ('no video', 'no camera times', 'times corrupt', 'gaps', 'video misses trials'):
        return 'not alignable'
    if isinstance(xc, str):
        if xc == 'aligned':
            return 'aligned (verified)' if tc == 'ok' else 'aligned (repairable, verified)'
        if xc == 'constant offset':
            return 'constant offset (verified)'
        return 'drifting / no coupling'
    if tc == 'ok':
        return 'plausible (unverified)'
    if tc == 'trailing junk frames':
        return 'suspect (unverified)'
    return 'clock stretched'


def mouse_labs():
    """Lab per mouse, as archive/representation_learning_v0/dataset_overview.ipynb: most common rig lab over the QC-sheet rows."""
    sys.path.insert(0, str(REPO / 'paper-individuality' / 'learning_individuality'))
    import session_filters as sf
    sheet = sf.load_session_table()[['mouse_name', 'rig_name']].dropna()
    sheet['lab'] = sheet.rig_name.str.extract(r'_iblrig_(.+?)_(?:ephys|behavior)')[0].replace({'angelaki': 'angelakilab'})
    lab = sheet.groupby('mouse_name').lab.agg(lambda v: v.mode().iloc[0])
    return lab.reindex(lab.index.union(['NYU-11'])).fillna({'NYU-11': 'angelakilab'})


def table():
    """`load()` plus normalised QC, derived timing columns and the verdicts."""
    d = load()
    for c in QC_COLS:
        d[c] = d[c].map(_norm_qc)
    d['year'] = pd.to_datetime(d['session_date'].astype(str).str[:10]).dt.year
    d['position'] = d.groupby('mouse').session_index.transform(lambda o: (o.rank() - 1) / max(len(o) - 1, 1))
    d['n_trials'] = d['n_trials'].fillna(d['n_trials_manifest'])
    d['frac_trials_in_video'] = d['trials_in_video'] / d['n_trials']
    d['fps_class'] = d['fps_median'].round(-1)
    d['timing'] = d.apply(timing_category, axis=1)
    d['xc'] = d.apply(xc_category, axis=1)
    d['quality'] = d.apply(video_quality, axis=1)
    d['alignment'] = pd.Categorical(d.apply(alignment, axis=1), ALIGN_ORDER, ordered=True)
    d['lab'] = d['mouse'].map(mouse_labs())
    return d


if __name__ == '__main__':
    if '--xcorr' in sys.argv:
        run_xcorr(test='--test' in sys.argv, force='--force' in sys.argv)
    elif '--times' in sys.argv:
        run_times_detail()
    else:
        run(test='--test' in sys.argv)

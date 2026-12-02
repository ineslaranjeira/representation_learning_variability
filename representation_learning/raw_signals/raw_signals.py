"""
Raw movement signals per session, and how they co-vary (representation_learning/raw_signals/).

Signals, straight from the design matrices (no segmentation):
    wheel   |avg_wheel_vel| (rad/s)
    whisk   whisker_me: whisker-pad motion energy (arbitrary units; scale depends on camera / ROI / rig)
    paw     left-paw speed from l_paw_x / l_paw_y (px/s; px scale depends on the camera); frames next to a missing
            sample are missing, never interpolated
    lick    'Lick count' per bin (0 / 1)
Stages:
    Early       data/design_matrices/1_camera_setup/session_1/      (left camera, 30 Hz)
    Late        data/design_matrices/1_camera_setup/last_training/  (left camera, 30 Hz)
    Pre-rec     data/design_matrices/1_camera_setup/biased/         (left camera, 30 Hz)
    Proficient  data/design_matrices/  (+ trials in data/wheel_moves/)  (ephys rig, 60 Hz)
QC: session_filters.exclusions_by_timepoint(QC)[stage]; only frames between the first trial start and the last trial
end. A signal with more than MAX_MISSING of its frames missing in a session is dropped for that session.

Per session and PAIR of signals (coupling()):
    r_raw      Pearson r, frame by frame, on frames where both are valid
    r_resid    the same after subtracting each signal's TRIAL-LOCKED mean: frames grouped by (epoch, time since the
               epoch started, 100 ms bins, capped at 5 s), epochs = pre-stim (trial start -> stimOn), response
               (stimOn -> feedback), post-feedback (feedback -> next trial)
    xcorr      normalised cross-correlation at lags -20..+20 s, raw and residual; missing frames are left out and each
               lag is normalised by its number of valid frame pairs. Pair (a, b): positive lag = b LEADS a
               (corr(a[t], b[t - lag])). Also each signal's AUTOcorrelogram (stored as pair 's-s').
    halfwidth  width (s) of the correlogram at half its peak, raw and residual
    + per signal: session mean and fraction missing (wheel also: fraction of frames moving, |v| > 0.1 rad/s);
      median trial duration and the fraction of frames more than LOCK_MAX_S into their epoch (where the
      trial-locked mean is one pooled bin, so slow within-epoch structure is NOT removed)

    python raw_signals.py [--overwrite]      # compute + cache every stage (data/raw_signals/)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import glob
import itertools
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PI = REPO / 'paper-individuality'
for _d in (PI, PI / 'learning_individuality'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

DATA = PI / 'data'
OUT = DATA / 'raw_signals'
STAGES = ('Early', 'Late', 'Pre-rec', 'Proficient')
STAGE_DIR = {'Early': DATA / 'design_matrices/1_camera_setup/session_1',
             'Late': DATA / 'design_matrices/1_camera_setup/last_training',
             'Pre-rec': DATA / 'design_matrices/1_camera_setup/biased',
             'Proficient': DATA / 'design_matrices'}
SIGNALS = ('wheel', 'whisk', 'paw', 'lick')
UNITS = {'wheel': 'rad/s', 'whisk': 'ME (a.u.)', 'paw': 'px/s', 'lick': 'licks / bin'}
# whisking first: (whisk, x) pairs, then the rest
PAIRS = [('whisk', 'wheel'), ('whisk', 'paw'), ('whisk', 'lick'), ('wheel', 'paw'), ('wheel', 'lick'), ('paw', 'lick')]
QC = 'filtered_out'
MOVING = 0.1            # rad/s
MAX_MISSING = 0.2
MAX_LAG_S = 20.0
LOCK_BIN_S, LOCK_MAX_S = 0.1, 5.0
LAG_GRID = np.round(np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, 1 / 30), 4)      # common grid for 30 / 60 Hz


def _trials_path(stage, mouse, eid):
    if stage == 'Proficient':
        return DATA / 'wheel_moves' / f'trials_{eid}_{mouse}'
    return STAGE_DIR[stage] / f'session_trials_{eid}_{mouse}'


def sessions(stage):
    """(mouse, eid) of every session with a design matrix and trials, minus the stage's QC exclusions."""
    from session_filters import exclusions_by_timepoint
    excl = set(exclusions_by_timepoint(QC).get(stage, []))
    out = []
    for f in sorted(glob.glob(str(STAGE_DIR[stage] / 'design_matrix_*'))):
        name = os.path.basename(f)[len('design_matrix_'):]
        eid, mouse = name[:36], name[37:]
        if eid not in excl and _trials_path(stage, mouse, eid).exists():
            out.append((mouse, eid))
    return out


def load(stage, mouse, eid):
    """-> times, DataFrame of the four signals (NaN = missing), trials; frames restricted to the task."""
    dm = pd.read_parquet(STAGE_DIR[stage] / f'design_matrix_{eid}_{mouse}',
                         columns=['Bin', 'avg_wheel_vel', 'whisker_me', 'l_paw_x', 'l_paw_y', 'Lick count'])
    tr = pd.read_parquet(_trials_path(stage, mouse, eid))
    t = dm.Bin.to_numpy(float)
    dt = np.diff(t, prepend=np.nan)
    paw = np.hypot(dm.l_paw_x.diff(), dm.l_paw_y.diff()).to_numpy() / dt        # NaN next to any missing sample
    X = pd.DataFrame({'wheel': np.abs(dm.avg_wheel_vel.to_numpy(float)), 'whisk': dm.whisker_me.to_numpy(float),
                      'paw': paw, 'lick': dm['Lick count'].to_numpy(float)})
    keep = (t >= np.nanmin(tr.intervals_0)) & (t <= np.nanmax(tr.intervals_1))
    return t[keep], X[keep].reset_index(drop=True), tr


def trial_lock_keys(t, tr):
    """Group label per frame: epoch * 1000 + 100 ms bin since the epoch started (capped at LOCK_MAX_S)."""
    start = tr.intervals_0.to_numpy(float)
    stim = tr.stimOn_times.fillna(tr.goCue_times).to_numpy(float)
    fb = tr.feedback_times.to_numpy(float)
    i = np.clip(np.searchsorted(start, t, side='right') - 1, 0, len(start) - 1)
    s, f = stim[i], fb[i]
    ep = np.where(np.isfinite(s) & (t >= s), np.where(np.isfinite(f) & (t >= f), 2, 1), 0)
    t0 = np.choose(ep, [start[i], np.where(np.isfinite(s), s, start[i]), np.where(np.isfinite(f), f, start[i])])
    b = np.clip(((t - t0) / LOCK_BIN_S).astype(int), 0, int(LOCK_MAX_S / LOCK_BIN_S))
    return ep * 1000 + b


def xcorr(a, b, max_lag):
    """Normalised cross-correlation at lags -max_lag..max_lag; index max_lag + k = corr(a[t], b[t - k]), i.e. b leads
    a by k frames (checked on a shifted copy). NaNs are left out: each lag is normalised by its number of valid
    pairs."""
    ma, mb = np.isfinite(a), np.isfinite(b)
    a = np.where(ma, (a - np.nanmean(a)) / np.nanstd(a), 0.0)
    b = np.where(mb, (b - np.nanmean(b)) / np.nanstd(b), 0.0)
    n = len(a)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    cc = lambda x, y: np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(y, nfft)), nfft)
    num, den = cc(a, b), cc(ma.astype(float), mb.astype(float))
    pick = lambda c: np.concatenate([c[-max_lag:], c[:max_lag + 1]])
    with np.errstate(invalid='ignore', divide='ignore'):
        return pick(num) / np.maximum(pick(den), 1)


def _r(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 100 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return np.corrcoef(a[ok], b[ok])[0, 1]


def coupling(stage, mouse, eid):
    """-> (session row, list of pair rows, dict pair -> {'raw', 'resid'} correlograms on LAG_GRID)."""
    try:
        t, X, tr = load(stage, mouse, eid)
    except Exception as e:
        return dict(stage=stage, mouse=mouse, eid=eid, error=f'{type(e).__name__}: {e}'[:150]), [], {}
    fs = 1 / np.median(np.diff(t))
    missing = X.isna().mean()
    for s in SIGNALS:
        if missing[s] > MAX_MISSING or np.nanstd(X[s]) == 0:
            X[s] = np.nan
    keys = trial_lock_keys(t, tr)
    R = X - X.groupby(keys).transform('mean')                 # NaN-safe trial-locked means
    sess = dict(stage=stage, mouse=mouse, eid=eid, fs=fs, n_frames=len(t), minutes=len(t) / fs / 60,
                **{f'mean_{s}': X[s].mean() for s in SIGNALS}, **{f'missing_{s}': missing[s] for s in SIGNALS},
                frac_moving=(X.wheel > MOVING).mean(),
                trial_dur_median=float(np.nanmedian(tr.intervals_1 - tr.intervals_0)),
                frac_beyond_lock=float((keys % 1000 == int(LOCK_MAX_S / LOCK_BIN_S)).mean()))
    L = int(round(MAX_LAG_S * fs))
    lags = np.arange(-L, L + 1) / fs
    rows, xcs = [], {}
    for a, b in PAIRS:
        if X[a].isna().all() or X[b].isna().all():
            continue
        xr, xs = xcorr(X[a].to_numpy(), X[b].to_numpy(), L), xcorr(R[a].to_numpy(), R[b].to_numpy(), L)
        rows.append(dict(stage=stage, mouse=mouse, eid=eid, pair=f'{a}-{b}',
                         r_raw=_r(X[a].to_numpy(), X[b].to_numpy()), r_resid=_r(R[a].to_numpy(), R[b].to_numpy()),
                         lag_peak_raw=lags[np.nanargmax(xr)], lag_peak_resid=lags[np.nanargmax(xs)],
                         halfwidth_raw=_halfwidth(lags, xr), halfwidth_resid=_halfwidth(lags, xs)))
        xcs[f'{a}-{b}'] = dict(raw=np.interp(LAG_GRID, lags, xr), resid=np.interp(LAG_GRID, lags, xs))
    for s in SIGNALS:
        if not X[s].isna().all():
            xcs[f'{s}-{s}'] = dict(raw=np.interp(LAG_GRID, lags, xcorr(X[s].to_numpy(), X[s].to_numpy(), L)),
                                   resid=np.interp(LAG_GRID, lags, xcorr(R[s].to_numpy(), R[s].to_numpy(), L)))
    return sess, rows, xcs


def _halfwidth(lags, c):
    """Width (s) of the contiguous region around the peak where c >= half the peak."""
    if not np.isfinite(c).any():
        return np.nan
    i = int(np.nanargmax(c))
    h = c[i] / 2
    lo = i
    while lo > 0 and c[lo - 1] >= h:
        lo -= 1
    hi = i
    while hi < len(c) - 1 and c[hi + 1] >= h:
        hi += 1
    return float(lags[hi] - lags[lo])


def run(stage, n_jobs=12, overwrite=False):
    """-> (sessions table, pairs table, correlograms: dict pair -> {'raw','resid': (n, lags), 'eid'})."""
    from joblib import Parallel, delayed
    f_s, f_p, f_x = OUT / f'sessions_{stage}.pqt', OUT / f'pairs_{stage}.pqt', OUT / f'xcorr_pairs_{stage}.npz'
    if f_s.exists() and f_p.exists() and f_x.exists() and not overwrite:
        z = np.load(f_x)
        xc = {p: {k: z[f'{p}|{k}'] for k in ('raw', 'resid', 'eid')} for p in {key.split('|')[0] for key in z.files}}
        return pd.read_parquet(f_s), pd.read_parquet(f_p), xc
    res = Parallel(n_jobs=n_jobs)(delayed(coupling)(stage, m, e) for m, e in sessions(stage))
    S = pd.DataFrame([r[0] for r in res])
    P = pd.DataFrame([row for r in res for row in r[1]])
    xc = {}
    for a, b in list(PAIRS) + [(s, s) for s in SIGNALS]:
        p = f'{a}-{b}'
        got = [(r[0]['eid'], r[2][p]) for r in res if p in r[2]]
        xc[p] = dict(raw=np.array([g['raw'] for _, g in got]), resid=np.array([g['resid'] for _, g in got]),
                     eid=np.array([e for e, _ in got]))
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_parquet(f_s)
    P.to_parquet(f_p)
    np.savez(f_x, **{f'{p}|{k}': v for p, d in xc.items() for k, v in d.items()})
    return S, P, xc


def example_window(stage, mouse, eid, length_s=20.0, at=0.5):
    """Raw signals in a window that starts at the trial start nearest `at` (fraction of the session)."""
    t, X, tr = load(stage, mouse, eid)
    t0 = tr.intervals_0.iloc[int(at * (len(tr) - 1))]
    sel = (t >= t0) & (t < t0 + length_s)
    trials = tr[(tr.intervals_0 < t0 + length_s) & (tr.intervals_1 > t0)]
    return t[sel] - t0, X[sel], trials.assign(**{c: trials[c] - t0 for c in ('intervals_0', 'stimOn_times', 'feedback_times')})


if __name__ == '__main__':
    for st in STAGES:
        S, P, _ = run(st, overwrite='--overwrite' in sys.argv)
        print(f'{st:11s} {len(S)} sessions, {S.mouse.nunique()} mice; median r_resid: ' +
              ', '.join(f'{p} {g.r_resid.median():.2f}' for p, g in P.groupby('pair', sort=False)))

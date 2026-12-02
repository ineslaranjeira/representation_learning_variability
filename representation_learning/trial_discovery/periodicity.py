"""
Can the trial be found in behaviour alone? Step 1: periodicity of wheel movement (representation_learning/trial_discovery/).

Per training session, the time from the first trial start to the last trial end is cut into BIN_S bins, each labelled
moving (inside a wheel movement: fixed-threshold intervals, representation_learning/wheel_segmentation) or still.
Encoder-artefact movements count as moving. No task event is used to build the sequence.

From that sequence alone:
    acf             autocorrelation of the mean-removed moving indicator, lags 0..MAX_LAG_S
    acf_peak_lag    first clear peak of the ACF beyond MIN_PERIOD_S (local maximum after the first trough)
    acf_peak_height ACF at that peak minus ACF at the trough before it (how strongly the behaviour repeats)
    psd_period      period (1 / frequency) of the largest spectral peak between FMIN and FMAX (Welch) ABOVE a 1/f fit
                    (slow drift otherwise dominates: the raw maximum sits at the band's low edge)
    psd_prominence  that peak's log10 power above the 1/f fit
And from the task, for comparison only (never used to build the sequence):
    trial_median    median trial duration (intervals_1 - intervals_0)
    trial_cv        coefficient of variation of trial durations (behaviour cannot be more periodic than the trials)
    stim_*          the same ACF / spectral measures on the TASK's own sequence (stimulus on screen or not), i.e. the
                    rhythm the behaviour would show if it simply followed the trials
    frac_moving

    python periodicity.py      # compute + cache every training session (data/training/trial_discovery/)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'wheel_segmentation'))
import wheel_segmentation as wseg      # noqa: E402

OUT = wseg.ws.TRAIN_DIR / 'trial_discovery'
BIN_S = 0.05
MAX_LAG_S = 30.0
MIN_PERIOD_S = 1.0
FMIN, FMAX = 0.05, 1.0              # Hz: periods 1-20 s


def session_sequence(mouse, eid):
    """-> times, moving indicator (0/1), trials table."""
    lab = pd.read_parquet(wseg.LABEL_DIR / f'labels_{eid}_{mouse}.pqt')
    tr = pd.read_parquet(wseg.ws._dm_path(mouse, eid) / f'trials_{eid}_{mouse}')
    t0, t1 = np.nanmin(tr.intervals_0), np.nanmax(tr.intervals_1)
    t = np.arange(t0, t1, BIN_S) + BIN_S / 2
    on, off = lab.onset.to_numpy(), lab.offset.to_numpy()
    o = np.argsort(on); on, off = on[o], off[o]
    j = np.searchsorted(on, t, side='right') - 1
    moving = ((j >= 0) & (t < off[np.clip(j, 0, None)])).astype(float)
    return t, moving, tr


def acf(x, max_lag):
    x = x - x.mean()
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, nfft)
    c = np.fft.irfft(f * np.conj(f), nfft)[:max_lag + 1]
    return c / c[0] if c[0] > 0 else c


def acf_peak(c, lags, min_lag):
    """First clear peak beyond min_lag: the maximum between the first trough after min_lag and the next trough.
    -> (lag, height above that first trough) or (nan, nan)."""
    i0 = int(np.searchsorted(lags, min_lag))
    d = np.diff(c[i0:])
    tr = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))          # local minima
    if not len(tr):
        return np.nan, np.nan
    a = i0 + tr[0] + 1
    nxt = tr[tr > tr[0] + 1]
    b = i0 + (nxt[0] + 1 if len(nxt) else len(c) - 1 - i0)
    if b <= a + 1:
        return np.nan, np.nan
    p = a + int(np.argmax(c[a:b]))
    return float(lags[p]), float(c[p] - c[a])


def session_periodicity(mouse, eid):
    from scipy.signal import welch
    try:
        t, mv, tr = session_sequence(mouse, eid)
    except Exception as e:
        return dict(mouse=mouse, eid=eid, error=f'{type(e).__name__}: {e}'[:150]), None
    L = int(MAX_LAG_S / BIN_S)
    if len(mv) < 4 * L or mv.std() == 0:
        return dict(mouse=mouse, eid=eid, error='too short / constant'), None
    c = acf(mv, L)
    lags = np.arange(L + 1) * BIN_S
    pk_lag, pk_h = acf_peak(c, lags, MIN_PERIOD_S)
    f, P = welch(mv - mv.mean(), fs=1 / BIN_S, nperseg=min(len(mv), 4096))
    band = (f >= FMIN) & (f <= FMAX)
    # slow drift gives a 1/f background that swamps any rhythm: fit log P ~ a + b log f in the band and take the
    # largest peak ABOVE that fit (as FOOOF-style aperiodic correction)
    lf, lp = np.log10(f[band]), np.log10(P[band])
    resid = lp - np.polyval(np.polyfit(lf, lp, 1), lf)
    k = int(np.argmax(resid))
    # the TASK's rhythm, measured the same way, for comparison only: stimulus on screen (stimOn -> stimOff; missing
    # stimOff = intervals_1 - 0.5 s, exact by protocol)
    son = wseg.wmc.stim_times(tr).to_numpy(float)
    soff = tr['stimOff_times'].to_numpy(float) if 'stimOff_times' in tr else np.full(len(tr), np.nan)
    soff = np.where(np.isfinite(soff), soff, tr.intervals_1.to_numpy(float) - 0.5)
    o = np.argsort(son); son, soff = son[o], soff[o]
    kk = np.searchsorted(son, t, side='right') - 1
    vis = ((kk >= 0) & (t < soff[np.clip(kk, 0, None)])).astype(float)
    cs = acf(vis, L)
    st_lag, st_h = acf_peak(cs, lags, MIN_PERIOD_S)
    fs_, Ps = welch(vis - vis.mean(), fs=1 / BIN_S, nperseg=min(len(vis), 4096))
    lps = np.log10(Ps[band] + 1e-20); rs = lps - np.polyval(np.polyfit(lf, lps, 1), lf)
    dur = (tr.intervals_1 - tr.intervals_0).to_numpy(float)
    dur = dur[np.isfinite(dur) & (dur > 0)]
    row = dict(mouse=mouse, eid=eid, minutes=len(mv) * BIN_S / 60, n_trials=len(tr), frac_moving=mv.mean(),
               acf_peak_lag=pk_lag, acf_peak_height=pk_h, psd_period=1 / f[band][k],
               psd_prominence=float(resid[k]),            # log10 power above the 1/f fit at the peak
               trial_median=np.median(dur), trial_cv=dur.std() / dur.mean(),
               stim_acf_peak_lag=st_lag, stim_acf_peak_height=st_h, stim_psd_period=1 / f[band][int(np.argmax(rs))],
               stim_psd_prominence=float(rs.max()), r_moving_stim=float(np.corrcoef(mv, vis)[0, 1]))
    return row, c


def run(n_jobs=12, overwrite=False):
    """-> (per-session table, ACF array (sessions, lags)), cached."""
    f_t, f_a = OUT / 'periodicity.pqt', OUT / 'acf.npz'
    if f_t.exists() and f_a.exists() and not overwrite:
        z = np.load(f_a)
        return pd.read_parquet(f_t), z['acf'], z['lags']
    from joblib import Parallel, delayed
    c = wseg.cohort()
    res = Parallel(n_jobs=n_jobs)(delayed(session_periodicity)(m, e) for m, e in zip(c.mouse, c.eid))
    tab = pd.DataFrame([r for r, _ in res]).merge(c[['eid', 'order', 'position', 'stage']], on='eid')
    ok = [a is not None for _, a in res]
    A = np.array([a for _, a in res if a is not None], dtype=np.float32)
    tab = tab[ok].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(f_t)
    lags = np.arange(A.shape[1]) * BIN_S
    np.savez(f_a, acf=A, lags=lags)
    return tab, A, lags


if __name__ == '__main__':
    tab, A, lags = run(overwrite='--overwrite' in sys.argv)
    print(len(tab), 'sessions;', tab[['acf_peak_lag', 'acf_peak_height', 'psd_period', 'psd_prominence', 'trial_median', 'trial_cv']]
          .describe().round(2).to_string())

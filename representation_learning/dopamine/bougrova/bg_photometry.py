"""
Bougrova dataset (Mainen lab DA photometry, 2025-26 cohort): photometry preprocessing (dopamine/bougrova/).

Recordings: one fibre per mouse, at dopamine cell bodies (VTA or SNc; DAT-Cre x Ai148, GCaMP6f), 470 nm signal +
415 nm isosbestic, interleaved; `valid` flags good samples. The signal file spans more than the task (the rig records
before / after), so the task period is cut from the trials table (first trial start - 60 s .. last trial end + 60 s).

    region(roi)          VTA / SNc (+ hemisphere where the ROI name gives it: -l / -r; None otherwise)
    signal(eid, method, zscore=False)  per session, dF/F in % (zscore=True: z-scored over the task period):
                           'paper'      as the Pan pipeline: 470 nm dF/F against a centred 60 s rolling mean (comparable
                                        with pan/)
                           'isosbestic' 470 and 415 each dF/F vs their 60 s rolling mean, then the 415 trace regressed out
                                        of the 470 trace (linear fit over the task period): removes movement / haemodynamic
                                        artefacts shared by both wavelengths
                         -> DataFrame(times, DA), resampled to 50 Hz
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent, HERE.parent / 'pan'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import da_behaviour as db        # noqa: E402

FS = 50.


def region(roi_table):
    r = str(roi_table.brain_region.iloc[0])
    area = 'VTA' if r.upper().startswith('VTA') else 'SNc'
    hemi = r.split('-')[1] if '-' in r else None
    return area, hemi


def _dff(v, t, window_s=60.):
    fr = 1 / np.median(np.diff(t))
    F = pd.Series(v).rolling(int(window_s * fr), center=True, min_periods=int(window_s * fr) // 2).mean().to_numpy()
    return (v - F) / F


def signal(eid, method='paper', one=None, pad=60., zscore=False):
    sig, roi = db.photometry(eid, one)
    tr = db._trials(eid, one or db._one())
    t0, t1 = tr.intervals_0.min() - pad, tr.intervals_1.max() + pad
    col = roi.index[0]
    ok = sig.valid.astype(bool) if 'valid' in sig else np.ones(len(sig), bool)
    s470 = sig[(sig.wavelength == 470) & ok & sig.times.between(t0 - 120, t1 + 120)]
    t = s470.times.to_numpy(); d470 = _dff(s470[col].to_numpy(float), t)
    if method == 'isosbestic':
        s415 = sig[(sig.wavelength == 415) & ok & sig.times.between(t0 - 120, t1 + 120)]
        d415 = np.interp(t, s415.times.to_numpy(), _dff(s415[col].to_numpy(float), s415.times.to_numpy()))
        m = np.isfinite(d470) & np.isfinite(d415) & (t >= t0) & (t <= t1)
        b = np.polyfit(d415[m], d470[m], 1)
        d470 = d470 - np.polyval(b, d415)
    grid = np.arange(max(t0, t[0]), min(t1, t[-1]), 1 / FS)
    m = np.isfinite(d470)
    g = np.interp(grid, t[m], d470[m])
    if zscore:
        return pd.DataFrame(dict(times=grid, DA=(g - g.mean()) / g.std()))
    return pd.DataFrame(dict(times=grid, DA=100 * g))                 # dF/F in %

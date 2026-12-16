"""
Pan dataset: the reward-vs-error restart effect (movement_propensity/feedback_restart.py, BWM) and the dopamine
reward response, training days 1-5 (reward/6_restart_vs_reward_da.ipynb).

Same restart measure as BWM: responded trials, measured from feedback and censored at the next stimulus onset; in
WIN = 0.6-2.5 s after feedback, movement onsets from stillness (n_on) and seconds still (still_s); restart rate =
sum n_on / sum still_s. Wheel movements are detected here from the raw wheel with brainbox (1 kHz interpolation),
at both detector thresholds of wheel_segmentation ('8count' = IBL default, '2count' = finer); no artefact flag
(the BWM pipeline drops movements with an implausible peak speed, rare).

    trial_table(eid, subject, day)   one row per responded trial: reward, log RT, trial index, n_on / still_s per
                       detector, and per region the feedback response (mean z 0.1-0.6 s minus -0.3-0 s, as
                       pan_trials) — the window ends before most restarts in WIN would contaminate it only partly
    sessions(overwrite)  trial_table for every paper session of days 1-5 with photometry, cached
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import panvazquez as pv          # noqa: E402
import pan_day0 as p0            # noqa: E402
import pan_trials as pt          # noqa: E402

REG = ['DMS', 'DLS', 'NAcc']
DETECTORS = {'8count': (8, 1.5), '2count': (2, 1)}      # X1 encoder counts, as wheel_segmentation.DETECTORS
ENC_RES_X1 = 1024
WIN = (.6, 2.5)
DT = .05
CACHE = pv.DATA / 'restart_trials.pqt'


def _moves(t, p, det):
    import brainbox.behavior.wheel as wh
    th = wh.cm_to_rad(wh.samples_to_cm(np.array(DETECTORS[det], float), resolution=ENC_RES_X1))
    pos, tt = wh.interpolate_position(t, p.astype(float), freq=1000)
    on, off, *_ = wh.movements(tt, pos, freq=1000, pos_thresh=th[0], pos_thresh_onset=th[1])
    o = np.argsort(on)
    return on[o], off[o]


def _grid(fb, cens, on, off, edges):
    """as feedback_restart._grid: moving at each bin start, onset from stillness within each bin, observed."""
    tt = fb[:, None] + edges[None, :-1]
    k = np.searchsorted(on, tt, side='right') - 1
    moving = (k >= 0) & (off[np.maximum(k, 0)] > tt)
    k2 = np.searchsorted(on, fb[:, None] + edges[None, 1:], side='right') - 1
    onset = (k2 > k) & ~moving
    seen = edges[None, :-1] < cens[:, None]
    return moving, onset, seen


def trial_table(eid, subject, day):
    a = pv.DATA / 'alf' / eid
    tr = pd.read_parquet(a / '_ibl_trials.table.pqt')
    st = pv.stim_times(tr)
    nxt = np.r_[st[1:], np.nan]
    keep = (tr.choice.to_numpy() != 0) & np.isfinite(tr.feedback_times.to_numpy()) & np.isfinite(st)
    fb = tr.feedback_times.to_numpy(float)[keep]
    cens = np.nan_to_num(nxt[keep] - fb, nan=np.inf)
    T = pd.DataFrame(dict(subject=subject, day=day, eid=eid, trial=np.flatnonzero(keep),
                          reward=tr.feedbackType.to_numpy()[keep] > 0,
                          log_rt=np.log10(np.clip((tr.response_times.to_numpy() - st)[keep], 1e-3, None))))
    wt, wp = np.load(a / '_ibl_wheel.timestamps.npy'), np.load(a / '_ibl_wheel.position.npy')
    edges = np.round(np.arange(WIN[0], WIN[1] + DT / 2, DT), 3)
    for det in DETECTORS:
        on, off = _moves(wt, wp, det)
        moving, onset, seen = _grid(fb, cens, on, off, edges)
        T[f'n_on_{det}'] = (onset & seen).sum(1)
        T[f'still_s_{det}'] = (~moving & seen).sum(1) * DT
    sig = p0.signal_paper(eid, day0=False)
    for reg in REG:
        T[f'{reg}_fb'] = pt._window(sig, reg, fb, .1, .6)
    return T


def sessions(overwrite=False):
    if CACHE.exists() and not overwrite:
        return pd.read_parquet(CACHE)
    S = pv.sessions()
    S = S[(S.group == 'paper') & (S.training_day <= 5)]
    S = S[[(pv.DATA / 'alf' / e / 'photometry.signal.pqt').exists() for e in S.eid]]
    T = pd.concat([trial_table(r.eid, r.subject, r.training_day) for r in S.itertuples()], ignore_index=True)
    T.to_parquet(CACHE)
    return T

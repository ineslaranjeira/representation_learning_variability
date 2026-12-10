"""
How well does the movement detection match what the task calls "not still"? (representation_learning/
wheel_segmentation/; analysis in 8_detection_vs_quiescence.ipynb)

The task starts the stimulus once the wheel has been still for the quiescence period q (0.4-0.7 s) after the trial
start; if the wheel moves during the wait, the wait restarts (trial elongation). The segmentation detects a movement
when the wheel position spans > 0.049 rad within 200 ms (brainbox `movements`, onset 0.0092 rad).

    session_data(mouse, eid)       raw 200 Hz wheel position (design matrix, original 102-mouse cohort) + trials, with each
                                   trial's start, quiescence period, go cue and real elongation (go cue - start - q)
    emulate_rig(t, p, start, q, theta)   the rig rule on the raw wheel: the wait restarts whenever the position moves more
                                   than theta (rad) away from where it was when the current wait began; -> predicted
                                   stimulus time (start + elongation + q)
    emulate_intervals(on, off, start, q) the same with detected movement intervals as the restart events (what the
                                   open-loop simulation does)
    trial_table(sessions, thetas, detectors)   per trial: real elongation, rig-emulated elongation for each theta,
                                   interval-emulated elongation for each detector setting. Cached.
    DETECTORS                      brainbox `movements` settings to compare (pos_thresh / onset threshold, rad)
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import wheel_cohort as wc               # noqa: E402

X1 = 2 * np.pi / 1024                   # rad per encoder count (X1 decoding, training rigs)
DETECTORS = {                           # name: (pos_thresh, pos_thresh_onset) in rad, over 200 ms
    'segmentation (8 / 1.5 counts)': (8 * X1, 1.5 * X1),
    '4 / 1 counts': (4 * X1, 1 * X1),
    '2 / 1 counts': (2 * X1, 1 * X1),
    '1 count (any step)': (1 * X1 * 0.999, 1 * X1 * 0.999),
}
THETAS = np.round(np.array([1, 2, 3, 4, 5, 6, 8, 12]) * X1, 4)   # rig thresholds to test, in rad


def session_data(mouse, eid):
    import wheel_states_stages as ws
    d = ws._dm_path(mouse, eid)
    if d is None or not (d / f'design_matrix_{eid}_{mouse}').exists():
        return None
    dm = pd.read_parquet(d / f'design_matrix_{eid}_{mouse}', columns=['times', 'position']).dropna()
    tr = pd.read_parquet(d / f'trials_{eid}_{mouse}')
    qc = 'quiescencePeriod' if 'quiescencePeriod' in tr else ('quiescence' if 'quiescence' in tr else None)
    if qc is None:
        return None
    tr = tr.assign(q=tr[qc], start=tr.intervals_0, go=tr.goCue_times)
    tr = tr[np.isfinite(tr.q) & np.isfinite(tr.start) & np.isfinite(tr.go)].copy()
    tr['elong_real'] = tr.go - tr.start - tr.q
    return dm.times.to_numpy(float), dm.position.to_numpy(float), tr


def emulate_rig(t, p, start, q, theta, t_max=60.):
    """Stimulus time under the rule 'restart the wait when |p - p(wait start)| > theta'."""
    s = start
    i = np.searchsorted(t, s)
    end = start + t_max
    while s < end:
        j1 = np.searchsorted(t, s + q)
        if i >= len(t):
            break
        ref = p[i]
        k = np.flatnonzero(np.abs(p[i:j1] - ref) > theta)
        if not len(k):
            return s + q
        i = i + k[0]
        s = t[i]
    return np.nan


def emulate_intervals(on, off, start, q, t_max=60.):
    """Stimulus time when any detected movement overlapping the wait restarts it (from the movement's end)."""
    s = start
    while s < start + t_max:
        j = np.searchsorted(off, s, side='right')
        if j < len(on) and on[j] < s + q:
            s = off[j]
        else:
            return s + q
    return np.nan


def _session_trials(mouse, eid, thetas, detectors):
    import brainbox.behavior.wheel as wh
    x = session_data(mouse, eid)
    if x is None:
        return None
    t, p, tr = x
    pos1k, t1k = wh.interpolate_position(t, p, freq=1000)
    out = tr[['start', 'q', 'go', 'elong_real']].copy()
    out['eid'], out['mouse'] = eid, mouse
    out['trial'] = np.arange(len(out))
    for th in thetas:
        out[f'rig_{th:.4f}'] = [emulate_rig(t1k, pos1k, s, q, th) - s - q for s, q in zip(out.start, out.q)]
    for name, (pt, po) in detectors.items():
        on, off, *_ = wh.movements(t1k, pos1k, freq=1000, pos_thresh=pt, pos_thresh_onset=po)
        out[f'det_{name}'] = [emulate_intervals(on, off, s, q) - s - q for s, q in zip(out.start, out.q)]
        if name.startswith('segmentation'):
            out['n_moves_seg'] = len(on)
    return out


def sessions(n_per_mouse=2, seed=0):
    """Day-1 and one later training session per mouse among sessions with the raw 200 Hz wheel on disk."""
    import wheel_states_stages as ws
    c = wc.cohort()
    has = [ws._dm_path(m, e) is not None and (ws._dm_path(m, e) / f'design_matrix_{e}_{m}').exists() for m, e in zip(c.mouse, c.eid)]
    c = c[np.array(has)]
    rng = np.random.default_rng(seed)
    rows = []
    for m, g in c.groupby('mouse'):
        g = g.sort_values('order')
        rows.append(g.iloc[0])
        if n_per_mouse > 1 and len(g) > 1:
            rows.append(g.iloc[rng.integers(1, len(g))])
    return pd.DataFrame(rows)[['mouse', 'eid', 'order', 'stage']].reset_index(drop=True)


def trial_table(overwrite=False, n_jobs=8):
    f = wc.OUT_DIR / 'quiescence_check.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    S = sessions()
    res = Parallel(n_jobs=n_jobs)(delayed(_session_trials)(m, e, THETAS, DETECTORS) for m, e in zip(S.mouse, S.eid))
    T = pd.concat([r for r in res if r is not None], ignore_index=True).merge(S, on=['mouse', 'eid'])
    T.to_parquet(f)
    return T


# ------------------------------------------------------------------------------------------------
# Rerunning the segmentation with a finer detector (preview; 9_finer_detection_preview.ipynb)
# ------------------------------------------------------------------------------------------------
SEG = (8 * X1, 1.5 * X1)                # current segmentation (pos_thresh, onset) in rad
FINE = (2 * X1, 1 * X1)                 # candidate: 2 counts in 200 ms, onset at 1 count


def detect(t1k, p1k, thresholds):
    import brainbox.behavior.wheel as wh
    on, off, *_ = wh.movements(t1k, p1k, freq=1000, pos_thresh=thresholds[0], pos_thresh_onset=thresholds[1])
    return np.asarray(on, float), np.asarray(off, float)


def _moves_table(t60, v60, on, off, tr, model):
    """Every detected movement inside the trials: shape properties as the segmentation computes them + K=15 type and
    the GMM log-likelihood of its features (how well the existing types describe it)."""
    import wheel_segmentation as wseg
    S, info = wseg.wmc.shapes(t60, v60, np.c_[on, off])
    if not len(info):
        return info
    info = wseg.add_shape_columns(S, info)
    nt = S.shape[1]
    dt = (info.duration.to_numpy() + 2 * wc.PAD) / nt
    pad = np.round(nt * wc.PAD / (info.duration.to_numpy() + 2 * wc.PAD)).astype(int)
    idx = np.arange(nt)
    inside = (idx[None, :] >= pad[:, None]) & (idx[None, :] < nt - pad[:, None])
    info['mean_speed'] = (np.abs(S) * inside).sum(1) / inside.sum(1)
    info['travel'] = np.abs(S).sum(1) * dt
    info['net'] = np.abs(S.sum(1) * dt)
    info['artefact'] = (info.peak >= wseg.MAX_PEAK).to_numpy()
    ok = ~info.artefact.to_numpy()
    info['c15'], info['loglik'] = -1, np.nan
    if ok.any():
        F = wseg.features(model['fm'], wseg.align(S[ok]), info.duration.to_numpy()[ok])
        info.loc[ok, 'c15'] = model['order'][model['gm'].predict(F)]
        info.loc[ok, 'loglik'] = model['gm'].score_samples(F)
    ep = [wseg.wmc.epoch_of(o, tr) for o in info.onset]
    info['epoch'], info['trial'] = [a for a, _ in ep], [b for _, b in ep]
    return info[(info.trial >= 0)].reset_index(drop=True)


def _overlaps(on_a, off_a, on_b, off_b):
    """For each interval of a: number of b intervals overlapping it, and the index of the first one (-1 if none)."""
    j0 = np.searchsorted(off_b, on_a, side='left')       # first b ending at / after a's onset
    j1 = np.searchsorted(on_b, off_a, side='right')      # b starting after a's offset are excluded
    n = np.maximum(j1 - j0, 0)
    return n, np.where(n > 0, j0, -1)


def _rerun_one(mouse, eid):
    import brainbox.behavior.wheel as wh
    import wheel_segmentation as wseg
    try:
        x = session_data(mouse, eid)
        if x is None:
            return None
        t, p, _ = x
        p1k, t1k = wh.interpolate_position(t, p, freq=1000)
        t60, v60, _, tr = wseg.ws.load_stage_session(mouse, eid)
        import pickle                             # the cohort's K=15 fit, by path: joblib workers re-import
        with open(wc.OUT_DIR / 'k_selection' / f'gmm_K{wc.K_FINAL}.pkl', 'rb') as fh:     # wheel_segmentation with
            model = pickle.load(fh)                                                     # the 102-mouse OUT_DIR
        out = {}
        for name, th in (('old', SEG), ('new', FINE)):
            on, off = detect(t1k, p1k, th)
            out[name] = _moves_table(t60, v60, on, off, tr, model)
        o, n = out['old'], out['new']
        # new -> how many old movements it contains / overlaps; old -> which new movement absorbed it
        n['n_old'], _ = _overlaps(n.onset.to_numpy(), n.offset.to_numpy(), o.onset.to_numpy(), o.offset.to_numpy())
        _, o['new_idx'] = _overlaps(o.onset.to_numpy(), o.offset.to_numpy(), n.onset.to_numpy(), n.offset.to_numpy())
        o['new_c15'] = np.where(o.new_idx >= 0, n.c15.to_numpy()[o.new_idx.clip(0)] if len(n) else -1, -1)
        o['new_n_old'] = np.where(o.new_idx >= 0, n.n_old.to_numpy()[o.new_idx.clip(0)] if len(n) else 0, 0)
        for name, d in out.items():
            d['detector'], d['mouse'], d['eid'] = name, mouse, eid
        span = (tr.intervals_0.min(), np.nanmax(tr.intervals_1))
        res = pd.concat(out.values(), ignore_index=True)
        res['session_minutes'] = (span[1] - span[0]) / 60
        return res
    except Exception as ex:                       # noqa: BLE001
        return f'error {type(ex).__name__}: {ex}'


def rerun_table(overwrite=False, n_jobs=8):
    """Every movement of the 202 quiescence-check sessions (sessions()), detected with the current segmentation
    thresholds ('old', 8 / 1.5 counts) and with the finer candidate ('new', 2 / 1 counts), labelled with the existing
    K=15 types. Columns: detector, onset, offset, duration, peak, mean_speed, travel, net, reversals, balance, direction,
    c15, loglik (GMM log-likelihood), epoch, trial; n_old (new: old movements it overlaps); new_idx / new_c15 /
    new_n_old (old: the new movement that contains it). Cached."""
    f = wc.OUT_DIR / 'finer_detection_preview.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    S = sessions()
    res = Parallel(n_jobs=n_jobs)(delayed(_rerun_one)(m, e) for m, e in zip(S.mouse, S.eid))
    bad = [r for r in res if isinstance(r, str)]
    if bad:
        print(f'{len(bad)} sessions failed, e.g. {bad[0]}')
    T = pd.concat([r for r in res if isinstance(r, pd.DataFrame)], ignore_index=True).merge(S, on=['mouse', 'eid'])
    T.to_parquet(f)
    return T

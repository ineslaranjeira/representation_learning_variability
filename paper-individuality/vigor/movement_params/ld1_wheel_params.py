"""
The representation-learning module's task-agnostic wheel-movement parameters, measured in the paper's LD1 sessions
(proficient biased / ephys sessions of the individuality cohort, paper-individuality/lab_controls.LDA).

Per LD1 session, for one movement detector (WHEEL_DETECTOR = 8count | 2count, set in the environment before import):
    1. wheel + trials from Alyx -> 200 Hz design matrix, fixed-threshold movement intervals + shapes, labels with the
       learning cohort's K = 15 fit, per-movement mean speed      (wheel_stream.process_one, as for training sessions)
    2. wheel_cohort._params_one          how often / how vigorous / how monotonic (wheel_cohort.MOVE_PARAMS)
    3. feedback_restart.propensity       movement onsets per minute of stillness (all, and outside 0-2.5 s after feedback)
    4. feedback_restart.trial_table      restart rate from stillness 0.6-2.5 s after reward vs error

The design matrix and raw ALF wheel are deleted after processing (as in wheel_stream); trials files, shapes, labels
and mean speeds stay in the learning-cohort folders, keyed by eid (the training cohort is defined by
wheel_stream.sessions(), so these extra sessions never enter it).

    WHEEL_DETECTOR=8count python ld1_wheel_params.py [--n-jobs 6]
    -> data/ld1_wheel_params_<det>.pqt  (one row per session: params + propensity + restart rates + status)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PI = HERE.parents[1]
RL = PI.parent / 'representation_learning'
for _d in (PI, RL / 'learning_cohort', RL / 'wheel_segmentation', RL / 'movement_propensity'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
# learning_milestones/milestones.py under its own name (learning_overview/milestones.py shares the module name)
import importlib.util as _ilu  # noqa: E402
if 'milestones_lm' not in sys.modules:
    _s = _ilu.spec_from_file_location('milestones_lm', RL / 'learning_milestones' / 'milestones.py')
    _m = _ilu.module_from_spec(_s); sys.modules['milestones_lm'] = _m; _s.loader.exec_module(_m)

DET = os.environ.get('WHEEL_DETECTOR', '8count')
OUT = HERE / 'data'


def ld1_sessions():
    import lab_controls as lcn
    L = lcn.LDA
    return L[['mouse_name', 'session', 'LD1', 'lab']].rename(columns={'mouse_name': 'mouse', 'session': 'eid'})


def _redirect():
    """Label with the learning cohort's K = 15 fit (wheel_cohort.use() does the same; joblib re-imports modules)."""
    import wheel_segmentation as wseg
    import wheel_cohort as wc
    wseg.OUT_DIR = wc.OUT_DIR
    wseg.LABEL_DIR = wc.LABEL_DIR
    return wseg, wc


def one(mouse, eid, models):
    import warnings
    warnings.filterwarnings('ignore')
    wseg, wc = _redirect()
    import wheel_stream as wst
    import feedback_restart as fr
    r = wst.process_one(mouse, eid, models)
    row = dict(mouse=mouse, eid=eid, status=r['status'], seconds=r['seconds'])
    if r['status'] not in ('ok', 'cached'):
        return row
    try:
        p = wc._params_one(mouse, eid)
        if p is None:
            return dict(row, status='params: none')
        row.update(p)
        row.update(fr.propensity(mouse, eid, DET).iloc[0].drop(['mouse', 'eid']).add_prefix('prop_').to_dict())
        T = fr.trial_table(mouse, eid, DET)
        for rew, nm in ((True, 'reward'), (False, 'error')):
            t = T[T.reward == rew]
            row[f'restart_{nm}'] = t.n_on.sum() / t.still_s.sum() if t.still_s.sum() > 0 else np.nan
            row[f'n_{nm}'] = len(t)
    except Exception as e:                               # noqa: BLE001
        row['status'] = f'params error: {type(e).__name__}: {e}'[:200]
    return row


def run(n_jobs=6, limit=None):
    from joblib import Parallel, delayed
    wseg, wc = _redirect()
    S = ld1_sessions()
    if limit:
        S = S.iloc[:limit]
    models = {15: wseg.load_model(15)}
    print(f'{DET}: {len(S)} sessions, labels in {wc.LABEL_DIR}', flush=True)
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(one)(m, e, models) for m, e in zip(S.mouse, S.eid))
    R = S.merge(pd.DataFrame(rows), on=['mouse', 'eid'], how='left')
    OUT.mkdir(exist_ok=True)
    R.to_parquet(OUT / f'ld1_wheel_params_{DET}.pqt')
    print(R.status.str.split(':').str[0].value_counts().to_string(), flush=True)
    return R


def task_end(mouse, eid):
    """End of the task: last trial end, or last feedback + 2 s when intervals_1 is corrupt."""
    import milestones_lm as mm
    tr = mm.session_trials(mouse, eid)
    fb = tr.feedback_times.max()
    e = tr.intervals_1.max()
    return float(e) if np.isfinite(e) and fb <= e < fb + 10 else float(fb + 2)


def params_task(mouse, eid):
    """wheel_cohort._params_one restricted to movements that start before the task ends. In ephys sessions the
    passive protocol follows the task and its movements are labelled with the last trial index (trial >= 0), which
    inflates the session span and dilutes the rates. Same definitions otherwise."""
    wseg, wc = _redirect()
    import wheel_stream as wst
    f = wc.LABEL_DIR / f'labels_{eid}_{mouse}.pqt'
    if not f.exists():
        return None
    lab = pd.read_parquet(f)
    fs, _ = wseg._paths(mouse, eid)
    S = np.load(fs)
    if len(S) != len(lab):
        return None
    t1 = task_end(mouse, eid)
    keep = (~lab.artefact & (lab.trial >= 0) & (lab.onset < t1)).to_numpy()
    n_post = int((~lab.artefact & (lab.onset >= t1)).sum())
    lab, S = lab[keep].reset_index(drop=True), S[keep]
    if len(lab) < 20:
        return None
    PAD = wc.PAD
    dt = (lab.duration.to_numpy() + 2 * PAD) / S.shape[1]
    travel = np.abs(S).sum(1) * dt
    net = np.abs(S.sum(1) * dt)
    rev = np.array([wseg.wmc.reversals(a) for a in S])
    ms = wst.MS / f'{eid}.pqt'
    msp = lab[['movement']].merge(pd.read_parquet(ms)[['movement', 'mean_speed']], on='movement', how='left').mean_speed \
        if ms.exists() else pd.Series(np.nan)
    on, off = lab.onset.to_numpy(), lab.offset.to_numpy()
    o = np.argsort(on); on, off = on[o], off[o]
    gaps = on[1:] - off[:-1]; gaps = gaps[gaps > 0]
    minutes = (off.max() - on.min()) / 60
    moving = (off - on).sum() / 60
    return dict(eid=eid, mouse=mouse, n_moves=len(lab), n_post_task=n_post, minutes=minutes,
                rate_per_min=len(lab) / minutes, frac_time_moving=moving / minutes,
                gap_median=np.median(gaps), gap_log_sd=np.log10(gaps).std(), frac_gaps_short=(gaps < 0.5).mean(),
                peak_median=lab.peak.median(), mean_speed_median=float(np.nanmedian(msp)),
                travel_median=np.median(travel), duration_median=lab.duration.median(),
                frac_monotonic=(rev == 0).mean(), reversals_mean=rev.mean(), net_over_travel=np.median(net / travel))


def task_table(det=None, n_jobs=8, overwrite=False):
    """params_task for every processed LD1 session, merged with the runner's propensity / restart columns."""
    det = det or DET
    f = OUT / f'ld1_wheel_params_task_{det}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    R = load(det)
    R = R[R.status.isin(['ok', 'cached'])]
    rows = Parallel(n_jobs=n_jobs)(delayed(params_task)(m, e) for m, e in zip(R.mouse, R.eid))
    P = pd.DataFrame([r for r in rows if r is not None])
    keep = ['mouse', 'eid', 'LD1', 'lab'] + [c for c in R if c.startswith(('prop_', 'restart_', 'n_reward', 'n_error'))]
    P = R[keep].merge(P, on=['mouse', 'eid'])
    P.to_parquet(f)
    return P


EPOCHS = ['Pre-quiescence', 'Quiescence', 'Choice', 'ITI']


def epoch_bounds(tr):
    """Per trial the paper's epoch edges (segmentation/syllable_pipeline._labels): Pre-quiescence = trial start ->
    go cue - quiescence period; Quiescence = -> go cue; Choice = go cue -> feedback (stimulus + choice); ITI = feedback
    -> trial end (- 1 s after errors). Time outside these (between trials) is 'other'."""
    go = tr.goCueTrigger_times.fillna(tr.stimOn_times) if 'goCueTrigger_times' in tr else tr.stimOn_times
    qp = tr.quiescencePeriod if 'quiescencePeriod' in tr else pd.Series(np.nan, index=tr.index)
    i1 = tr.intervals_1 - np.where(tr.feedbackType == -1, 1., 0.)
    E = pd.DataFrame({'i0': tr.intervals_0, 'q0': go - qp, 'go': go, 'fb': tr.feedback_times, 'i1': i1}).astype(float)
    return E


def assign_epoch(t, E):
    """Epoch of each time point t (by the trial whose start precedes it)."""
    i = np.searchsorted(E.i0.to_numpy(), t, side='right') - 1
    out = np.full(len(t), 'other', dtype=object)
    ok = i >= 0
    e = E.iloc[np.maximum(i, 0)]
    q0, go, fb, i1 = (e[c].to_numpy() for c in ('q0', 'go', 'fb', 'i1'))
    out[ok & (t < q0)] = 'Pre-quiescence'
    out[ok & (t >= q0) & (t < go)] = 'Quiescence'
    out[ok & (t >= go) & (t < fb)] = 'Choice'
    out[ok & (t >= fb) & (t < i1)] = 'ITI'
    return out


def _moves_one(mouse, eid):
    wseg, wc = _redirect()
    import wheel_stream as wst
    mm = sys.modules['milestones_lm']
    lab = pd.read_parquet(wc.LABEL_DIR / f'labels_{eid}_{mouse}.pqt')
    fs, _ = wseg._paths(mouse, eid)
    S = np.load(fs)
    if len(S) != len(lab):
        return None
    tr = mm.session_trials(mouse, eid)
    t1 = task_end(mouse, eid)
    keep = (~lab.artefact & (lab.trial >= 0) & (lab.onset < t1)).to_numpy()
    d, S = lab[keep].reset_index(drop=True), S[keep]
    ms = wst.MS / f'{eid}.pqt'
    d['mean_speed'] = d[['movement']].merge(pd.read_parquet(ms)[['movement', 'mean_speed']], on='movement',
                                            how='left').mean_speed.to_numpy() if ms.exists() else np.nan
    d['reversals'] = [wseg.wmc.reversals(a) for a in S]
    d = d.sort_values('onset').reset_index(drop=True)
    E = epoch_bounds(tr)
    d['epoch'] = assign_epoch(d.onset.to_numpy(), E)
    M = d[['onset', 'duration', 'peak', 'mean_speed', 'reversals', 'direction', 'epoch', 'c15']].assign(mouse=mouse, eid=eid)
    on, off, dr = d.onset.to_numpy(), d.offset.to_numpy(), d.direction.to_numpy()
    g = on[1:] - off[:-1]
    ok = g > 0
    G = pd.DataFrame(dict(mouse=mouse, eid=eid, start=off[:-1][ok], pause=g[ok],
                          epoch=assign_epoch(off[:-1][ok], E), epoch_end=assign_epoch(on[1:][ok], E),
                          same_direction=(dr[1:] == dr[:-1])[ok]))
    # time in each epoch over the task (for rates per epoch)
    tt = np.arange(tr.intervals_0.min(), t1, 0.01)
    ep = pd.Series(assign_epoch(tt, E)).value_counts() * 0.01
    T = pd.DataFrame([dict(mouse=mouse, eid=eid, **{f't_{k}': float(ep.get(k, 0.)) for k in EPOCHS + ['other']})])
    return M, G, T


def movement_table(det=None, n_jobs=8, overwrite=False):
    """-> (movements, pauses, epoch_time), task-restricted, every LD1 session, with LD1 and lab attached.
    movements: onset, duration, peak (rad/s), mean_speed (rad/s), reversals, direction, epoch (of the onset), c15
    pauses:    start, pause (s), epoch (of the pause start) / epoch_end, same_direction (movements on either side)
    epoch_time: seconds per epoch per session."""
    det = det or DET
    fs_ = [OUT / f'ld1_{n}_{det}.pqt' for n in ('movements', 'pauses', 'epoch_time')]
    if all(f.exists() for f in fs_) and not overwrite:
        return tuple(pd.read_parquet(f) for f in fs_)
    from joblib import Parallel, delayed
    R = load(det)
    R = R[R.status.isin(['ok', 'cached'])]
    res = [r for r in Parallel(n_jobs=n_jobs)(delayed(_moves_one)(m, e) for m, e in zip(R.mouse, R.eid)) if r is not None]
    info = R[['eid', 'LD1', 'lab']]
    tabs = tuple(pd.concat([r[i] for r in res], ignore_index=True).merge(info, on='eid') for i in range(3))
    for f, x in zip(fs_, tabs):
        x.to_parquet(f)
    return tabs


def load(det='8count'):
    return pd.read_parquet(OUT / f'ld1_wheel_params_{det}.pqt')


if __name__ == '__main__':
    a = sys.argv
    run(int(a[a.index('--n-jobs') + 1]) if '--n-jobs' in a else 6,
        int(a[a.index('--limit') + 1]) if '--limit' in a else None)

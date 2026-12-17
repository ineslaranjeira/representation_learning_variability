"""
Encoder resolution of the LD1 sessions, and what the finer 2-count detector adds over the 8-count one
(ld1_detector_check.ipynb).

Per LD1 session, from the raw ALF wheel (downloaded, then deleted again if it was not cached before):
    resolution     the smallest position step: X1 = 2π/1024 rad (0.00614), X4 = 2π/4096 rad (0.00153)
    movements      every task movement of both detectors (labels, task-restricted as ld1_wheel_params), with
                   overlap: does it overlap a movement of the other detector
                   travel_steps / net_steps: summed |Δposition| and |net displacement| inside the movement, in raw
                   encoder steps and in X1 counts (the unit the detector thresholds are defined in)
The raw position of a few sessions is kept for the example traces (data/detector_examples/).

    python detector_check.py [--n-jobs 6]
"""
import os
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ld1_wheel_params as lwp      # noqa: E402

OUT = HERE / 'data'
EX = OUT / 'detector_examples'
X1 = 2 * np.pi / 1024
X4 = 2 * np.pi / 4096
DETS = ('8count', '2count')


def label_dir(det):
    return lwp.sys.modules['milestones_lm'].label_dir(det)


def task_moves(mouse, eid, det):
    d = pd.read_parquet(label_dir(det) / f'labels_{eid}_{mouse}.pqt')
    t1 = lwp.task_end(mouse, eid)
    return d[~d.artefact & (d.trial >= 0) & (d.onset < t1)].sort_values('onset').reset_index(drop=True)


def overlaps(a_on, a_off, b_on, b_off):
    """For each interval of a: does it overlap any interval of b? b's intervals are sorted and do not overlap each
    other, so the only candidate is the last b starting before a ends."""
    i = np.searchsorted(b_on, a_off, side='left') - 1
    return (i >= 0) & (b_off[np.maximum(i, 0)] > a_on)


def one_session(mouse, eid, keep_raw=False):
    import warnings
    warnings.filterwarnings('ignore')
    import wheel_stream as wst
    from one.api import ONE
    before = set(wst._raw_wheel_files(eid))
    try:
        w = ONE(mode='remote').load_object(eid, 'wheel', collection='alf')
        t, pos = np.asarray(w['timestamps'], float), np.asarray(w['position'], float)
    except Exception as e:                                       # noqa: BLE001
        return dict(mouse=mouse, eid=eid, status=f'error {type(e).__name__}: {e}'[:150]), None
    finally:
        for f in set(wst._raw_wheel_files(eid)) - before:
            try:
                f.unlink()
            except OSError:
                pass
    dp = np.abs(np.diff(pos))
    nz = dp[dp > 1e-9]
    step = float(np.median(nz[nz < 3 * X1])) if len(nz) else np.nan
    res = 'X4' if abs(step - X4) < abs(step - X1) else 'X1'
    cum = np.r_[0, np.cumsum(dp)]                                # summed |Δposition| up to each sample
    L = {d: task_moves(mouse, eid, d) for d in DETS}
    rows = []
    for d, other in (('8count', '2count'), ('2count', '8count')):
        a, b = L[d], L[other]
        ov = overlaps(a.onset.to_numpy(), a.offset.to_numpy(), b.onset.to_numpy(), b.offset.to_numpy())
        i0, i1 = np.searchsorted(t, a.onset.to_numpy()), np.searchsorted(t, a.offset.to_numpy())
        i1 = np.minimum(i1, len(pos) - 1); i0 = np.minimum(i0, i1)
        travel = cum[i1] - cum[i0]
        net = np.abs(pos[i1] - pos[np.maximum(i0 - 1, 0)])
        rows.append(pd.DataFrame(dict(mouse=mouse, eid=eid, det=d, onset=a.onset, duration=a.duration, peak=a.peak,
                                      overlap=ov, travel_x1=travel / X1, net_x1=net / X1,
                                      travel_steps=travel / step, net_steps=net / step)))
    M = pd.concat(rows, ignore_index=True)
    s = dict(mouse=mouse, eid=eid, status='ok', step_rad=step, resolution=res, n_samples=len(pos),
             n_8=len(L['8count']), n_2=len(L['2count']))
    if keep_raw:
        EX.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(EX / f'{eid}.npz', t=t, pos=pos)
        for dd in DETS:
            L[dd][['onset', 'offset', 'peak', 'c15']].to_parquet(EX / f'{eid}_{dd}.pqt')
    return s, M


def run(n_jobs=6, n_examples=3):
    from joblib import Parallel, delayed
    S = lwp.ld1_sessions()
    rng = np.random.default_rng(0)
    ex = set(rng.choice(S.eid, 12, replace=False))              # raw kept for 12 random sessions (examples)
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(one_session)(m, e, e in ex) for m, e in zip(S.mouse, S.eid))
    R = pd.DataFrame([o[0] for o in out]).merge(S, on=['mouse', 'eid'])
    M = pd.concat([o[1] for o in out if o[1] is not None], ignore_index=True)
    R.to_parquet(OUT / 'detector_check_sessions.pqt')
    M.to_parquet(OUT / 'detector_check_movements.pqt')
    print(R.status.str[:30].value_counts().to_string())
    print(R.resolution.value_counts().to_string())
    return R, M


def load():
    return pd.read_parquet(OUT / 'detector_check_sessions.pqt'), pd.read_parquet(OUT / 'detector_check_movements.pqt')


if __name__ == '__main__':
    a = sys.argv
    run(int(a[a.index('--n-jobs') + 1]) if '--n-jobs' in a else 6)

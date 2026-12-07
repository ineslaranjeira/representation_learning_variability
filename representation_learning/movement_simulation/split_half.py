"""
Split-half validation of the open-loop sampler (representation_learning/movement_simulation/; analysis in
3_split_half_validation.ipynb).

Each day-1 session (session_theta's sessions) is cut at the midpoint of its movement span (first to last movement inside
the trials). The five sampler parameters are measured on ONE half only (same definitions as
movement_sampler.session_theta), a stream of that half's length is simulated and run through the task (task_sim), and
compared with the real behaviour of the SAME half (in-sample) and of the OTHER half (out-of-sample).

    half_theta(g)          THETA of a subset of one session's library movements
    real_half(tr, minutes) the six task measures of a subset of one session's trials
    halves(n_jobs)         per session x half: THETA5, simulated measures (3 streams), real measures. Cached.

Real trials: day-1 trial tables of timings/first_session_timings.trials (times, RT, elongation, outcome) and
perseveration_and_bias/luck/first_session.first_trials (stimulus side, choice), first session only (session == eid).
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', RL / 'learning_overview', RL / 'wheel_segmentation', RL / 'timings',
           RL / 'perseveration_and_bias' / 'luck', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import movement_sampler as ms        # noqa: E402

MEASURES = ['trials_per_min', 'rewards_per_min', 'response_time', 'frac_elongated', 'accuracy', 'choice_bias', 'frac_nogo']
EXT_S = 0.2


def half_theta(g):
    """THETA (movement_sampler definitions) of a subset of one session's library movements (sorted by onset)."""
    g = g.sort_values('onset')
    gaps = (g.onset.to_numpy()[1:] - (g.onset + g.duration).to_numpy()[:-1])
    gaps = gaps[gaps > 0]
    minutes = (g.onset.max() + g.duration.iloc[-1] - g.onset.min()) / 60
    return dict(n_moves=len(g), minutes=minutes, log_rate=np.log10(len(g) / minutes), gap_mu=np.log10(gaps).mean(),
                gap_sd=np.log10(gaps).std(), **ms.pause_mixture(gaps), speed=g.log_mean_speed.mean(),
                length=g.log_duration.mean(), monotonic=g.mono.mean(), p_dir=(g.direction > 0).mean(),
                dir_bias=abs((g.direction > 0).mean() - .5))


def real_half(tr, minutes):
    """Task measures of a subset of trials (rows of the merged day-1 trial table), as in the R1 comparison."""
    nz = (tr.contrast > 0) & (tr.chose != 0)
    return dict(trials_per_min=len(tr) / minutes, rewards_per_min=tr.correct.sum() / minutes,
                response_time=tr.resp.median(), frac_elongated=(tr.elong > EXT_S).mean(), accuracy=tr.correct.mean(),
                choice_bias=abs((tr.chose[nz] == 1).mean() - (tr.side[nz] == 1).mean()) if nz.sum() else np.nan,
                frac_nogo=tr.nogo.mean())


def _trials():
    import first_session_timings as ft
    import first_session as fs
    A, B = ft.trials(), fs.first_trials()
    A, B = A[A.day == 1], B[B.day == 1]
    return A.merge(B[['subject', 'trial', 'side', 'chose']], on=['subject', 'trial'], validate='1:1')


def _one(eid, g, tr, seeds):
    import warnings
    warnings.filterwarnings('ignore')
    import task_sim as tsim
    g = g.sort_values('onset')
    t0, t1 = g.onset.min(), g.onset.max() + g.duration.iloc[-1]
    mid = (t0 + t1) / 2
    rows = []
    for h, (a, b) in (('A', (t0, mid)), ('B', (mid, t1))):
        gh = g[(g.onset >= a) & (g.onset < b)]
        th_h = tr[(tr.start >= a) & (tr.start < b)]
        if len(gh) < 20 or len(th_h) < 10:
            return []
        th = half_theta(gh)
        minutes = (b - a) / 60
        sim = tsim.run_theta(ms.theta5({k: th[k] for k in ms.THETA5}), seeds, float(minutes))
        rows.append(dict(eid=eid, half=h, minutes=minutes, **{f'theta_{k}': th[k] for k in ms.THETA5},
                         **{f'sim_{k}': sim.get(k, np.nan) for k in MEASURES},
                         **{f'real_{k}': v for k, v in real_half(th_h, minutes).items()}))
    return rows


def halves(n_jobs=12, seeds=range(3), overwrite=False):
    f = ms.OUT / 'split_half.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    L, _ = ms.library()
    Th = ms.session_theta()
    T = _trials()
    T = T[T.session.isin(Th.eid)]
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(e, L[L.eid == e], T[T.session == e], seeds) for e in Th.eid)
    out = pd.DataFrame([r for rr in res for r in rr])
    out.to_parquet(f)
    return out

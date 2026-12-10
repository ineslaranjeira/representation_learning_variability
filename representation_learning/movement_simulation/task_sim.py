"""
The IBL training task run on an open-loop movement stream (representation_learning/movement_simulation/; analysis in
2_task_reward_rate.ipynb). The stream does not react to the task: it is a mouse that moves with given statistics
whatever happens. Rules (trainingChoiceWorld), with the constants measured on the day-1 sessions (task_constants()):

    trial start -> quiescence: the stimulus appears once the wheel has been still for the quiescence period q (drawn
                   from the real day-1 periods, 0.4-0.7 s); a movement restarts the wait (here: a detected movement
                   overlapping the window, i.e. motion of >= 0.049 rad in 200 ms; smaller motion does not reset)
    stimulus    -> response: the first time the wheel is RESPONSE_RAD (0.141 rad, measured) away from its position at
                   stimulus onset, within 60 s; the sign is the choice. Stimulus side random (50 / 50); the open-loop
                   agent's choice is independent of it, so ~50 % correct. No crossing in 60 s = no-go (error).
                   Repeat-on-error: after an error (incl. no-go) the next stimulus is on the same side (training rule,
                   day-1 contrasts are all >= 50 %), so an agent with a direction bias falls below 50 % correct
    feedback    -> next trial start after the median measured delay (correct / error / no-go)

    task_constants()     measured on day-1 sessions; cached
    run_task(M, t, pos)  -> one row per trial: start, stimulus, response, choice, correct, nogo, wait (start->stimulus),
                            elongation (wait - q), response_time
    summarise(trials, minutes)  rewards / min, trials / min, accuracy, no-go fraction, median response time, median
                            elongation, fraction of elongated trials (> 0.2 s)
"""
import numpy as np
import pandas as pd
import movement_sampler as ms

RESPONSE_WINDOW = 60.


def task_constants(overwrite=False):
    import json
    import wheel_states_stages as ws
    f = ms.OUT / 'task_constants.json'
    if f.exists() and not overwrite:
        return json.load(open(f))
    if ms.SUFFIX and (ms.OUT_8 / 'task_constants.json').exists():      # task-level: the same for every detector version
        return json.load(open(ms.OUT_8 / 'task_constants.json'))
    Th = ms.session_theta()
    q, disp, post = [], [], []
    for r in Th.itertuples():
        d = ws._dm_path(r.mouse, r.eid)
        if d is None:
            continue
        tr = pd.read_parquet(d / f'trials_{r.eid}_{r.mouse}')
        qc = 'quiescencePeriod' if 'quiescencePeriod' in tr else ('quiescence' if 'quiescence' in tr else None)
        if qc:
            q.append(tr[qc].dropna().to_numpy())
        post.append(pd.DataFrame(dict(ok=tr.feedbackType > 0, nogo=tr.choice == 0, dt=tr.intervals_0.shift(-1) - tr.feedback_times)))
        fdm = d / f'design_matrix_{r.eid}_{r.mouse}'
        if fdm.exists():
            dm = pd.read_parquet(fdm, columns=['times', 'position']).dropna()
            st = tr.stimOn_times.fillna(tr.goCue_times).to_numpy(); rt = tr.response_times.to_numpy()
            ok = np.isfinite(st) & np.isfinite(rt) & (tr.choice.to_numpy() != 0)
            disp.append(np.abs(np.interp(rt[ok], dm.times, dm.position) - np.interp(st[ok], dm.times, dm.position)))
    P = pd.concat(post)
    C = dict(response_rad=float(np.median(np.concatenate(disp))), quiescence=np.round(np.concatenate(q), 3).tolist(),
             post_correct=float(P[P.ok].dt.median()), post_error=float(P[~P.ok & ~P.nogo].dt.median()),
             post_nogo=float(P[P.nogo].dt.median()))
    json.dump(C, open(f, 'w'))
    return C


def run_task(M, t, pos, C, rng):
    on, off = M.sim_onset.to_numpy(), M.sim_offset.to_numpy()
    fs = 1 / (t[1] - t[0]); T_end = t[-1]
    qs = np.asarray(C['quiescence']); thr = C['response_rad']
    rows = []; ts = 0.; prev_side = 1
    while True:
        q = rng.choice(qs)
        s = ts
        while True:                                     # first still window of length q after s
            j = np.searchsorted(off, s, side='right')     # movements ending after s
            if j < len(on) and on[j] < s + q:
                s = off[j]
            else:
                break
        stim = s + q
        if stim + RESPONSE_WINDOW > T_end:
            break
        i0 = int(round(stim * fs)); i1 = int(round((stim + RESPONSE_WINDOW) * fs))
        dp = pos[i0:i1] - pos[i0]
        k = np.flatnonzero(np.abs(dp) >= thr)
        side = prev_side if (rows and not rows[-1]['correct']) else rng.choice([-1, 1])
        prev_side = side
        if len(k):
            resp = stim + k[0] / fs; choice = int(np.sign(dp[k[0]])); nogo = False; correct = choice == side
        else:
            resp = stim + RESPONSE_WINDOW; choice = 0; nogo = True; correct = False
        rows.append(dict(start=ts, stimulus=stim, response=resp, choice=choice, side=side, correct=correct, nogo=nogo,
                         wait=stim - ts, quiescence=q, elongation=stim - ts - q, response_time=resp - stim))
        ts = resp + (C['post_nogo'] if nogo else C['post_correct'] if correct else C['post_error'])
    return pd.DataFrame(rows)


def summarise(tr, minutes):
    if not len(tr):
        return dict(rewards_per_min=0., trials_per_min=0.)
    return dict(rewards_per_min=tr.correct.sum() / minutes, trials_per_min=len(tr) / minutes, accuracy=tr.correct.mean(),
                frac_nogo=tr.nogo.mean(), response_time=tr.response_time.median(), elongation=tr.elongation.median(),
                frac_elongated=(tr.elongation > .2).mean(), wait=tr.wait.median(), wait_mean=tr.wait.mean(),
                choice_bias=abs((tr.choice[~tr.nogo] > 0).mean() - (tr.side[~tr.nogo] > 0).mean()) if (~tr.nogo).any() else np.nan,
                response_time_mean=tr.response_time.mean())


def simulate_session(theta, minutes=45., seed=0, L=None, S=None, C=None, w=None):
    rng = np.random.default_rng(seed)
    M, t, v, pos = ms.simulate(theta, minutes=minutes, seed=seed, L=L, S=S, w=w)
    tr = run_task(M, t, pos, C or task_constants(), rng)
    return tr, summarise(tr, minutes)


_CACHE = {}


def run_theta(theta, seeds=range(20), minutes=45.):
    """Mean of summarise() over streams (one per seed) for THETA; library and constants loaded once per process."""
    if 'L' not in _CACHE:
        _CACHE['L'], _CACHE['S'] = ms.library(); _CACHE['C'] = task_constants()
    L, S, C = _CACHE['L'], _CACHE['S'], _CACHE['C']
    w = ms.tilt(theta, L)
    out = [simulate_session(theta, minutes=minutes, seed=s, L=L, S=S, C=C, w=w)[1] for s in seeds]
    return pd.DataFrame(out).mean().to_dict()


def axis_sweep(Th, xs, seeds=range(5), minutes=45.):
    """The summarise() metrics along each axis with the axis fits recomputed on Th (a bootstrap resample or a permuted
    copy): {axis: [dict of metrics at each x in xs[axis]]}. Same seeds everywhere (common random numbers)."""
    fits = ms.axis_fits(Th)
    return {ax: [run_theta(ms.theta5_along(ax, x, Th, fits), seeds, minutes) for x in xv] for ax, xv in xs.items()}

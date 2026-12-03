"""
Licking around errors of different types vs correct trials (representation_learning/perseveration_and_bias/).

Video sessions of raw_signals (Lightning Pose lick detection): 'Early' = first training session, 'Late' = last
training session, 'Pre-rec', 'Proficient' (biased-block recording sessions).

Error types (as error_types.py, plus a block term for biased sessions). Per session a logistic choice model:
    logit P(right) = b0 + per-contrast stimulus weights + w_win * prev_win + w_lose * prev_lose [+ w_prior * block]
    block = +1 in right blocks (probabilityLeft < .5), -1 in left blocks, 0 otherwise (only in biased sessions:
            probabilityLeft 0.2 / 0.8 on most trials)
On every trial the model's error probability is split (Shapley over the non-stimulus terms) into
    chance         error probability of the stimulus-only model (guessing left over by weak stimulus use)
    bias           what the side bias adds
    perseveration  what choice history adds
    prior          what the block prior adds (biased sessions only)
negative parts set to 0, shares normalised to 1 (responsibilities r_*).

Licking per trial (licks / s; counts of the design matrix's lick column, NaN frames excluded from the time base):
    psth_fb    100 ms bins from -1 to +4 s around feedback
    psth_stim  100 ms bins from -1 to +2 s around stimulus onset (go cue when stimOn is missing)
    pre_fb     [-0.5, 0) s before feedback (anticipatory)
    post_fb    [0, 2) s after feedback (consumption on correct trials; on errors: licking although no water comes)
    pre_stim   [-0.5, 0) s before the stimulus

    session_trials(stage, mouse, eid)  -> per-trial table (types, responsibilities, lick measures) + PSTH arrays
    build(stage)                       -> all sessions of a stage, cached in OUT/error_licking_<stage>.pkl
"""
import sys
import pathlib
import pickle
from itertools import combinations
from math import factorial
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', RL / 'raw_signals', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402

OUT = co.OUT / 'perseveration_and_bias'
STAGES = ('Early', 'Late', 'Pre-rec', 'Proficient')
FB_EDGES = np.round(np.arange(-1, 4.0001, .1), 3)
STIM_EDGES = np.round(np.arange(-1, 2.0001, .1), 3)
PARTS = ('bias', 'perseveration', 'prior')


def _rates(t, lick, ok, starts, edges):
    """Lick rate (licks / s) per trial x bin; bins edges[i]..edges[i+1] relative to each start. Frames with a NaN
    lick value do not count toward the time base; bins with < 50 % valid time are NaN."""
    dt = np.nanmedian(np.diff(t))
    cs = np.r_[0, np.cumsum(np.where(ok, lick, 0.))]
    cv = np.r_[0, np.cumsum(ok.astype(float))]
    E = starts[:, None] + edges[None, :]
    idx = np.searchsorted(t, E)
    n = np.diff(cs[idx], axis=1)
    v = np.diff(cv[idx], axis=1)
    full = np.diff(edges)[None, :] / dt
    with np.errstate(invalid='ignore', divide='ignore'):
        r = n / (v * dt)
    r[(v < .5 * full) | ~np.isfinite(starts)[:, None]] = np.nan
    return r


def _responsibilities(push_stim, pushes):
    """Shapley split of the error probability over the non-stimulus pushes (dict name -> array, logit units toward
    the wrong side); chance = stimulus-only error probability."""
    sig = lambda z: 1 / (1 + np.exp(-z))
    names = [k for k in pushes]
    P = {frozenset(c): sig(push_stim + sum((pushes[k] for k in c), 0.)) for r in range(len(names) + 1)
         for c in combinations(names, r)}
    n = len(names)
    out = {'chance': P[frozenset()]}
    for k in names:
        others = [o for o in names if o != k]
        phi = 0.
        for r in range(n):
            for c in combinations(others, r):
                wgt = factorial(r) * factorial(n - r - 1) / factorial(n)
                phi = phi + wgt * (P[frozenset(c) | {k}] - P[frozenset(c)])
        out[k] = phi
    R = pd.DataFrame(out).clip(lower=0)
    return R.div(R.sum(1), axis=0)


def session_trials(stage, mouse, eid):
    import raw_signals as rs
    from sklearn.linear_model import LogisticRegression
    t, X, tr = rs.load(stage, mouse, eid)
    tr = tr.reset_index(drop=True)
    lick = X.lick.to_numpy(float)
    ok = np.isfinite(lick)
    if ok.mean() < .5:
        return None
    t = np.asarray(t, float)
    stim = tr.stimOn_times.fillna(tr.goCue_times).to_numpy(float)
    fb = tr.feedback_times.to_numpy(float)
    psth_fb = _rates(t, lick, ok, fb, FB_EDGES)
    psth_stim = _rates(t, lick, ok, stim, STIM_EDGES)
    w = lambda a, b, s: _rates(t, lick, ok, s, np.array([a, b]))[:, 0]
    pre_fb, post_fb, pre_stim = w(-.5, 0, fb), w(0, 2, fb), w(-.5, 0, stim)

    # choice model on trials with a choice
    cl = np.nan_to_num(tr.contrastLeft.to_numpy(float)); cr = np.nan_to_num(tr.contrastRight.to_numpy(float))
    sg = np.round(cr - cl, 4)
    right = np.where(tr.choice == 0, np.nan, (tr.choice == -1).astype(float))     # raw IBL: choice -1 = right
    pl = tr.probabilityLeft.to_numpy(float)
    # biased blocks = probabilityLeft 0.2 / 0.8 on most trials (training sessions also log odd values: iblrig stores
    # the debiasing draw probability there)
    has_blocks = np.isin(np.round(pl, 2), [.2, .8]).mean() > .5
    block = np.where(pl < .45, 1., np.where(pl > .55, -1., 0.)) if has_blocks else np.zeros(len(tr))
    chosen = np.isfinite(right)
    idx = np.where(chosen)[0]
    if len(idx) < 100:
        return None
    ch = right[idx]
    prev = np.r_[np.nan, ch[:-1]]
    prew = np.r_[False, (tr.feedbackType.to_numpy() > 0)[idx][:-1]]
    pr = np.where(prev == 1, 1., -1.)
    lev = np.abs(sg[idx]); side = np.sign(sg[idx])
    levels = sorted(set(lev[lev > 0]))
    S = np.column_stack([np.where(lev == l, side, 0.) for l in levels])
    H = np.column_stack([np.where(prew, pr, 0.), np.where(~prew, pr, 0.)])
    B = block[idx][:, None]
    Xd = np.column_stack([S, H] + ([B] if has_blocks else []))
    good = ~np.isnan(prev)
    if good.sum() < 80 or len(np.unique(ch[good])) < 2:
        return None
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xd[good], ch[good])
    wt = lr.coef_[0]; b0 = lr.intercept_[0]
    nS = len(levels)
    wrong = np.where(sg[idx] > 0, -1., 1.)
    pushes = {'bias': np.full(len(idx), b0) * wrong, 'perseveration': (H @ wt[nS:nS + 2]) * wrong}
    if has_blocks:
        pushes['prior'] = (B[:, 0] * wt[-1]) * wrong
    R = _responsibilities((S @ wt[:nS]) * wrong, pushes)
    R.columns = ['r_' + c for c in R.columns]
    for p in PARTS:
        if 'r_' + p not in R:
            R['r_' + p] = 0.
    keep = good & (lev > 0)
    ii = idx[keep]
    rt = (tr.firstMovement_times.to_numpy(float) - stim)[ii]
    D = pd.DataFrame(dict(stage=stage, subject=mouse, eid=eid, trial=ii, contrast=lev[keep],
                          correct=(tr.feedbackType.to_numpy() > 0)[ii], prev_correct=prew[keep],
                          repeat=(ch == prev)[keep], block=block[ii], has_blocks=has_blocks,
                          pre_fb=pre_fb[ii], post_fb=post_fb[ii], pre_stim=pre_stim[ii],
                          rt=np.where((rt > 0) & (rt < 60), rt, np.nan),
                          session_lick_rate=np.nansum(lick) / (ok.sum() * np.nanmedian(np.diff(t)))))
    D = pd.concat([D, R[keep].reset_index(drop=True)], axis=1)
    return D, psth_fb[ii].astype(np.float32), psth_stim[ii].astype(np.float32)


def _one(stage, m, e):
    import warnings
    warnings.filterwarnings('ignore')
    try:
        return session_trials(stage, m, e)
    except Exception as ex:                      # noqa: BLE001
        return f'{m} {e}: {type(ex).__name__}: {ex}'


def build(stage, overwrite=False, n_jobs=6):
    """-> (trial table, psth_fb array trials x bins, psth_stim array) for every session of a stage."""
    f = OUT / f'error_licking_{stage}.pkl'
    if f.exists() and not overwrite:
        with open(f, 'rb') as fh:
            return pickle.load(fh)
    import raw_signals as rs
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(stage, m, e) for m, e in rs.sessions(stage))
    fails = [r for r in res if isinstance(r, str)]
    res = [r for r in res if isinstance(r, tuple)]
    D = pd.concat([r[0] for r in res], ignore_index=True)
    out = (D, np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res]), fails)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(f, 'wb') as fh:
        pickle.dump(out, fh)
    return out

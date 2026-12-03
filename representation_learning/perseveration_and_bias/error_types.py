"""
Error types, trial by trial, and their reaction times (representation_learning/perseveration_and_bias/).

Per training session the same choice model as bias.py (symmetric per-contrast stimulus weights, intercept b0 = side
bias, history weights after a reward / after an error), fitted on that session. For every trial (a choice was made, the
stimulus was not at 0 %), the logit pushes TOWARD the wrong side (wrong = +1 if the wrong side is right, -1 if left):

    push_stim     = stimulus term * wrong      (negative: the stimulus pulls toward the correct side)
    push_bias     = b0 * wrong
    push_history  = (w_win * prev_win + w_lose * prev_lose) * wrong

responsibilities(): the model's error probability on that trial split (Shapley over bias and history) into
    chance         the error probability of the stimulus-only model — what is left of guessing given how weakly the
                   stimulus is used (stimulus-ignorant errors; at hard contrasts also perceptual misses, so easy and
                   hard contrasts are kept apart)
    bias           what the side bias adds
    perseveration  what choice history adds
classify(): each error is assigned to its largest share.

Also kept: whether the choice repeats the previous one (repeat), whether the previous trial was rewarded
(prev_correct; post-error slowing is a confound for history-driven errors), contrast, easy (>= 50 %), and correct trials as the
reference (type 'correct'). RT = first movement - stimulus onset (go cue when stimOn is missing), 0-60 s; resp = response
time (choice registered). Window as the rest of the cohort analyses: learners up to their trained date, non-learners
their first 40 training dates, promoted near-learners all training dates; not-naive mice excluded.

    trials()   every trial of that window with type, rt, resp, contrast, day, pos_w (0 = day 1, 1 = end of window)
Cache: data/training/learning_cohort/perseveration_and_bias/error_type_trials.pqt
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402
import learning_measures as lm       # noqa: E402
import learning_curves as lc         # noqa: E402

OUT = co.OUT / 'perseveration_and_bias'
MARGIN = None
TYPES = ['correct', 'chance', 'bias', 'perseveration']


def _session(x):
    from sklearn.linear_model import LogisticRegression
    x = x[x.right.notna()].reset_index(drop=True)          # no-go trials have no RT and no choice: dropped
    if len(x) < 100:
        return None
    ch = x.right.to_numpy()
    prev = np.r_[np.nan, ch[:-1]]
    prew = np.r_[False, (x.feedbackType.to_numpy() > 0)[:-1]]
    pr = np.where(prev == 1, 1., -1.)
    sg = x.signed.to_numpy(); lev = np.round(np.abs(sg), 4); side = np.sign(sg)
    levels = sorted(set(lev[lev > 0]))
    S = np.column_stack([np.where(lev == l, side, 0.) for l in levels])
    H = np.column_stack([np.where(prew, pr, 0.), np.where(~prew, pr, 0.)])
    ok = ~np.isnan(prev)
    if ok.sum() < 80 or len(np.unique(ch[ok])) < 2:
        return None
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([S, H])[ok], ch[ok])
    w = lr.coef_[0]; b0 = lr.intercept_[0]
    x = x[ok].reset_index(drop=True)
    H, sg, lev, ch, prev = H[ok], sg[ok], lev[ok], ch[ok], prev[ok]
    wrong = np.where(sg > 0, -1., 1.)                        # the wrong side (+1 right / -1 left)
    stim = (x.stimOn_times.fillna(x.goCue_times)).to_numpy(float)
    rt = x.firstMovement_times.to_numpy(float) - stim
    resp = x.response_times.to_numpy(float) - stim
    return pd.DataFrame(dict(
        session=x.session.astype(str).to_numpy(), date=x.date.to_numpy(), contrast=lev.astype(np.float32),
        correct=(x.feedbackType > 0).to_numpy(), repeat=(ch == prev), prev_correct=prew[ok],
        push_bias=(b0 * wrong).astype(np.float32), push_history=((H @ w[-2:]) * wrong).astype(np.float32),
        push_stim=((S[ok] @ w[:len(levels)]) * wrong).astype(np.float32),
        rt=np.where((rt > 0) & (rt < 60), rt, np.nan).astype(np.float32),
        resp=np.where((resp > 0) & (resp < 60), resp, np.nan).astype(np.float32)))[lev > 0]


def responsibilities(D):
    """Trial-level Shapley split of the model's error probability on each trial into chance (the error probability
    of the stimulus-only model: guessing left over by the stimulus weights), bias and history:
        p0 = P(wrong | stimulus only), pb = + bias, ph = + history, pf = full model
        bias = ((pb - p0) + (pf - ph)) / 2, history = ((ph - p0) + (pf - pb)) / 2, chance = p0;  sum = pf
    Negative parts (a push toward the correct side) are set to 0; the rest is normalised to shares summing to 1."""
    sig = lambda z: 1 / (1 + np.exp(-z))
    s, b, h = (D[c].to_numpy(float) for c in ('push_stim', 'push_bias', 'push_history'))
    p0, pb, ph, pf = sig(s), sig(s + b), sig(s + h), sig(s + b + h)
    R = np.column_stack([p0, ((pb - p0) + (pf - ph)) / 2, ((ph - p0) + (pf - pb)) / 2]).clip(min=0)
    R = R / R.sum(1, keepdims=True)
    return pd.DataFrame(R, index=D.index, columns=['r_chance', 'r_bias', 'r_perseveration'])


def classify(D, margin=MARGIN):
    """Each error goes to its largest share (responsibilities); correct trials -> 'correct'."""
    R = responsibilities(D)
    t = np.array(['chance', 'bias', 'perseveration'])[R.to_numpy().argmax(1)]
    return pd.Series(np.where(D.correct, 'correct', t), index=D.index)


def _one(m, last_date):
    import warnings
    warnings.filterwarnings('ignore')
    T = lm._trials(m)
    if T is None:
        return None
    T = T[(T.protocol == 'training') & (T.date <= last_date)]
    parts = [r for _, x in T.groupby('session', sort=False) if (r := _session(x)) is not None]
    if not parts:
        return None
    D = pd.concat(parts, ignore_index=True)
    D.insert(0, 'subject', m)
    return D


def trials(overwrite=False, n_jobs=8):
    f = OUT / 'error_type_trials.pqt'
    if f.exists() and not overwrite:
        D = pd.read_parquet(f)
        D['type'] = classify(D)
        return D
    from joblib import Parallel, delayed
    M = lm._mice()
    Dt = lc.day_table()
    Dt = Dt[Dt.subject.isin(M.index)]
    # last date of the window: trained date (learners), 40th training date (non-learners), last date otherwise
    d40 = Dt[Dt.day == 40].set_index('subject').date
    lastd = Dt.groupby('subject').date.max()
    last = pd.Series({m: (M.trained_date[m] if M.group[m] == 'learner' else
                          d40.get(m, lastd.get(m)) if M.group[m] == 'nonlearner' else lastd.get(m))
                      for m in M.index}).dropna()
    last = last.astype(str).str[:10]
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(m, last[m]) for m in last.index)
    D = pd.concat([r for r in res if r is not None], ignore_index=True)
    day = Dt.set_index(['subject', 'date'])[['day']]
    D = D.join(day, on=['subject', 'date'])
    end = D.groupby('subject').day.transform('max')
    D['pos_w'] = ((D.day - 1) / (end - 1).clip(lower=1)).astype(np.float32)
    D.to_parquet(f)
    D['type'] = classify(D)
    return D

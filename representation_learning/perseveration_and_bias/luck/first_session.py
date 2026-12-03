"""
First training sessions, trial by trial: within-session learning and early "luck" (representation_learning/perseveration_and_bias/luck/).

    first_trials()     every trial of training dates 1-3 (same-day sessions kept in order), one row per trial:
                       side (+1 = stimulus on the right, -1 = left), contrast, chose (+1 right, -1 left, 0 no-go),
                       correct, rt, trial (order within the date), prev_ok (the previous trial is in the same session),
                       protocol, kind (how the task drew this trial's side; see below)
    side_rule_table()  checks of the side rule on the data
    luck_table()       per mouse, day 1: luck on FRESH draws only + experienced reward, behaviour after the luck window,
                       day-2 metrics, learning speed
    bin_curves()       per mouse x 50-trial bin: accuracy, sensitivity, |bias|, no-go, RT (within-session learning)
    local_luck()       within-session: luck over the past 20 trials -> behaviour over the next 20

How trainingChoiceWorld picks the stimulus side (iblrig 6.x trial_params.py, confirmed on these data):
    'repeat'  the previous trial was an error (incl. no-go) at contrast >= 50 %: the contrast is repeated and the side is
              drawn AGAINST the mouse's recent choices (gauss(fraction of right responses in the last 10, 0.5) < .5 ->
              left). P(same side as before) = .65.
    'stale'   the previous trial was a CORRECT repeat trial: the side is drawn with the anti-bias probability left over
              from that repeat trial (iblrig stores it and reuses it once). corr(side, past-10 choices) = -.48.
    'fresh'   everything else after a correct trial: a fair coin (P same side = .50, corr with past choices = .00).
    'first'   first trial of a session (no previous trial).
Only ~22 % of day-1 trials are fresh: most of what a day-1 mouse sees is shaped by its own choices. Luck is therefore
measured on fresh draws only.

    luck_bias   fraction of fresh draws in the window on the mouse's preferred side (the side it chose more often in the
                first K_PREF trials, before the window). A biased mouse is paid for free when this is high.
    luck_stay   fraction of fresh draws in the window on the same side as the previous trial: how often win-stay (repeat
                a rewarded choice) happened to pay.
Both also as z-scores against the binomial null (0.5, n fresh draws).

Raw IBL choice convention: choice -1 = reported a RIGHT stimulus (check_conventions() = 1.0 on correct trials).
Cache: data/training/learning_cohort/first_session/.
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parents[1]
for _d in (RL / 'learning_cohort', RL / 'learning_overview', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402
import learning_curves as lc         # noqa: E402

OUT = co.OUT / 'first_session'
N_DAYS = 3
K_PREF = 30            # trials used to define the preferred side (not part of the luck window)
WINDOW = (30, 130)     # luck window: trials K_PREF .. 130 of day 1 (0-based, half-open)
REPEAT_MIN_CONTRAST = .5


def _trials_one(m):
    import warnings
    warnings.filterwarnings('ignore')
    T = co.subject_trials(m)
    if T is None:
        return None
    T = T[T.task_protocol.map(co._protocol) == 'training'].copy()
    if not len(T):
        return None
    st = pd.to_datetime(T.session_start_time, format='ISO8601')
    T['date'] = st.dt.strftime('%Y-%m-%d')
    T['_st'] = st
    T['_i'] = np.arange(len(T))
    T = T.sort_values(['_st', '_i'])
    dates = sorted(T.date.unique())[:N_DAYS]
    T = T[T.date.isin(dates)].copy()
    T['day'] = T.date.map({d: i + 1 for i, d in enumerate(dates)})
    side = np.where(T.contrastRight.notna(), 1, np.where(T.contrastLeft.notna(), -1, 0))
    contrast = T.contrastRight.fillna(T.contrastLeft).to_numpy(float)
    ch = T.choice.to_numpy(float)
    chose = np.where(ch == -1, 1, np.where(ch == 1, -1, 0))        # raw IBL: choice -1 = reported right
    rt = (T.firstMovement_times - T.stimOn_times.fillna(T.goCue_times)).to_numpy(float)
    sess = T.session.astype(str).to_numpy()
    prev_ok = np.r_[False, sess[1:] == sess[:-1]]
    D = pd.DataFrame(dict(subject=m, date=T.date.to_numpy(), day=T.day.to_numpy(), session=sess,
                          side=side, contrast=contrast, chose=chose, correct=(T.feedbackType > 0).to_numpy(),
                          rt=np.where((rt > 0) & (rt < 60), rt, np.nan), prev_ok=prev_ok,
                          protocol=T.task_protocol.astype(str).to_numpy()))
    D['trial'] = D.groupby('day').cumcount()
    return _add_kind(D)


def _add_kind(D):
    """kind of every trial: first / repeat / stale / fresh (see module docstring)."""
    g = D.groupby(['day', 'session'], sort=False)
    pc = g.correct.shift(1)
    pk = g.contrast.shift(1)
    rep = (pc == False) & (pk >= REPEAT_MIN_CONTRAST)               # noqa: E712
    prev_rep = rep.groupby([D.day, D.session], sort=False).shift(1).fillna(False).astype(bool)
    D['kind'] = np.where(pc.isna(), 'first', np.where(rep, 'repeat',
                         np.where(pc == True, np.where(prev_rep, 'stale', 'fresh'), 'fresh')))   # noqa: E712
    return D


def first_trials(overwrite=False, n_jobs=12):
    f = OUT / 'trials_days1to3.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    M = co.mouse_table()
    M = M[M.use_descriptive & ~M.flag_not_naive]
    res = Parallel(n_jobs=n_jobs)(delayed(_trials_one)(m) for m in M.index)
    T = pd.concat([r for r in res if r is not None], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_parquet(f)
    return T


def check_conventions(T):
    """On correct trials the reported side must equal the stimulus side."""
    c = T[T.correct & (T.side != 0)]
    return (c.chose == c.side).mean()


def side_rule_table(T, day=1):
    """Per trial kind: share of trials, P(same side as the previous trial), correlation of the side with the mouse's
    mean choice over the previous 10 trials (negative = drawn against the mouse's bias)."""
    d = T[T.day == day].copy()
    g = d.groupby(['subject', 'day', 'session'], sort=False)
    d['prev_side'] = g.side.shift(1)
    d['past10'] = g.chose.transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    rows = []
    for k, x in d.groupby('kind'):
        y = x[(x.side != 0) & x.prev_side.notna() & x.past10.notna()]
        rows.append(dict(kind=k, share=len(x) / len(d), n=len(x),
                         p_same_side=(y.side == y.prev_side).mean() if len(y) else np.nan,
                         corr_past10_choices=np.corrcoef(y.side, y.past10)[0, 1] if len(y) > 2 else np.nan))
    return pd.DataFrame(rows).set_index('kind').round(3)


def _past_responses(d):
    """Fraction of right / left responses among the previous 10 trials of the session (no-go counts as neither),
    the quantity iblrig's debiasing draw is based on."""
    g = d.groupby(['subject', 'day', 'session'], sort=False).chose
    rr = g.transform(lambda s: (s.shift(1) == 1).astype(float).rolling(10, min_periods=1).sum() / 10)
    rl = g.transform(lambda s: (s.shift(1) == -1).astype(float).rolling(10, min_periods=1).sum() / 10)
    return rr, rl


def side_model(T, day=1):
    """Expected P(stimulus on the right) of every trial under the task's side rule: 0.5 for fresh / first trials;
    for repeat and stale trials a logistic regression on the fraction of right and left responses in the previous 10
    trials, fitted on all mice pooled (the rule differs slightly between iblrig versions, so it is estimated rather
    than coded). Returns a Series aligned with T (NaN outside `day`)."""
    from sklearn.linear_model import LogisticRegression
    d = T[T.day == day].copy()
    rr, rl = _past_responses(d)
    d['rr'], d['rl'] = rr, rl
    p = pd.Series(.5, index=d.index)
    for k in ('repeat', 'stale'):
        x = d[(d.kind == k) & (d.side != 0)]
        lr = LogisticRegression(C=1e6).fit(x[['rr', 'rl']], x.side == 1)
        sel = d.kind == k
        p[sel] = lr.predict_proba(d.loc[sel, ['rr', 'rl']])[:, 1]
    return p.reindex(T.index)


def _sens_bias(d):
    """Stimulus sensitivity (P correct | right stim + P correct | left stim - 1; bias-free) and signed bias
    (P chose right - 0.5 on trials with a choice) of a set of trials."""
    d = d[d.chose != 0]
    pr = d[d.side == 1].correct.mean()
    pl = d[d.side == -1].correct.mean()
    return pr + pl - 1, (d.chose == 1).mean() - .5


def _pref_side(first):
    fc = first[first.chose != 0]
    return np.sign((fc.chose == 1).mean() - .5) if len(fc) else 0


def luck_table(T, k_pref=K_PREF, window=WINDOW):
    """luck_bias / luck_stay on fresh draws (see module docstring), plus luck_all: over ALL trials of the window,
    (number of stimuli on the preferred side) - (number expected under the side rule, side_model), per trial and as a
    z-score (sum of residuals / sqrt(sum p(1-p))). The residual is the random part of the task's draws, also on repeat
    and stale trials, so it uses ~5x more trials than the fresh-only measures."""
    rows = []
    a, b = window
    T = T.assign(p_right=side_model(T))
    for m, d in T[T.day == 1].groupby('subject'):
        d = d.reset_index(drop=True)
        row = dict(subject=m, n_trials_d1=len(d))
        if len(d) < b:
            rows.append(row); continue
        first = d.iloc[:k_pref]
        pref = _pref_side(first)
        if pref == 0:                       # no preference in the first trials: undefined, skip
            rows.append(row); continue
        w = d.iloc[a:b]
        prev_side = d.side.shift(1).iloc[a:b]
        fresh = ((w.kind == 'fresh') & (w.side != 0) & (prev_side != 0)).to_numpy()
        wf = w[fresh]
        n = len(wf)
        lb = (wf.side == pref).mean() if n else np.nan
        ls = (wf.side.to_numpy() == prev_side[fresh].to_numpy()).mean() if n else np.nan
        wa = w[w.side != 0]
        p_pref = np.where(pref == 1, wa.p_right, 1 - wa.p_right)
        res = (wa.side == pref).to_numpy(float) - p_pref
        after = d.iloc[b:]
        s0, b0 = _sens_bias(first)
        s1, b1 = _sens_bias(after) if len(after) >= 30 else (np.nan, np.nan)
        sw, bw = _sens_bias(w)
        row.update(pref=pref, bias_first=b0 * pref, sens_first=s0, acc_first=first.correct.mean(),
                   n_fresh=n, luck_bias=lb, luck_stay=ls,
                   luck_bias_z=(lb - .5) / np.sqrt(.25 / n) if n else np.nan,
                   luck_stay_z=(ls - .5) / np.sqrt(.25 / n) if n else np.nan,
                   luck_all=res.mean(), luck_all_z=res.sum() / np.sqrt((p_pref * (1 - p_pref)).sum()),
                   pref_frac_all=(w.side == pref).mean(), frac_fresh=(w.kind == 'fresh').mean(),
                   reward_window=w.correct.mean(), sens_window=sw, bias_window=bw * pref,
                   acc_after=after.correct.mean() if len(after) >= 30 else np.nan,
                   sens_after=s1, bias_after=b1 * pref, n_after=len(after))
        rows.append(row)
    L = pd.DataFrame(rows).set_index('subject')
    D = lc.day_table()
    d2 = D[D.day == 2].set_index('subject')
    L['acc_d2'] = d2.frac_correct
    L['perf_easy_d2'] = d2.perf_easy
    L['n_trials_d2'] = d2.n_trials
    M = co.mouse_table()
    L = L.join(M[['group', 'days_to_trained', 'lab', 'use_learning_speed']])
    L['speed_q'] = lc.speed_quartiles(M[M.use_descriptive & ~M.flag_not_naive]).reindex(L.index)
    L['speed_group'] = lc.speed_groups(M).reindex(L.index)
    return L


def bin_curves(T, day=1, width=50, max_trial=600):
    """Per mouse x 50-trial bin of a date: accuracy (all, 100 %, 50 %), sensitivity, |bias|, no-go, median RT, and
    the same on fresh trials only (the stimulus sequence there does not depend on the mouse)."""
    d = T[(T.day == day) & (T.trial < max_trial) & (T.side != 0)].copy()
    d['bin'] = d.trial // width
    rows = []
    for (m, b), x in d.groupby(['subject', 'bin']):
        s, bi = _sens_bias(x)
        rows.append(dict(subject=m, bin=b, n=len(x), acc=x.correct.mean(),
                         acc_100=x[x.contrast == 1].correct.mean(), acc_50=x[x.contrast == .5].correct.mean(),
                         acc_fresh=x[x.kind == 'fresh'].correct.mean(),
                         sens=s, abs_bias=abs(bi), nogo=(x.chose == 0).mean(), rt=x.rt.median()))
    B = pd.DataFrame(rows)
    B['trial_mid'] = (B.bin + .5) * width
    return B


def local_luck(T, day=1, w=20, k_pref=K_PREF, min_fresh=4):
    """Within-session, non-overlapping steps of w trials after the first k_pref: luck over the PAST w trials (fresh
    draws on the preferred side; fresh draws that repeated the previous side), behaviour over the NEXT w trials
    (sensitivity, signed bias toward the preferred side, win-stay, accuracy) and the same behaviour over the past w
    trials as the lagged control."""
    rows = []
    for m, d in T[T.day == day].groupby('subject'):
        d = d.reset_index(drop=True)
        if len(d) < k_pref + 3 * w:
            continue
        pref = _pref_side(d.iloc[:k_pref])
        if pref == 0:
            continue
        ps = d.side.shift(1)
        pc = d.correct.shift(1).astype(float).fillna(0).astype(bool)
        fresh = (d.kind == 'fresh') & (d.side != 0) & (ps != 0)
        ws_ok = d.prev_ok & pc & (d.chose != 0) & (d.chose.shift(1) != 0)
        stay = (d.chose == d.chose.shift(1))
        for t in range(k_pref + w, len(d) - w + 1, w):
            past, nxt = slice(t - w, t), slice(t, t + w)
            fp = fresh.iloc[past]
            if fp.sum() < min_fresh:
                continue
            sp, bp = _sens_bias(d.iloc[past])
            sn, bn = _sens_bias(d.iloc[nxt])
            rows.append(dict(subject=m, t=t, n_fresh=int(fp.sum()),
                             luck_bias=(d.side.iloc[past][fp] == pref).mean(),
                             luck_stay=(d.side.iloc[past][fp] == ps.iloc[past][fp]).mean(),
                             reward_past=d.correct.iloc[past].mean(),
                             sens_past=sp, bias_past=bp * pref, sens_next=sn, bias_next=bn * pref,
                             ws_past=stay.iloc[past][ws_ok.iloc[past]].mean(),
                             ws_next=stay.iloc[nxt][ws_ok.iloc[nxt]].mean(),
                             acc_past=d.correct.iloc[past].mean(), acc_next=d.correct.iloc[nxt].mean()))
    return pd.DataFrame(rows)

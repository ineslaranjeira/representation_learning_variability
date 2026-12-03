"""
Per-mouse learning measures from different learning episodes (representation_learning/learning_overview/), for the
convergence analysis (notebook 9). One row per mouse; computed from the trial tables of the learning cohort.

    phases()          phase 1 = training days before the 25 % contrast first appears; phase 2 = days from 25 % to the
                      trained date (notebook 8)
    block_prior()     learning the block structure in biasedChoiceWorld: per biased session, the block bias shift at
                      0 % contrast = P(right | right-block, p(left) = 0.2) - P(right | left-block, p(left) = 0.8), trials
                      after the first 90 (the unbiased opening block); per mouse its first N_BIASED sessions
    gap_recovery()    retention over breaks during training (up to the trained date): for every return after >= 3
                      calendar days without training, the dip of the return day below the mean of the last day before
                      and the day after the return (fraction correct), and the within-session warm-up (first 100 vs
                      the rest of the session) on return days vs ordinary days; plus the weight change over the break
    updating()        trial-to-trial updating, per training session of days 1-10 (>= 150 trials): logistic regression of
                      choice on the current stimulus (one-hot signed contrast), previous choice after a reward and
                      previous choice after an error (each +1 right / -1 left / 0) -> w_win (repeat after reward),
                      w_lose (repeat after error; negative = shift)
Raw IBL convention throughout: choice -1 = reports RIGHT.
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'metadata_covariates', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402
import learning_curves as lc         # noqa: E402

OUT = co.OUT / 'learning_measures'
N_BIASED = 10
GAP_DAYS = 3
UPD_DAYS = 10


def _mice():
    M = pd.read_parquet(co.OUT / 'mouse_table.pqt')
    return M[M.use_descriptive & ~M.flag_not_naive]


def phases():
    use = _mice()
    D = lc.day_table()
    D = D[D.subject.isin(use.index)]
    c25 = D[D.min_contrast <= .25 + 1e-6].groupby('subject').day.min()
    P = pd.DataFrame({'c25': c25}).join(use[['group', 'days_to_trained']])
    P['phase1'] = P.c25 - 1
    P['phase2'] = P.days_to_trained + 1 - P.c25
    return P.loc[P.group == 'learner', ['phase1', 'phase2']]


def _trials(m):
    T = co.subject_trials(m)
    if T is None:
        return None
    T = T.copy()
    T['protocol'] = T.task_protocol.map(co._protocol)
    T['date'] = pd.to_datetime(T.session_start_time).dt.strftime('%Y-%m-%d')
    cl, cr = np.nan_to_num(T.contrastLeft.to_numpy(float)), np.nan_to_num(T.contrastRight.to_numpy(float))
    T['signed'] = np.round(cr - cl, 4)                       # + = stimulus on the right
    T['right'] = np.where(T.choice == 0, np.nan, (T.choice == -1).astype(float))
    return T.sort_values(['session_start_time', 'intervals_0'])


def _block_one(m):
    T = _trials(m)
    if T is None:
        return []
    B = T[T.protocol == 'biased']
    rows = []
    for k, (e, x) in enumerate(B.groupby('session', sort=False)):
        x = x.iloc[90:]
        z = x[(x.signed == 0) & x.right.notna()]
        r = z[z.probabilityLeft.round(1) == .2].right.mean(); l = z[z.probabilityLeft.round(1) == .8].right.mean()
        rows.append(dict(subject=m, eid=e, date=x.date.iloc[0] if len(x) else None, k=k + 1, bshift=r - l,
                         n_zero=len(z)))
        if k + 1 >= N_BIASED:
            break
    return rows


def block_prior(n_jobs=12, overwrite=False):
    """-> (per-session table, per-mouse table): prior_early = mean shift over biased sessions 1-3, prior_slope = slope
    of the shift over sessions 1..N_BIASED, prior_late = mean shift over sessions 6-10."""
    f = OUT / 'block_prior_sessions.pqt'
    if f.exists() and not overwrite:
        S = pd.read_parquet(f).rename(columns={'shift': 'bshift'})
    else:
        from joblib import Parallel, delayed
        S = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_block_one)(m) for m in _mice().index) for r in rr])
        OUT.mkdir(parents=True, exist_ok=True)
        S.to_parquet(f)
    S = S[S.n_zero >= 10]
    g = S.groupby('subject')
    Mm = pd.DataFrame({'prior_early': S[S.k <= 3].groupby('subject').bshift.mean(),
                       'prior_late': S[S.k.between(6, 10)].groupby('subject').bshift.mean(),
                       'prior_slope': g.apply(lambda d: np.polyfit(d.k, d.bshift, 1)[0] if len(d) >= 4 else np.nan),
                       'n_biased': g.size()})
    return S, Mm


def gap_recovery():
    """-> (per-gap table, per-mouse table). Learners and promoted near-learners, up to the trained date; non-learners
    their first 40 days."""
    import covariates as cv
    use = _mice()
    D = lc.day_table()
    D = D[D.subject.isin(use.index)].sort_values(['subject', 'day']).copy()
    grp = D.subject.map(use.group)
    keep = np.where(grp == 'learner', D.date <= D.subject.map(use.trained_date), np.where(grp == 'nonlearner', D.day <= 40, True))
    D = D[keep]
    W = cv.daily_table()[['subject', 'date', 'pct_initial']]
    D = D.merge(W, on=['subject', 'date'], how='left')
    D['t'] = pd.to_datetime(D.date)
    rows = []
    for m, d in D.groupby('subject'):
        d = d.reset_index(drop=True)
        gaps = d.t.diff().dt.days
        for i in range(1, len(d) - 1):
            if gaps[i] >= GAP_DAYS and gaps[i + 1] <= 2:
                rows.append(dict(subject=m, day=d.day[i], gap_days=gaps[i],
                                 dip=(d.frac_correct[i - 1] + d.frac_correct[i + 1]) / 2 - d.frac_correct[i],
                                 d_weight=100 * (d.pct_initial[i] - d.pct_initial[i - 1]),
                                 stage=d.position[i]))
    G = pd.DataFrame(rows)
    # remove what the weight change over the break explains (water over weekends: less thirsty on return)
    ok = G.d_weight.notna()
    b = np.polyfit(G.d_weight[ok], G.dip[ok], 1)
    G['dip_adj'] = G.dip - np.where(ok, np.polyval(b, G.d_weight.fillna(0)) - b[1], 0)
    Mm = G.groupby('subject').agg(gap_dip=('dip_adj', 'mean'), n_gaps=('dip', 'size'))
    return G, Mm, b


def _updating_one(m, days):
    from sklearn.linear_model import LogisticRegression
    T = _trials(m)
    if T is None:
        return []
    T = T[T.protocol == 'training']
    dates = sorted(T.date.unique())[:days]
    rows = []
    for di, (e, x) in enumerate(T[T.date.isin(dates)].groupby('session', sort=False)):
        x = x[x.choice.notna()].reset_index(drop=True)
        pc = x.choice.shift(1)                               # previous choice; -1 = right
        prev_right = np.where(pc == -1, 1., np.where(pc == 1, -1., 0.))
        rew = (x.feedbackType.shift(1) > 0).to_numpy()
        win, lose = np.where(rew, prev_right, 0.), np.where(~rew, prev_right, 0.)
        ok = x.right.notna().to_numpy() & (np.arange(len(x)) > 0)
        if ok.sum() < 150:
            continue
        S = pd.get_dummies(x.signed).astype(float).to_numpy()
        X = np.column_stack([S, win, lose])[ok]; y = x.right.to_numpy()[ok]
        if len(np.unique(y)) < 2:
            continue
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
        rows.append(dict(subject=m, eid=e, date=x.date.iloc[0], w_win=lr.coef_[0][-2], w_lose=lr.coef_[0][-1], n=int(ok.sum())))
    return rows


def updating(n_jobs=12, overwrite=False, days=UPD_DAYS):
    f = OUT / f'updating_days{days}.pqt'
    if f.exists() and not overwrite:
        U = pd.read_parquet(f)
    else:
        from joblib import Parallel, delayed
        U = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_updating_one)(m, days) for m in _mice().index) for r in rr])
        OUT.mkdir(parents=True, exist_ok=True)
        U.to_parquet(f)
    Mm = U.groupby('subject').agg(w_win=('w_win', 'mean'), w_lose=('w_lose', 'mean'), n_upd=('w_win', 'size'))
    return U, Mm


def _excess_one(m, days, drift_win):
    """Per training session of the first `days` training dates: observed vs chance-expected repeating of the previous
    choice. Chance = what a mouse with the SAME stimulus dependence and side bias, but no memory of the last trial,
    would do: a logistic model of the choice on the current stimulus (one-hot) + intercept gives p_t = P(right);
    the expected probability of repeating is p_t (previous choice right) or 1 - p_t (left). Version 'drift' adds a
    slowly varying bias (mean of the choices on trials t-2 ... t-1-drift_win, i.e. NOT the previous trial) to that
    model, so slow streaks of one side do not count as trial-by-trial perseveration."""
    from sklearn.linear_model import LogisticRegression
    T = _trials(m)
    if T is None:
        return []
    T = T[T.protocol == 'training']
    dates = sorted(T.date.unique())[:days]
    rows = []
    for di, d in enumerate(dates):
        for e, x in T[T.date == d].groupby('session', sort=False):
            x = x[x.right.notna()].reset_index(drop=True)
            if len(x) < 100:
                continue
            ch = x.right.to_numpy()                                   # 1 = right
            prev = np.r_[np.nan, ch[:-1]]
            prew = np.r_[False, (x.feedbackType.to_numpy() > 0)[:-1]]
            drift = pd.Series(ch).shift(2).rolling(drift_win, min_periods=3).mean().to_numpy()
            S = pd.get_dummies(x.signed).astype(float).to_numpy()
            ok = ~np.isnan(prev) & ~np.isnan(drift)
            if ok.sum() < 80 or len(np.unique(ch[ok])) < 2:
                continue
            row = dict(subject=m, eid=e, date=d, day=di + 1, n=int(ok.sum()))
            for nm, Xm in (('', S), ('_drift', np.column_stack([S, drift]))):
                p = LogisticRegression(C=1.0, max_iter=500).fit(Xm[ok], ch[ok]).predict_proba(Xm[ok])[:, 1]
                rep = (ch[ok] == prev[ok]).astype(float)
                exp = np.where(prev[ok] == 1, p, 1 - p)
                w, l = prew[ok], ~prew[ok]
                row[f'obs_win{nm}'] = rep[w].mean() if w.any() else np.nan
                row[f'exp_win{nm}'] = exp[w].mean() if w.any() else np.nan
                row[f'obs_lose{nm}'] = rep[l].mean() if l.any() else np.nan
                row[f'exp_lose{nm}'] = exp[l].mean() if l.any() else np.nan
                row[f'obs_all{nm}'] = rep.mean()                     # repeat the previous choice, whatever its outcome
                row[f'exp_all{nm}'] = exp.mean()
                # errors split into those that repeat the previous choice and those that do not (non-zero contrasts)
                sg = x.signed.to_numpy()[ok]; nz = sg != 0
                corr_right = (sg > 0).astype(float)
                err = (ch[ok] != corr_right) & nz
                prev_wrong = (prev[ok] != corr_right) & nz               # repeating now would be an error
                row[f'n_nz{nm}'] = int(nz.sum())
                row[f'obs_err_rep{nm}'] = (err & (rep == 1)).sum() / max(nz.sum(), 1)
                row[f'obs_err_norep{nm}'] = (err & (rep == 0)).sum() / max(nz.sum(), 1)
                row[f'exp_err_rep{nm}'] = (exp * prev_wrong).sum() / max(nz.sum(), 1)
                row[f'exp_err_norep{nm}'] = ((1 - exp) * ((prev[ok] == corr_right) & nz)).sum() / max(nz.sum(), 1)
            row['perf_easy'] = (x.feedbackType[np.abs(x.signed) >= .5] > 0).mean()
            rows.append(row)
    return rows


def repeat_vs_chance(days=20, drift_win=10, n_jobs=12, overwrite=False):
    """Per session: observed and chance-expected P(repeat | previous rewarded) and P(repeat | previous error), plain
    and with slow-drift control. Excess = observed - expected (> 0 = repeating more than chance = perseveration)."""
    f = OUT / f'repeat_vs_chance_days{days}.pqt'
    if f.exists() and not overwrite:
        R = pd.read_parquet(f)
    else:
        from joblib import Parallel, delayed
        R = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_excess_one)(m, days, drift_win) for m in _mice().index) for r in rr])
        OUT.mkdir(parents=True, exist_ok=True)
        R.to_parquet(f)
    for nm in ('', '_drift'):
        R[f'excess_win{nm}'] = R[f'obs_win{nm}'] - R[f'exp_win{nm}']
        R[f'excess_lose{nm}'] = R[f'obs_lose{nm}'] - R[f'exp_lose{nm}']
        R[f'excess_all{nm}'] = R[f'obs_all{nm}'] - R[f'exp_all{nm}']
        R[f'excess_err_rep{nm}'] = R[f'obs_err_rep{nm}'] - R[f'exp_err_rep{nm}']
    return R


def _cost_one(m, days):
    """Per training session of the first `days` dates: accuracy cost of choice history. A logistic model of the choice
    on the current stimulus (one-hot) + intercept + previous choice after reward + previous choice after error is
    fitted; its predicted accuracy is compared with the same model with the two history weights set to 0 (the mouse's
    own stimulus use and bias, no history). cost = accuracy without history - accuracy with history (> 0 = history
    costs correct trials). Expected accuracies are averaged over the session's real trials."""
    from sklearn.linear_model import LogisticRegression
    T = _trials(m)
    if T is None:
        return []
    T = T[T.protocol == 'training']
    dates = sorted(T.date.unique())[:days]
    rows = []
    for di, d in enumerate(dates):
        for e, x in T[T.date == d].groupby('session', sort=False):
            x = x[x.right.notna()].reset_index(drop=True)
            if len(x) < 100:
                continue
            ch = x.right.to_numpy(); prev = np.r_[np.nan, ch[:-1]]; prew = np.r_[False, (x.feedbackType.to_numpy() > 0)[:-1]]
            pr = np.where(prev == 1, 1., -1.)
            S = pd.get_dummies(x.signed).astype(float).to_numpy()
            X = np.column_stack([S, np.where(prew, pr, 0.), np.where(~prew, pr, 0.)])
            ok = ~np.isnan(prev) & (x.signed.to_numpy() != 0)          # zero-contrast trials have no correct side
            if ok.sum() < 80 or len(np.unique(ch[ok])) < 2:
                continue
            lr = LogisticRegression(C=1.0, max_iter=500).fit(X[ok], ch[ok])
            correct_right = (x.signed.to_numpy() > 0)[ok]
            p_full = lr.predict_proba(X[ok])[:, 1]
            X0 = X[ok].copy(); X0[:, -2:] = 0
            p_none = lr.predict_proba(X0)[:, 1]
            acc = lambda p: np.mean(np.where(correct_right, p, 1 - p))
            rows.append(dict(subject=m, eid=e, date=d, day=di + 1, acc_obs=np.mean(ch[ok] == correct_right),
                             acc_model=acc(p_full), acc_no_history=acc(p_none), cost=acc(p_none) - acc(p_full)))
    return rows


def history_cost(days=20, n_jobs=12, overwrite=False):
    f = OUT / f'history_cost_days{days}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    C = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_cost_one)(m, days) for m in _mice().index) for r in rr])
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_parquet(f)
    return C

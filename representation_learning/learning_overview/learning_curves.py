"""
Learning curves of the BWM learning cohort from trials alone (representation_learning/learning_overview/; the cohort itself
is selected in representation_learning/learning_cohort/cohort.py).

    day_table()   one row per mouse x training date (same-day sessions merged, as the IBL criterion does):
                  day (1 = first training date), rel_day (0 = trained date), perf_easy (|contrast| >= 50 %),
                  frac_correct, n_trials, rt_median (firstMovement - stimOn, 0-60 s), elongation (median, all trials),
                  frac_extended (trials with elongation > EXT_S) and elong_ext (median elongation of those), min_contrast,
                  plus the IBL
                  window metrics of the 3-date window ENDING on that date (bias, threshold, lapse_low / high: these
                  need contrasts near 0, so they are only meaningful once low contrasts are introduced)
    speed_groups  learners split into tertiles of days_to_trained (fast / medium / slow) + nonlearner

Cached in data/training/learning_cohort/day_table.pqt (recomputed with overwrite=True after new trials arrive).
"""
import sys
import pathlib
import numpy as np
import pandas as pd
_COHORT = pathlib.Path(__file__).resolve().parents[1] / 'learning_cohort'
if str(_COHORT) not in sys.path:
    sys.path.insert(0, str(_COHORT))
import cohort as co                       # noqa: E402  mouse / session selection (representation_learning/learning_cohort)

GROUP_ORDER = ['fast', 'medium', 'slow', 'nonlearner']
EXT_S = 0.2           # s; trial elongation above this = an elongated trial (the mouse moved, the still period restarted)


def _history_by_date(T):
    """Choice-history use per training date (sessions of a date pooled, trial order kept within each session).
        win_stay, lose_shift   model-free: P(same choice as the previous trial | it was rewarded), P(other choice |
                               it was an error); consecutive trials with a choice only. Inflated by the protocol's
                               repeat-on-error trials (the stimulus side repeats after an easy error), so read with
                               the weights below.
        w_win, w_lose          logistic regression of the choice (right / left) on the current stimulus (one-hot signed
                               contrast) + the previous choice after a reward + the previous choice after an error
                               (each +1 right / -1 left / 0): the tendency to REPEAT the previous choice beyond what the
                               stimulus explains. w_lose > 0 = perseveration after errors; < 0 = shifting.
    Dates with < 100 usable trials are NaN."""
    from sklearn.linear_model import LogisticRegression
    rows = []
    T = T.sort_values(['session_start_time', 'intervals_0'])
    for d, x in T.groupby('date'):
        parts = []
        for _, s in x.groupby('session', sort=False):
            s = s[s.choice.notna() & (s.choice != 0)]
            pc, pr = s.choice.shift(1), (s.feedbackType.shift(1) > 0)
            parts.append(pd.DataFrame({'ch': s.choice.to_numpy(), 'pc': pc.to_numpy(), 'prew': pr.to_numpy(),
                                       'signed': np.round(np.nan_to_num(s.contrastRight.to_numpy(float)) -
                                                          np.nan_to_num(s.contrastLeft.to_numpy(float)), 4)}).iloc[1:])
        z = pd.concat(parts) if parts else pd.DataFrame()
        row = dict(date=d, win_stay=np.nan, lose_shift=np.nan, w_win=np.nan, w_lose=np.nan)
        if len(z) >= 100:
            rep = (z.ch == z.pc)
            row['win_stay'] = rep[z.prew].mean() if z.prew.any() else np.nan
            row['lose_shift'] = (~rep[~z.prew]).mean() if (~z.prew).any() else np.nan
            prev_right = np.where(z.pc == -1, 1., -1.)
            X = np.column_stack([pd.get_dummies(z.signed).astype(float).to_numpy(),
                                 np.where(z.prew, prev_right, 0.), np.where(~z.prew, prev_right, 0.)])
            y = (z.ch == -1).astype(int).to_numpy()
            if len(np.unique(y)) == 2:
                lr = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
                row['w_win'], row['w_lose'] = lr.coef_[0][-2], lr.coef_[0][-1]
        rows.append(row)
    return pd.DataFrame(rows)


def _days_one(m):
    import warnings
    warnings.filterwarnings('ignore')
    T = co.subject_trials(m)
    if T is None:
        return None
    T = T[T.task_protocol.map(co._protocol) == 'training'].copy()
    if not len(T):
        return None
    T['date'] = pd.to_datetime(T.session_start_time).dt.strftime('%Y-%m-%d')
    sc = np.abs(np.nan_to_num(T.contrastLeft.to_numpy(float)) - np.nan_to_num(T.contrastRight.to_numpy(float)))
    T['easy'] = sc >= .5
    T['sc'] = sc
    T['correct'] = (T.feedbackType > 0).astype(float)
    # stimulus time: photodiode stimOn, else the go cue (no stimOn at all in ~half of the 2019 sessions)
    rt = (T.firstMovement_times - T.stimOn_times.fillna(T.goCue_times)).to_numpy(float)
    T['rt'] = np.where((rt > 0) & (rt < 60), rt, np.nan)
    # trial elongation: how much longer than planned the quiescence period lasted (as segmentation_functions)
    T['elong'] = (T.goCue_times - T.quiescence - T.intervals_0) if 'quiescence' in T else np.nan
    T['nogo'] = (T.choice == 0).astype(float)
    # elongation is either a rig-dependent floor (~0.03 or ~0.1 s: quiescence ran as planned) or a real extension
    # (> EXT_S: the mouse moved during quiescence); summarise the two separately
    T['extended'] = np.where(T.elong.notna(), (T.elong > EXT_S).astype(float), np.nan)
    T['elong_ext'] = T.elong.where(T.elong > EXT_S)
    # choice bias as in the LD1 analyses (fig_ld1 panel C, lab_controls.py): on non-zero-contrast trials with a choice,
    # P(chose right) - P(stimulus called for right). Screen-oriented, raw IBL convention: choice -1 = reports RIGHT
    # (the pipeline's 'right' label is mirrored; not used here). + = chose right more than the stimuli called for.
    nzc = (sc > 0) & (T.choice != 0) & T.choice.notna()
    T['chose_right'] = np.where(nzc, (T.choice == -1).astype(float), np.nan)
    T['stim_right'] = np.where(nzc, T.contrastRight.notna().astype(float), np.nan)
    g = T.groupby('date')
    D = pd.DataFrame(dict(
        n_trials=g.size(), frac_correct=g.correct.mean(),
        perf_easy=T[T.easy].groupby('date').correct.mean(),
        rt_median=g.rt.median(), elongation=g.elong.median(), frac_extended=g.extended.mean(),
        elong_ext=g.elong_ext.median(), frac_nogo=g.nogo.mean(), min_contrast=g.sc.min(),
        signed_choice_bias=g.chose_right.mean() - g.stim_right.mean(), n_sessions=g.session.nunique())).reset_index()
    D['choice_bias'] = D.signed_choice_bias.abs()
    D = D.merge(_history_by_date(T), on='date', how='left')
    D.insert(0, 'subject', m)
    D['day'] = np.arange(1, len(D) + 1)
    return D


def day_table(overwrite=False, n_jobs=12):
    f = co.OUT / 'day_table.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    M = co.mouse_table()
    res = Parallel(n_jobs=n_jobs)(delayed(_days_one)(m) for m in M.index)
    D = pd.concat([r for r in res if r is not None], ignore_index=True)
    St = co.training_status()[['subject', 'date', 'bias', 'threshold', 'lapse_low', 'lapse_high', 'pass_1a', 'pass_1b']]
    D = D.merge(St, on=['subject', 'date'], how='left')
    D = D.merge(M[['lab', 'group', 'trained_date', 'days_to_trained']], left_on='subject', right_index=True)
    td = D[D.date == D.trained_date].set_index('subject').day
    D['rel_day'] = D.day - D.subject.map(td)
    # time-warped position along training: 0 = first training date, 1 = trained date (learners) or the last
    # training date (everyone else); dates after the trained date get position > 1
    end = D.subject.map(td).fillna(D.groupby('subject').day.transform('max'))
    D['position'] = (D.day - 1) / (end - 1).clip(lower=1)
    D.to_parquet(f)
    return D


def warp_bins(D, n_bins=5):
    """Bin index along the time-warped training (0..n_bins-1; NaN beyond the trained date). With 5 bins this is the
    T1-T5 staging used elsewhere."""
    b = np.floor(D.position * n_bins).clip(upper=n_bins - 1)
    return b.where(D.position <= 1)


def speed_quartiles(M, n=4):
    """Q1 (fastest) .. Qn (slowest) over learners AND non-learners together: non-learners rank as the slowest
    (they never reached the criterion in >= 40 days), so they fall in the last quantile with the slowest learners."""
    use = M[M.group.isin(['learner', 'nonlearner'])]
    r = use.days_to_trained.fillna(np.inf).rank(method='first')
    return pd.qcut(r, n, labels=[f'Q{i + 1}' for i in range(n)]).astype(str).reindex(M.index)


TRIAL_FEATURES = ['log_n_trials', 'frac_correct', 'perf_easy', 'log_rt', 'elongation', 'frac_nogo', 'w_win', 'w_lose']


def early_features(D, k):
    """mice x (TRIAL_FEATURES of training dates 1..k, one block per date)."""
    d = D[D.day <= k].assign(log_n_trials=lambda x: np.log(x.n_trials), log_rt=lambda x: np.log(x.rt_median))
    W = d.pivot(index='subject', columns='day', values=TRIAL_FEATURES)
    W.columns = [f'{f} d{day}' for f, day in W.columns]
    return W[W.notna().any(axis=1)]


def classify_cv(X, y, k_folds=10, repeats=5, seed=0, perm_groups=None):
    """Multinomial logistic regression (L2, C by inner CV), repeated stratified k-fold; NaN -> training-fold mean,
    z-scored on the training fold. -> (balanced accuracy, Spearman between predicted and true ordinal class, mean
    out-of-fold class probabilities). With perm_groups = {name: column indices}, also returns permutation importance:
    each group's columns are shuffled across the TEST mice of every fold (model unchanged) and the drop in balanced
    accuracy and ordinal Spearman is recorded -> 4th output, DataFrame (group x [d_bal_acc, d_rho])."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    from scipy.stats import spearmanr
    X = np.asarray(X, float); classes = np.unique(y); yi = np.searchsorted(classes, y)
    P = np.zeros((len(y), len(classes)))
    PP = {g: np.zeros_like(P) for g in (perm_groups or {})}
    rng = np.random.default_rng(seed)
    for r in range(repeats):
        for tr, te in StratifiedKFold(k_folds, shuffle=True, random_state=seed + r).split(X, yi):
            mu = np.nanmean(X[tr], 0); Xtr = np.where(np.isnan(X[tr]), mu, X[tr]); Xte = np.where(np.isnan(X[te]), mu, X[te])
            sd = Xtr.std(0); sd[sd == 0] = 1
            m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=5, max_iter=2000).fit((Xtr - mu) / sd, yi[tr])
            P[te] += m.predict_proba((Xte - mu) / sd)
            for g, cols in (perm_groups or {}).items():
                Xp = Xte.copy()
                Xp[:, cols] = Xp[rng.permutation(len(te))][:, cols]
                PP[g][te] += m.predict_proba((Xp - mu) / sd)
    P /= repeats

    def scores(Pm):
        return balanced_accuracy_score(yi, Pm.argmax(1)), spearmanr(Pm @ np.arange(len(classes)), yi)[0]
    ba, rho = scores(P)
    if perm_groups is None:
        return ba, rho, P
    imp = pd.DataFrame({g: dict(zip(['d_bal_acc', 'd_rho'], np.subtract((ba, rho), scores(Q / repeats))))
                        for g, Q in PP.items()}).T
    return ba, rho, P, imp


def classify_null(X, y, n_perm=100, n_jobs=12, **kw):
    from joblib import Parallel, delayed
    rng = np.random.default_rng(1)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    return np.array(Parallel(n_jobs=n_jobs)(delayed(lambda yp: classify_cv(X, yp, repeats=1, **kw)[:2])(yp) for yp in perms))


def speed_groups(M):
    """fast / medium / slow = tertiles of days_to_trained among learners; nonlearner as is; others NaN."""
    g = pd.Series(np.nan, index=M.index, dtype=object)
    L = M[M.group == 'learner']
    g[L.index] = pd.qcut(L.days_to_trained.rank(method='first'), 3, labels=['fast', 'medium', 'slow']).astype(str)
    g[M.group == 'nonlearner'] = 'nonlearner'
    return g


def _rt_one(m):
    import warnings
    warnings.filterwarnings('ignore')
    T = co.subject_trials(m)
    if T is None:
        return None
    T = T[T.task_protocol.map(co._protocol) == 'training']
    if not len(T):
        return None
    date = pd.to_datetime(T.session_start_time).dt.strftime('%Y-%m-%d')
    stim = T.stimOn_times.fillna(T.goCue_times)
    sc = np.abs(np.nan_to_num(T.contrastLeft.to_numpy(float)) - np.nan_to_num(T.contrastRight.to_numpy(float)))
    elong = (T.goCue_times - T.quiescence - T.intervals_0) if 'quiescence' in T else pd.Series(np.nan, index=T.index)
    return pd.DataFrame(dict(subject=m, date=date.to_numpy(),
                             rt=(T.firstMovement_times - stim).to_numpy(np.float32),          # reaction: first movement
                             resp=(T.response_times - stim).to_numpy(np.float32),             # response: choice registered
                             elong=elong.to_numpy(np.float32),                                # trial elongation
                             contrast=sc.astype(np.float32), correct=(T.feedbackType > 0).to_numpy(),
                             choice=T.choice.to_numpy(np.float32)))


def rt_trials(overwrite=False, n_jobs=12):
    """Every training trial, times relative to the stimulus (stimOn, else go cue):
        rt     reaction time = first wheel movement (firstMovement_times); raw: negative = moved before the stimulus,
               NaN = no movement detected
        resp   response time = choice registered (response_times: wheel reached the response threshold, or the 60 s
               timeout on no-go trials)
        elong  trial elongation = goCue - quiescencePeriod - trial start (how much longer than planned the quiescence
               period lasted, i.e. time lost to movement before the stimulus)
    + contrast, correct, choice, day / position from the day table. Cached in OUT/rt_trials.pqt."""
    f = co.OUT / 'rt_trials.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    D = day_table()
    res = Parallel(n_jobs=n_jobs)(delayed(_rt_one)(m) for m in D.subject.unique())
    T = pd.concat([r for r in res if r is not None], ignore_index=True)
    T = T.merge(D[['subject', 'date', 'day', 'rel_day', 'position', 'group']], on=['subject', 'date'], how='inner')
    T.to_parquet(f)
    return T

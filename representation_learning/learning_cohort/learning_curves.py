"""
Learning curves of the BWM learning cohort from trials alone (representation_learning/learning_cohort/).

    day_table()   one row per mouse x training date (same-day sessions merged, as the IBL criterion does):
                  day (1 = first training date), rel_day (0 = trained date), perf_easy (|contrast| >= 50 %),
                  frac_correct, n_trials, rt_median (firstMovement - stimOn, 0-60 s), min_contrast, plus the IBL
                  window metrics of the 3-date window ENDING on that date (bias, threshold, lapse_low / high: these
                  need contrasts near 0, so they are only meaningful once low contrasts are introduced)
    speed_groups  learners split into tertiles of days_to_trained (fast / medium / slow) + nonlearner

Cached in data/training/learning_cohort/day_table.pqt (recomputed with overwrite=True after new trials arrive).
"""
import numpy as np
import pandas as pd
import cohort as co

GROUP_ORDER = ['fast', 'medium', 'slow', 'nonlearner']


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
    rt = (T.firstMovement_times - T.stimOn_times).to_numpy(float)
    T['rt'] = np.where((rt > 0) & (rt < 60), rt, np.nan)
    # trial elongation: how much longer than planned the quiescence period lasted (as segmentation_functions)
    T['elong'] = (T.goCue_times - T.quiescence - T.intervals_0) if 'quiescence' in T else np.nan
    T['nogo'] = (T.choice == 0).astype(float)
    g = T.groupby('date')
    D = pd.DataFrame(dict(
        n_trials=g.size(), frac_correct=g.correct.mean(),
        perf_easy=T[T.easy].groupby('date').correct.mean(),
        rt_median=g.rt.median(), elongation=g.elong.median(), frac_nogo=g.nogo.mean(), min_contrast=g.sc.min(), n_sessions=g.session.nunique())).reset_index()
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


def speed_quartiles(M):
    """Q1 (fastest) .. Q4 (slowest) over learners AND non-learners together: non-learners rank as the slowest
    (they never reached the criterion in >= 40 days), so they fall in Q4 with the slowest learners."""
    use = M[M.group.isin(['learner', 'nonlearner'])]
    r = use.days_to_trained.fillna(np.inf).rank(method='first')
    return pd.qcut(r, 4, labels=['Q1', 'Q2', 'Q3', 'Q4']).astype(str).reindex(M.index)


TRIAL_FEATURES = ['log_n_trials', 'frac_correct', 'perf_easy', 'log_rt', 'elongation', 'frac_nogo']


def early_features(D, k):
    """mice x (TRIAL_FEATURES of training dates 1..k, one block per date)."""
    d = D[D.day <= k].assign(log_n_trials=lambda x: np.log(x.n_trials), log_rt=lambda x: np.log(x.rt_median))
    W = d.pivot(index='subject', columns='day', values=TRIAL_FEATURES)
    W.columns = [f'{f} d{day}' for f, day in W.columns]
    return W[W.notna().any(axis=1)]


def classify_cv(X, y, k_folds=10, repeats=5, seed=0):
    """Multinomial logistic regression (L2, C by inner CV), repeated stratified k-fold; NaN -> training-fold mean,
    z-scored on the training fold. -> (balanced accuracy, Spearman between predicted and true ordinal class, mean
    out-of-fold class probabilities)."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    from scipy.stats import spearmanr
    X = np.asarray(X, float); classes = np.unique(y); yi = np.searchsorted(classes, y)
    P = np.zeros((len(y), len(classes)))
    for r in range(repeats):
        for tr, te in StratifiedKFold(k_folds, shuffle=True, random_state=seed + r).split(X, yi):
            mu = np.nanmean(X[tr], 0); Xtr = np.where(np.isnan(X[tr]), mu, X[tr]); Xte = np.where(np.isnan(X[te]), mu, X[te])
            sd = Xtr.std(0); sd[sd == 0] = 1
            m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=5, max_iter=2000).fit((Xtr - mu) / sd, yi[tr])
            P[te] += m.predict_proba((Xte - mu) / sd)
    P /= repeats
    pred = P.argmax(1)
    expected = P @ np.arange(len(classes))          # expected ordinal class
    return balanced_accuracy_score(yi, pred), spearmanr(expected, yi)[0], P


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

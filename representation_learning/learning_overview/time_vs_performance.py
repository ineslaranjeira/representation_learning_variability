"""
Days at the rig vs performance vs learning speed, as drivers of the training measures (representation_learning/
learning_overview/; analysis in 10_time_vs_performance_vs_speed.ipynb).

    split_half_table()   one row per mouse x training day: the measures from the ODD trials of the day and easy-trial
                         performance from the EVEN trials (so a measure and the performance it is compared with do not
                         share trial noise); plus day, cumulative trials before the day, learning-speed group, lab.
                         Learners: all training days (also after the trained day, while still on the training protocol);
                         non-learners: days 1-60. Mice with an incomplete learning curve excluded. Cached.
    MEASURES             name -> (column, label, log10?)
    cv_unique(T, y)      cross-validated (folds of mice) R^2 of the full model and the drop in R^2 when each block of
                         terms is removed: training day, performance, learning speed, lab
    matched_effects(T, y)  learning-speed group differences vs the slowest quarter, with no matching, matched day,
                         matched performance and matched day x performance cells (cell fixed effects, cluster-robust by
                         mouse), + lab; and how many mice / cells support each comparison
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402
import learning_curves as lc         # noqa: E402

EXT_S = lc.EXT_S
MEASURES = {   # name: (column, label, log10)
    'rt': ('rt_median', 'median reaction time (s)', True),
    'frac_elongated': ('frac_elongated', 'fraction of elongated trials', False),
    'elongation': ('elong_ext', 'trial elongation (s), elongated trials', True),
    'n_trials': ('n_trials', 'trials per session', True),
    'frac_nogo': ('frac_nogo', 'fraction of no-go trials', False),
    'choice_bias': ('choice_bias', '|choice bias| (whole session)', False),
}
GROUPS = ['Q1', 'Q2', 'Q3', 'Q4', 'nonlearner']


def speed_groups(M):
    """Q1-Q4 = quartiles of days to trained among learners (Q1 fastest), 'nonlearner'; incomplete curves -> NaN."""
    L = M[(M.group == 'learner') & ~M.flag_incomplete_curve]
    g = pd.qcut(L.days_to_trained.rank(method='first'), 4, labels=GROUPS[:4]).astype(str).reindex(M.index).astype(object)
    g[(M.group == 'nonlearner') & ~M.flag_incomplete_curve] = 'nonlearner'
    return g


def split_half_table(overwrite=False, max_day_nonlearner=60):
    f = co.OUT / 'time_vs_performance.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    M = co.mouse_table()
    grp = speed_groups(M)
    T = lc.rt_trials()
    T = T[T.subject.isin(grp.dropna().index)].copy()
    T['i'] = T.groupby(['subject', 'date']).cumcount()
    T['half'] = np.where(T.i % 2 == 0, 'even', 'odd')
    T['rt_ok'] = T.rt.where((T.rt > 0) & (T.rt < 60))
    T['elongated'] = np.where(T.elong.notna(), (T.elong > EXT_S).astype(float), np.nan)
    T['elong_ext'] = T.elong.where(T.elong > EXT_S)
    T['nogo'] = (T.choice == 0).astype(float)
    o = T[T.half == 'odd'].groupby(['subject', 'date'])
    e = T[(T.half == 'even') & (T.contrast >= .5)].groupby(['subject', 'date'])
    R = pd.DataFrame(dict(rt_median=o.rt_ok.median(), frac_elongated=o.elongated.mean(), elong_ext=o.elong_ext.median(),
                          frac_nogo=o.nogo.mean(), perf_easy=e.correct.mean(),
                          perf_easy_all=T[T.contrast >= .5].groupby(['subject', 'date']).correct.mean())).reset_index()
    D = lc.day_table()[['subject', 'date', 'day', 'rel_day', 'n_trials', 'choice_bias']]
    R = R.merge(D, on=['subject', 'date'], how='inner').sort_values(['subject', 'day'])
    R['cum_trials'] = R.groupby('subject').n_trials.transform(lambda v: v.cumsum().shift(fill_value=0))
    R['group'] = R.subject.map(grp)
    R['lab'] = R.subject.map(M.lab)
    R['days_to_trained'] = R.subject.map(M.days_to_trained)
    R = R[(R.group != 'nonlearner') | (R.day <= max_day_nonlearner)].reset_index(drop=True)
    R.to_parquet(f)
    return R


def _y(T, name):
    col, _, lg = MEASURES[name]
    v = T[col].astype(float)
    return np.log10(v) if lg else v


def _design(T, terms, knots):
    """Blocks of columns: day (B-spline of log day), perf (B-spline of performance), speed (group dummies), lab."""
    from patsy import dmatrix
    out = []
    if 'day' in terms:
        out.append(dmatrix(f"bs(np.log(day), knots={knots['day']}, lower_bound={knots['day_lo']}, upper_bound={knots['day_hi']}, degree=3) - 1",
                           T, return_type='dataframe'))
    if 'perf' in terms:
        out.append(dmatrix(f"bs(perf_easy, knots={knots['perf']}, lower_bound=0, upper_bound=1, degree=3) - 1", T,
                           return_type='dataframe'))
    if 'speed' in terms:
        out.append(pd.get_dummies(T.group, prefix='g', drop_first=True).astype(float))
    if 'lab' in terms:
        out.append(pd.get_dummies(T.lab, prefix='lab', drop_first=True).astype(float))
    X = pd.concat(out, axis=1) if out else pd.DataFrame(index=T.index)
    X.insert(0, 'const', 1.)
    return X.to_numpy(float)


def cv_unique(T, name, n_folds=10, seeds=(0, 1, 2)):
    """CV R^2 (folds of mice) of day + performance + speed group + lab, and the drop when each block is left out."""
    from sklearn.model_selection import GroupKFold
    d = T.assign(y=_y(T, name)).dropna(subset=['y', 'perf_easy']).reset_index(drop=True)
    ld = np.log(d.day)
    knots = dict(day=list(np.quantile(ld, [.25, .5, .75]).round(3)), day_lo=float(ld.min()) - 1e-6,
                 day_hi=float(ld.max()) + 1e-6, perf=[.4, .55, .7, .85])
    full = ['day', 'perf', 'speed', 'lab']
    sets = {'full': full, **{f'-{b}': [t for t in full if t != b] for b in full}}
    Xs = {k: _design(d, v, knots) for k, v in sets.items()}
    y = d.y.to_numpy()
    res = {k: [] for k in sets}
    subj = d.subject.to_numpy()
    for s in seeds:
        u = np.unique(subj); rng = np.random.default_rng(s); perm = dict(zip(u, rng.permutation(len(u))))
        gk = GroupKFold(n_splits=n_folds)
        for tr, te in gk.split(y, groups=[perm[x] for x in subj]):
            for k, X in Xs.items():
                b, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
                p = X[te] @ b
                res[k].append(1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[tr].mean()) ** 2).sum())
    r2 = {k: np.mean(v) for k, v in res.items()}
    out = dict(measure=name, n_rows=len(d), n_mice=d.subject.nunique(), R2_full=r2['full'])
    for b in full:
        out[f'unique_{b}'] = r2['full'] - r2[f'-{b}']
    return out


def within_mouse_effects(T, name):
    """Mouse fixed effects; log day and performance together: change per within-mouse SD (with 95 % CI)."""
    import statsmodels.formula.api as smf
    d = T.assign(y=_y(T, name), logday=np.log(T.day)).dropna(subset=['y', 'perf_easy'])
    r = smf.ols('y ~ logday + perf_easy + C(subject)', d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.subject)[0]})
    sd = d.groupby('subject')[['logday', 'perf_easy']].transform(lambda x: x - x.mean()).std()
    rows = []
    for k in ('logday', 'perf_easy'):
        ci = r.conf_int().loc[k]
        rows.append(dict(measure=name, term=k, per_sd=r.params[k] * sd[k], lo=ci[0] * sd[k], hi=ci[1] * sd[k],
                         p=r.pvalues[k], y_sd_within=(d.y - d.groupby('subject').y.transform('mean')).std()))
    return rows


def matched_effects(T, name, perf_step=.1, day_bins=(0, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 200)):
    """Group differences vs Q4 (slowest quarter) under four matchings; cell fixed effects + lab, cluster by mouse.
    Only cells that contain Q4 and at least one other group count (others are dropped as unsupported)."""
    import statsmodels.formula.api as smf
    d = T.assign(y=_y(T, name)).dropna(subset=['y', 'perf_easy']).copy()
    d['dbin'] = pd.cut(d.day, day_bins).astype(str)
    d['pbin'] = pd.cut(d.perf_easy, np.arange(0, 1 + perf_step / 2, perf_step), include_lowest=True).astype(str)
    d['cell_both'] = d.dbin + '|' + d.pbin
    specs = {'none': None, 'matched day': 'dbin', 'matched performance': 'pbin', 'matched day x performance': 'cell_both'}
    rows = []
    for lab_, cell in specs.items():
        dd = d
        if cell:
            ok = dd.groupby(cell).group.agg(lambda g: ('Q4' in set(g)) and g.nunique() > 1)
            dd = dd[dd[cell].map(ok)]
        f = 'y ~ C(group, Treatment("Q4")) + C(lab)' + (f' + C({cell})' if cell else '')
        r = smf.ols(f, dd).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd.subject)[0]})
        for g in GROUPS:
            if g == 'Q4':
                continue
            k = f'C(group, Treatment("Q4"))[T.{g}]'
            if k in r.params:
                ci = r.conf_int().loc[k]
                rows.append(dict(measure=name, matching=lab_, group=g, diff=r.params[k], lo=ci[0], hi=ci[1], p=r.pvalues[k],
                                 n_mice=dd[dd.group == g].subject.nunique(), n_rows=(dd.group == g).sum()))
    return rows

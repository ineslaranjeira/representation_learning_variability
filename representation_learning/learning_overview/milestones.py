"""
Learning milestones and learning-speed groups defined from any of them (representation_learning/learning_overview/).

A milestone is the first training day on which something happens. The contrast milestones come from the training
protocol, which adds harder contrasts (100 / 50 % -> 25 -> 12.5 -> 6.25 -> 0 %) once the mouse performs on the current
set; 'c25' is the THIRD contrast to appear.

    MILESTONES        name -> description
    milestone_days()  per mouse (all mice of the day table): training-day index (1 = first training date) of each
                      milestone (NaN = never reached) and days_to_<m> = training dates strictly before it (the
                      convention of days_to_trained, which it reproduces for 'trained')
    speed_groups(M, metric)  learning-speed groups from days_to_<metric>: quartiles Q1 (fastest) .. Q4 among the
                      learners (same population whatever the metric, so groups stay comparable), + 'nonlearner';
                      mice with an incomplete learning curve (not naive at the first session) left out (NaN).
                      Ties: rank(method='first'), as the trained-date quartiles; with a coarse metric such as c25
                      (few distinct day counts) tied mice can fall on both sides of a quartile boundary.
    group_labels(M, metric)  legend labels with the day range and n per group
    speed_quantiles(M, metric, n)  Q1..Qn over learners AND non-learners (never reached = slowest), as notebook 3
    learner_types(M)  the four learner types of notebook 8 (phase 1 = start -> c25, phase 2 = c25 -> trained,
                      split at the medians of log(days + 1))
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

QS = ['Q1', 'Q2', 'Q3', 'Q4']
GROUPS = QS + ['nonlearner']
MILESTONES = {
    'trained': 'trained date (IBL criterion 1a, else 1b)',
    'c25': 'first 25 % contrast (third contrast to appear)',
    'c12': 'first 12.5 % contrast',
    'c06': 'first 6.25 % contrast',
    'c00': 'first 0 % contrast',
}
_THR = {'c25': .25, 'c12': .125, 'c06': .0625, 'c00': 0.}
SPEED_LABEL = {'trained': 'days to trained', 'c25': 'days to 25 % contrast', 'c12': 'days to 12.5 % contrast',
               'c06': 'days to 6.25 % contrast', 'c00': 'days to 0 % contrast'}
TYPES = ['quick start, quick finish', 'quick start, slow finish', 'slow start, quick finish', 'slow start, slow finish']
TCOL = dict(zip(TYPES, ['#009f89', '#af7c00', '#9372c8', '#c2185b']))


def milestone_days(D=None):
    D = lc.day_table() if D is None else D
    out = {m: D[D.min_contrast <= t + 1e-6].groupby('subject').day.min() for m, t in _THR.items()}
    out['trained'] = D[D.date == D.trained_date].groupby('subject').day.min()
    P = pd.DataFrame(out).reindex(D.subject.unique())
    for m in list(out):
        P[f'days_to_{m}'] = P[m] - 1
    return P


def speed_groups(M, metric='trained', n=4, labels=None):
    """Series (index = M.index): Q1..Qn (or `labels`, e.g. ['fast', 'medium', 'slow'] for the tertiles of
    lc.speed_groups) by days_to_<metric> among the learners of M, 'nonlearner', NaN otherwise."""
    if metric not in MILESTONES:
        raise ValueError(f'metric must be one of {list(MILESTONES)}')
    days = milestone_days()[f'days_to_{metric}'].reindex(M.index)
    ok = ~M.flag_incomplete_curve
    L = M.index[(M.group == 'learner') & ok & days.notna()]
    g = pd.Series(np.nan, index=M.index, dtype=object)
    g[L] = pd.qcut(days[L].rank(method='first'), n, labels=labels or [f'Q{i + 1}' for i in range(n)]).astype(str)
    g[(M.group == 'nonlearner') & ok] = 'nonlearner'
    return g


def speed_days(M, metric='trained'):
    return milestone_days()[f'days_to_{metric}'].reindex(M.index)


def group_labels(M, metric='trained', col='speed_group'):
    days = speed_days(M, metric)
    lab = {}
    for q in QS:
        d = days[M[col] == q]
        lab[q] = f'{q} ({int(d.min())}–{int(d.max())} d, n = {len(d)})'
    lab['Q1'] = lab['Q1'].replace('Q1', 'Q1 fastest', 1)
    lab['Q4'] = lab['Q4'].replace('Q4', 'Q4 slowest', 1)
    lab['nonlearner'] = f'non-learners (n = {(M[col] == "nonlearner").sum()})'
    return lab


def learner_types(M):
    """Learners with c25 and trained: phase1, phase2 (days) and type, as notebook 8."""
    P = milestone_days()
    LL = P.loc[P.index.isin(M.index[(M.group == 'learner') & ~M.flag_incomplete_curve]), ['c25', 'trained']].dropna()
    LL['phase1'] = LL.c25 - 1
    LL['phase2'] = LL.trained - LL.c25
    lp1, lp2 = np.log10(LL.phase1 + 1), np.log10(LL.phase2 + 1)
    m1, m2 = lp1.median(), lp2.median()
    LL['type'] = np.select([(lp1 <= m1) & (lp2 <= m2), (lp1 <= m1) & (lp2 > m2), (lp1 > m1) & (lp2 <= m2)],
                           TYPES[:3], TYPES[3])
    return LL


def speed_quantiles(M, metric='trained', n=4):
    """Q1 (fastest) .. Qn over learners AND non-learners together, by days_to_<metric>; mice that never reached the
    milestone rank as the slowest (for 'trained' these are the non-learners: identical to lc.speed_quartiles). For a
    contrast milestone non-learners usually do reach it, so they are ranked by their own days."""
    use = M[M.group.isin(['learner', 'nonlearner'])]
    r = speed_days(use, metric).fillna(np.inf).rank(method='first')
    return pd.qcut(r, n, labels=[f'Q{i + 1}' for i in range(n)]).astype(str).reindex(M.index)

"""
Sessions as points in a feature space, and mice as trajectories through it (representation_learning/learning_overview/).

    session_table()      one row per mouse x training date (the learning-cohort day table, same-day sessions merged)
                         with every candidate feature: trial metrics, timing, IBL window fits, weight / thirst, sex,
                         lab; plus mouse metadata (group, learning speed, speed tertile / quartile, sex, lab), training
                         day and time-warped position
    FEATURES             name -> (column, description, group); pick a subset by name or group to describe sessions
    design(T, names)     -> (X z-scored, rows kept, column names); categorical features one-hot encoded; NaN handling
    embed(...)           PCA or LDA on the chosen features

pos_w = position within the window (0 = day 1, 1 = its last day); stage = T1-T5 of pos_w.
Window: learners from day 1 to their trained date, non-learners their first 40 training dates, promoted near-learners
all training dates (same as the wheel segmentation); not-naive mice excluded.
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

# name: (column in session_table, description, group)
FEATURES = {
    'perf_easy':       ('perf_easy', 'easy-trial performance', 'trial'),
    'frac_correct':    ('frac_correct', 'fraction correct', 'trial'),
    'log_trials':      ('log_trials', 'trials (log)', 'trial'),
    'choice_bias':     ('choice_bias', '|choice bias|', 'trial'),
    'frac_nogo':       ('frac_nogo', 'no-go fraction', 'trial'),
    'log_rt':          ('log_rt', 'median reaction time (log)', 'timing'),
    'frac_fast_rt':    ('frac_fast_rt', 'share of fast-mode RTs (< 1 s)', 'timing'),
    'frac_extended':   ('frac_extended', 'elongated trials (fraction; stimulus delayed > 0.2 s by movement)', 'timing'),
    'log_ext':         ('log_ext', 'trial elongation, elongated trials (log)', 'timing'),
    'abs_bias':        ('abs_bias', '|bias| (IBL 3-day fit)', 'psychometric'),
    'threshold':       ('threshold', 'threshold (IBL 3-day fit)', 'psychometric'),
    'lapse':           ('lapse', 'lapse rate (IBL 3-day fit)', 'psychometric'),
    'win_stay':        ('win_stay', 'win-stay (P repeat after reward)', 'history'),
    'lose_shift':      ('lose_shift', 'lose-shift (P switch after error)', 'history'),
    'w_win':           ('w_win', 'repeat after reward (weight, beyond stimulus)', 'history'),
    'w_lose':          ('w_lose', 'repeat after error (weight; + = perseveration)', 'history'),
    'weight':          ('weight', 'body weight (g)', 'weight'),
    'pct_reference':   ('pct_reference', '% of reference weight', 'weight'),
    'pct_initial':     ('pct_initial', '% of initial weight', 'weight'),
    'sex':             ('sex', 'sex (male = 1)', 'metadata'),
    'lab':             ('lab', 'lab (one-hot)', 'metadata'),
}
DEFAULT = ['perf_easy', 'frac_correct', 'log_trials', 'choice_bias', 'frac_nogo', 'log_rt', 'frac_fast_rt',
           'frac_extended', 'log_ext']


def session_table():
    M = pd.read_parquet(co.OUT / 'mouse_table.pqt')
    use = M[M.use_descriptive & ~M.flag_not_naive].copy()
    D = lc.day_table()
    D = D[D.subject.isin(use.index)].copy()
    grp = D.subject.map(use.group)
    keep = np.where(grp == 'learner', D.date <= D.subject.map(use.trained_date),
                    np.where(grp == 'nonlearner', D.day <= 40, True))
    D = D[keep].copy()
    # per-day share of fast-mode RTs
    T = lc.rt_trials()
    T = T[(T.rt > 0) & (T.rt < 60) & T.subject.isin(D.subject.unique())]
    ff = T.groupby(['subject', 'date']).rt.apply(lambda v: (v < 1).mean()).rename('frac_fast_rt').reset_index()
    D = D.merge(ff, on=['subject', 'date'], how='left')
    # weight
    import covariates as cv
    W = cv.daily_table()[['subject', 'date', 'weight', 'pct_reference', 'pct_initial']]
    D = D.merge(W, on=['subject', 'date'], how='left')
    D['log_trials'] = np.log10(D.n_trials)
    D['log_rt'] = np.log10(D.rt_median)
    D['log_ext'] = np.log10(D.elong_ext)
    D['abs_bias'] = D.bias.abs()
    D['lapse'] = D[['lapse_low', 'lapse_high']].mean(1)
    D['sex'] = D.subject.map(use.sex)
    D['lab'] = D.subject.map(use.lab)
    D['group'] = D.subject.map(use.group)
    D['days_to_trained'] = D.subject.map(use.days_to_trained)
    D['speed_tertile'] = D.subject.map(lc.speed_groups(use))
    D['speed_quartile'] = D.subject.map(lc.speed_quartiles(use))
    # position within the window: 0 = day 1, 1 = last day in the window (trained date / day 40 / last training day)
    last = D.groupby('subject').day.transform('max')
    D['pos_w'] = (D.day - 1) / (last - 1).clip(lower=1)
    D['stage'] = np.floor(D.pos_w * 5).clip(upper=4).astype(int)
    return D.reset_index(drop=True)


def design(T, names, nan='drop'):
    """-> (X z-scored array, index of the rows kept, column names). Categorical features: sex -> 0/1 (male = 1, U
    dropped), lab -> one-hot (z-scored like the rest). nan='drop' drops rows with a missing selected feature;
    nan='mean' fills with the column mean (z = 0)."""
    cols, parts = [], []
    for n in names:
        c = FEATURES[n][0]
        if n == 'sex':
            v = T[c].map({'M': 1., 'F': 0.})
            parts.append(v.to_frame('sex')); cols.append('sex')
        elif n == 'lab':
            oh = pd.get_dummies(T[c], prefix='lab').astype(float)
            parts.append(oh); cols += list(oh.columns)
        else:
            parts.append(T[[c]].rename(columns={c: n})); cols.append(n)
    X = pd.concat(parts, axis=1)
    if nan == 'drop':
        X = X.dropna()
    else:
        X = X.fillna(X.mean())
    Z = (X - X.mean()) / X.std().replace(0, 1)
    return Z.to_numpy(float), X.index, cols


def _wheel_for_app(T, out, cols):
    """Wheel-movement features per mouse x training date (wheel_segmentation/wheel_cohort.py; same-day sessions'
    counts summed): for each trial epoch the centred log-ratio AND the raw probability of each of the 15 movement types
    (the page switches between them), movements per trial and mean speed. Added as feature groups 'wheel · ...'."""
    sys.path.insert(0, str(HERE.parent / 'wheel_segmentation'))
    import wheel_cohort as wc
    S = wc.session_summary()[['eid', 'mouse', 'day']]
    E = wc.epoch_counts().merge(S, on='eid')
    F = wc.epoch_features(E, ['mouse', 'day']).reset_index().rename(columns={'mouse': 'subject'})
    W = T[['subject', 'day']].merge(F, on=['subject', 'day'], how='left')
    epn = {'pre': 'pre-stim', 'resp': 'response', 'post': 'post-feedback'}
    r = lambda s: [None if pd.isna(x) else round(float(x), 3) for x in s]
    for e, en in epn.items():
        for c in range(wc.K_FINAL):
            k = f'wh_{e}_{c}'
            out['features'][k] = {'col': f'clr_{e}_{c}', 'col_raw': f'p_{e}_{c}', 'label': f'{c}: {wc.TYPE_NAMES[c]}',
                                  'group': f'wheel · movement types, {en}', 'share': True}
            cols[f'clr_{e}_{c}'] = r(W[f'clr_{e}_{c}']); cols[f'p_{e}_{c}'] = r(W[f'p_{e}_{c}'])
    for e, en in epn.items():
        for v, lab in (('rate', 'movements per trial'), ('speed', 'mean movement speed')):
            k = f'wh_{v}_{e}'
            out['features'][k] = {'col': f'{v}_{e}', 'label': f'{lab}, {en}', 'group': 'wheel · movements per trial and speed'}
            cols[f'{v}_{e}'] = r(W[f'{v}_{e}'])
    out['wheel_keys'] = [k for k in out['features'] if k.startswith('wh_')]


def export_for_app(path, wheel=True):
    """Columnar JSON of the session table for the interactive PCA page (figures/pca_app/): every feature + metadata,
    rounded; categorical features as strings; plus per-mouse day-1 % reference tertile for grouping. wheel=True adds
    the wheel-movement features (_wheel_for_app)."""
    import json
    T = session_table()
    first = T[T.day == T.groupby('subject').day.transform('min')].set_index('subject').pct_reference
    tert = pd.qcut(first, 3, labels=['day-1 most deprived', 'day-1 middle', 'day-1 least deprived']).astype(str)
    T['thirst_day1'] = T.subject.map(tert).fillna('unknown')
    num = [v[0] for k, v in FEATURES.items() if k not in ('sex', 'lab')]
    out = {'features': {k: {'col': v[0], 'label': v[1], 'group': v[2]} for k, v in FEATURES.items()},
           'default': DEFAULT, 'n': len(T)}
    cols = {}
    for c in num + ['pos_w', 'days_to_trained']:
        cols[c] = [None if pd.isna(x) else round(float(x), 4) for x in T[c]]
    cols['day'] = T.day.astype(int).tolist()
    # learning-speed quintiles among learners (Q1 = fastest) + non-learners
    L = T[T.group == 'learner'].groupby('subject').days_to_trained.first()
    q5 = pd.qcut(L.rank(method='first'), 5, labels=[f'Q{i}' for i in range(1, 6)]).astype(str)
    T['speed_quintile'] = T.subject.map(q5).where(T.group != 'nonlearner', 'nonlearner')
    for c in ['subject', 'sex', 'lab', 'group', 'speed_tertile', 'speed_quartile', 'speed_quintile', 'thirst_day1']:
        cols[c] = T[c].fillna('unknown').astype(str).tolist()
    if wheel:
        _wheel_for_app(T, out, cols)
    out['cols'] = cols
    with open(path, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    return T

"""
Side bias and the anatomy of errors during training (representation_learning/perseveration_and_bias/).

Per training session a logistic model of the choice (right = 1, raw IBL convention choice -1 = right):

    logit P(right) = b0 + sum_k beta_k * s_k + w_win * prev_win + w_lose * prev_lose

    s_k        = sign of the stimulus side (+1 right / -1 left) on trials whose |contrast| is level k, else 0 — a
                 SYMMETRIC stimulus effect, so the intercept b0 is the side bias (logit units; + = prefers right)
    prev_win   = previous choice (+1 right / -1 left) if it was rewarded, else 0
    prev_lose  = previous choice if it was an error, else 0

    session_models(days)   per session: b0, stimulus weights, history weights, the observed error rate on non-zero
                           contrasts and its decomposition from the fitted model (non-zero contrasts, expected values):
        err_stim      CHANCE errors: errors of the same mouse WITHOUT bias and history (b0 = 0, w = 0), i.e. the
                      guessing left over because the stimulus is used weakly (stimulus-ignorant errors; at hard
                      contrasts also perceptual misses). Column name kept for the existing notebooks.
        err_bias      extra errors caused by the side bias (b0 on, history off) - err_stim
        err_history   extra errors caused by history (full model) - (bias, no history)
        err_misfit    observed - full model
      also the same split for easy (>= 50 %) and hard (< 50 %) contrasts, and the signed choice bias (P(right) -
      P(stimulus right), non-zero contrasts)
    fetch_rigs()           rig (Alyx location) of every BWM-subject session, via server-side location filters
    ld1_per_mouse()        mean LD1 per mouse (paper-individuality LDA file, as lab_controls.py loads it)
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                  # noqa: E402
import learning_measures as lm       # noqa: E402

OUT = co.OUT / 'perseveration_and_bias'


def _session_model(x):
    from sklearn.linear_model import LogisticRegression
    x = x[x.right.notna()].reset_index(drop=True)
    if len(x) < 100:
        return None
    ch = x.right.to_numpy()
    prev = np.r_[np.nan, ch[:-1]]
    prew = np.r_[False, (x.feedbackType.to_numpy() > 0)[:-1]]
    pr = np.where(prev == 1, 1., -1.)
    sg = x.signed.to_numpy(); lev = np.round(np.abs(sg), 4); side = np.sign(sg)
    levels = sorted(set(lev[lev > 0]))
    S = np.column_stack([np.where(lev == l, side, 0.) for l in levels]) if levels else np.zeros((len(x), 0))
    X = np.column_stack([S, np.where(prew, pr, 0.), np.where(~prew, pr, 0.)])
    ok = ~np.isnan(prev)
    if ok.sum() < 80 or len(np.unique(ch[ok])) < 2:
        return None
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[ok], ch[ok])
    b0 = lr.intercept_[0]; w = lr.coef_[0]
    Xo, so, lo = X[ok], sg[ok], lev[ok]
    nz = so != 0; easy = lo >= .5
    corr_right = so > 0

    def err(b0_, wh):
        z = b0_ + Xo[:, :len(levels)] @ w[:len(levels)] + (Xo[:, -2:] @ w[-2:] if wh else 0)
        p = 1 / (1 + np.exp(-z))
        e = np.where(corr_right, 1 - p, p)
        return e
    e_stim, e_bias, e_full = err(0., False), err(b0, False), err(b0, True)
    obs = (ch[ok] != corr_right).astype(float)
    out = dict(b0=b0, w_win=w[-2], w_lose=w[-1], n=int(ok.sum()), n_levels=len(levels),
               choice_bias=np.mean(ch[ok][nz]) - np.mean(corr_right[nz]))
    for nm, m in (('', nz), ('_easy', nz & easy), ('_hard', nz & ~easy)):
        if m.sum() < 10:
            continue
        out[f'err_obs{nm}'] = obs[m].mean()
        out[f'err_stim{nm}'] = e_stim[m].mean()
        out[f'err_bias{nm}'] = e_bias[m].mean() - e_stim[m].mean()
        out[f'err_history{nm}'] = e_full[m].mean() - e_bias[m].mean()
        out[f'err_misfit{nm}'] = obs[m].mean() - e_full[m].mean()
        out[f'n{nm}'] = int(m.sum())
    return out


def _models_one(m, days, protocols):
    T = lm._trials(m)
    if T is None:
        return []
    T = T[T.protocol.isin(protocols)]
    rows = []
    for k, (e, x) in enumerate(T.groupby('session', sort=False)):
        r = _session_model(x)
        if r:
            rows.append(dict(subject=m, eid=e, date=x.date.iloc[0], protocol=x.protocol.iloc[0], **r))
    D = pd.DataFrame(rows)
    if len(D):
        D['date_n'] = D.date.rank(method='dense').astype(int)
    return D.to_dict('records')


def session_models(n_jobs=12, overwrite=False):
    """Every training and biased session of the descriptive cohort."""
    f = OUT / 'session_models.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    R = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_models_one)(m, None, ('training', 'biased'))
                                                          for m in lm._mice().index) for r in rr])
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_parquet(f)
    return R


def fetch_rigs(overwrite=False, n_jobs=6):
    """eid -> rig name (Alyx location), for the sessions of the BWM subjects (one filtered list query per location)."""
    f = OUT / 'session_rigs.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    import time
    import requests
    from joblib import Parallel, delayed
    from one.api import ONE
    one = ONE(mode='remote')
    locs = [x['name'] for x in one.alyx.rest('locations', 'list')]
    subs = set(co.fetch_subjects().subject)

    def q(name):
        o = ONE(mode='remote')
        for i in range(6):
            try:
                return [(x['id'], x['subject'], name) for x in o.alyx.rest('sessions', 'list', django=f'location__name,{name}')
                        if x['subject'] in subs]
            except requests.HTTPError:
                time.sleep(2 + i)
        return []
    rows = [r for rr in Parallel(n_jobs=n_jobs, backend='threading')(delayed(q)(n) for n in locs) for r in rr]
    R = pd.DataFrame(rows, columns=['eid', 'subject', 'rig']).drop_duplicates('eid')
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_parquet(f)
    return R


def ld1_per_mouse():
    """Mean LD1 per mouse from the paper's LDA file (paper-individuality/lab_controls.py: LDA_FILE, read_lda)."""
    pi = HERE.parents[1] / 'paper-individuality'
    f = pi / 'clustering' / 'data_files' / 'mouse_LDA_5_bins_raw_shrink0.5_wmouse_360_02-10-2026'
    try:
        L = pd.read_pickle(f)
    except ModuleNotFoundError:
        import numpy.core.numeric, numpy.core.multiarray
        for name, mod in [('numpy._core', np.core), ('numpy._core.numeric', np.core.numeric),
                          ('numpy._core.multiarray', np.core.multiarray)]:
            sys.modules.setdefault(name, mod)
        L = pd.read_pickle(f)
    L = L.rename(columns={0: 'LD1'})
    return L.groupby('mouse_name').LD1.mean()


def _b0_se_one(m):
    """Training sessions of mouse m: side bias b0 (same model as _session_model) and its standard error from the
    observed Fisher information of the fitted (L2, C = 1) logistic model."""
    from sklearn.linear_model import LogisticRegression
    T = lm._trials(m)
    if T is None:
        return []
    T = T[T.protocol == 'training']
    rows = []
    for e, x in T.groupby('session', sort=False):
        x = x[x.right.notna()].reset_index(drop=True)
        if len(x) < 100:
            continue
        ch = x.right.to_numpy(); prev = np.r_[np.nan, ch[:-1]]; prew = np.r_[False, (x.feedbackType.to_numpy() > 0)[:-1]]
        pr = np.where(prev == 1, 1., -1.)
        sg = x.signed.to_numpy(); lev = np.round(np.abs(sg), 4); side = np.sign(sg)
        levels = sorted(set(lev[lev > 0]))
        S = np.column_stack([np.where(lev == l, side, 0.) for l in levels])
        X = np.column_stack([S, np.where(prew, pr, 0.), np.where(~prew, pr, 0.)])
        ok = ~np.isnan(prev)
        if ok.sum() < 80 or len(np.unique(ch[ok])) < 2:
            continue
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[ok], ch[ok])
        Xa = np.column_stack([np.ones(ok.sum()), X[ok]]); p = lr.predict_proba(X[ok])[:, 1]
        H = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.diag(np.r_[0, np.ones(X.shape[1])])     # + L2 penalty (C = 1)
        se = np.sqrt(np.linalg.inv(H)[0, 0])
        stim_w = lr.coef_[0][:len(levels)][-1]                 # weight of the highest contrast level
        rows.append(dict(subject=m, eid=e, date=x.date.iloc[0], b0=lr.intercept_[0], se_b0=se, stim_w=stim_w,
                         perf_easy=(x.feedbackType[np.abs(sg) >= .5] > 0).mean()))
    return rows


def bias_series(n_jobs=12, overwrite=False):
    f = OUT / 'bias_series.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    B = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_b0_se_one)(m) for m in lm._mice().index) for r in rr])
    B = B.sort_values(['subject', 'date']).reset_index(drop=True)
    B['day'] = B.groupby('subject').date.rank(method='dense').astype(int)
    B.to_parquet(f)
    return B


def _shapley_one(m):
    """Training sessions: expected error rate (non-zero contrasts) of the fitted model with every subset of
    {stimulus weights, side bias, history weights} switched on (switched off = 0), and the Shapley attribution of
    the change from the all-off model (a pure guesser: 50 % errors) to the full model."""
    from itertools import combinations
    from math import factorial
    from sklearn.linear_model import LogisticRegression
    T = lm._trials(m)
    if T is None:
        return []
    T = T[T.protocol == 'training']
    rows = []
    for e, x in T.groupby('session', sort=False):
        x = x[x.right.notna()].reset_index(drop=True)
        if len(x) < 100:
            continue
        ch = x.right.to_numpy(); prev = np.r_[np.nan, ch[:-1]]; prew = np.r_[False, (x.feedbackType.to_numpy() > 0)[:-1]]
        pr = np.where(prev == 1, 1., -1.)
        sg = x.signed.to_numpy(); lev = np.round(np.abs(sg), 4); side = np.sign(sg)
        levels = sorted(set(lev[lev > 0]))
        S = np.column_stack([np.where(lev == l, side, 0.) for l in levels])
        H = np.column_stack([np.where(prew, pr, 0.), np.where(~prew, pr, 0.)])
        ok = ~np.isnan(prev)
        if ok.sum() < 80 or len(np.unique(ch[ok])) < 2:
            continue
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([S, H])[ok], ch[ok])
        w = lr.coef_[0]; b0 = lr.intercept_[0]
        So, Ho, so = S[ok], H[ok], sg[ok]; nz = so != 0; cr = so > 0
        parts = {'stimulus': lambda: So @ w[:len(levels)], 'bias': lambda: np.full(len(so), b0), 'history': lambda: Ho @ w[-2:]}

        def err(on):
            z = sum((parts[k]() for k in on), np.zeros(len(so)))
            p = 1 / (1 + np.exp(-z)); return np.mean(np.where(cr, 1 - p, p)[nz])
        E = {frozenset(c): err(c) for r in range(4) for c in combinations(parts, r)}
        row = dict(subject=m, eid=e, date=x.date.iloc[0], err_none=E[frozenset()], err_full=E[frozenset(parts)],
                   err_obs=np.mean((ch[ok] != cr)[nz]))
        names = list(parts); n = len(names)
        for k in names:
            phi = 0.
            others = [o for o in names if o != k]
            for r in range(n):
                for c in combinations(others, r):
                    wgt = factorial(r) * factorial(n - r - 1) / factorial(n)
                    phi += wgt * (E[frozenset(c) | {k}] - E[frozenset(c)])
            row[f'shap_{k}'] = phi
        rows.append(row)
    return rows


def error_shapley(n_jobs=12, overwrite=False):
    f = OUT / 'error_shapley.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    R = pd.DataFrame([r for rr in Parallel(n_jobs=n_jobs)(delayed(_shapley_one)(m) for m in lm._mice().index) for r in rr])
    R['day'] = R.groupby('subject').date.rank(method='dense').astype(int)
    R.to_parquet(f)
    return R

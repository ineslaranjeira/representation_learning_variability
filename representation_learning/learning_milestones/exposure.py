"""
Exposure vs efficiency: does a mouse reach a learning milestone in fewer days because it gets more experience per day
(exposure), or because it needs less experience (efficiency)? Analysis in 7_exposure_vs_efficiency.ipynb.

Per mouse, over the training dates strictly before the milestone day, the identity

    log days = log rewards_needed - log trials_per_day - log accuracy        (accuracy = rewards / trials)

splits the time to a milestone into how many rewards the mouse needed and how fast it collected them. Because the
identity is exact, OLS slopes on any predictor x add up the same way:
    slope(log days ~ x) = slope(log rewards_needed ~ x) - slope(log trials/day ~ x) - slope(log accuracy ~ x)

    to_milestone(R, MD, m, start_day=1)   per mouse: days, trials, rewards, hours on training days start_day ..
                                 (milestone day - 1) (R = iti_ratio.reward_days(), MD = milestones.milestone_days());
                                 mice with < 20 rewards left out. start_day=2 keeps day 1 out of the outcome window, so
                                 a day-1 predictor and the outcome share no data
    log_terms(A)                 the four log terms of the identity
    decompose(A, x, groups=None, covariates=None, rank_x=False, n_boot=2000)   slopes of each term on z-scored x,
                                 95 % bootstrap CI over mice. groups (e.g. lab) -> every term, x and covariates centred
                                 within group first. covariates (DataFrame, numeric, index = mouse) -> multiple
                                 regression, the slope on x at fixed covariates. rank_x -> x replaced by its normal
                                 scores (rank-based: extreme mice lose their leverage). The outcomes stay in logs and
                                 the fit stays linear in them, so the slopes still add up exactly in every variant
"""
import numpy as np
import pandas as pd

TERMS = {'days': 'log days', 'needed': 'log rewards needed', 'tpd': 'log trials / day', 'acc': 'log accuracy'}


def to_milestone(R, MD, m, start_day=1):
    d = R[(R.day < R.subject.map(MD[m])) & (R.day >= start_day)]
    g = d.groupby('subject')
    A = pd.DataFrame(dict(days=g.size(), trials=g.n_trials.sum(), rewards=g.n_rewards.sum(),
                          hours=g.duration.sum() / 3600))
    return A[A.rewards >= 20]


def log_terms(A):
    return pd.DataFrame(dict(days=np.log(A.days), needed=np.log(A.rewards), tpd=np.log(A.trials / A.days),
                             acc=np.log(A.rewards / A.trials)), index=A.index)


def _slopes(Z, cov_cols):
    X = np.column_stack([np.ones(len(Z)), Z.x.to_numpy()] + [Z[c].to_numpy() for c in cov_cols])
    Y = Z[list(TERMS)].to_numpy()
    return np.linalg.lstsq(X, Y, rcond=None)[0][1]


def decompose(A, x, groups=None, covariates=None, rank_x=False, n_boot=2000, seed=0):
    """-> DataFrame (term x [slope, lo, hi]) plus attribute n. Slopes per SD of x (or per SD of its normal scores)."""
    from scipy.stats import norm
    Z = log_terms(A)
    Z['x'] = x.reindex(A.index)
    cov_cols = []
    if covariates is not None:
        C = covariates.reindex(A.index)
        cov_cols = [f'cov_{c}' for c in C.columns]
        Z[cov_cols] = C.to_numpy(float)
    Z = Z.dropna()
    if rank_x:
        Z['x'] = norm.ppf((Z.x.rank() - .5) / len(Z))
    if groups is not None:
        gr = groups.reindex(Z.index).to_numpy()
        Z = Z - Z.groupby(gr).transform('mean')
    Z['x'] = (Z.x - Z.x.mean()) / Z.x.std()
    est = _slopes(Z, cov_cols)
    rng = np.random.default_rng(seed)
    bs = np.array([_slopes(Z.iloc[rng.integers(0, len(Z), len(Z))], cov_cols) for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    out = pd.DataFrame(dict(slope=est, lo=lo, hi=hi), index=list(TERMS))
    out.attrs['n'] = len(Z)
    return out

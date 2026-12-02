"""
Predict a mouse's learning speed from its FIRST training session (representation_learning/speed_prediction/).

Features (one row per mouse, its first training session; same encoding as representation_learning/tensor/):
    states      share of the session's time in each movement state: still + the 14 wheel-movement types
                (K = 15 clusters, 12 merged into 9; 50 ms bins)                                         15 features
    contexts    the same shares within each perceivable context: stimulus on screen or not x time since the last
                feedback (0-1, 1-2, 2-4, > 4 s) x its outcome (13 contexts that occur)                  13 x 15
    lab         one-hot lab (baseline: how much lab alone predicts)
    task        session-1 task measures (baseline): trials, fraction correct, median reaction time (log),
                fraction of trials with a choice
Shares enter as sqrt(share) (variance-stabilising for proportions); context cells with < MIN_S seconds are filled with
the training fold's mean. Target: log(training days) (paper-individuality/learning_prediction/training_time_05-05-2026; values of exactly
0 or 1 dropped as elsewhere).

Model: ridge regression, alpha chosen by inner leave-one-out (RidgeCV) inside each outer fold; features z-scored on the
training fold. Outer CV: leave-one-mouse-out, and leave-one-lab-out (stricter). Score: Spearman / Pearson r and R^2
of the out-of-fold predictions. Null: the whole CV repeated with the target permuted across mice, and permuted within
lab.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'tensor', RL / 'syllables', RL / 'wheel_segmentation'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import tensor_b as tb                   # noqa: E402  occupancy per session x context x state
import wheel_segmentation as wseg       # noqa: E402
import syllable_learning as sl          # noqa: E402  learning_speed, mouse_lab

MIN_S = 2.0
ALPHAS = np.logspace(-2, 4, 25)


def session1_table():
    """First training session of every mouse: occupancy seconds (contexts x states) + metadata."""
    X, S = tb.build()                                   # coarse contexts (4 time-since-feedback bins)
    first = S.groupby('mouse').order.idxmin()
    return X[first.values], S.loc[first.values].reset_index(drop=True)


def features(X1, S1):
    """-> dict name -> DataFrame (mice x features), NaN where a context cell has < MIN_S s."""
    mice = S1.mouse.values
    tot_state = X1.sum(1)
    states = pd.DataFrame(np.sqrt(tot_state / tot_state.sum(1, keepdims=True)), index=mice,
                          columns=[f'share {s}' for s in tb.STATES])
    ctx_t = X1.sum(2, keepdims=True)
    sh = np.where(ctx_t >= MIN_S, np.sqrt(np.divide(X1, ctx_t, out=np.zeros_like(X1), where=ctx_t > 0)), np.nan)
    keep = (ctx_t[:, :, 0] >= MIN_S).mean(0) > .5        # contexts present in most first sessions
    cols = [f'{c} :: {s}' for c, k in zip(tb.CONTEXTS, keep) if k for s in tb.STATES]
    contexts = pd.DataFrame(sh[:, keep].reshape(len(mice), -1), index=mice, columns=cols)
    lab = sl.mouse_lab().reindex(mice).fillna('unknown')
    lab_oh = pd.get_dummies(lab).astype(float)
    lab_oh.index = mice
    return dict(states=states, contexts=contexts, lab=lab_oh, task=task_measures(S1))


def task_measures(S1):
    rows = []
    for r in S1.itertuples():
        tr = pd.read_parquet(wseg.ws._dm_path(r.mouse, r.eid) / f'trials_{r.eid}_{r.mouse}')
        rt = (tr.firstMovement_times - wseg.wmc.stim_times(tr)).to_numpy(float)
        rt = rt[(rt > 0) & (rt < 60)]
        rows.append(dict(mouse=r.mouse, log_trials=np.log(len(tr)), frac_correct=(tr.feedbackType > 0).mean(),
                         log_rt=np.log(np.median(rt)) if len(rt) else np.nan, frac_choice=(tr.choice != 0).mean()))
    return pd.DataFrame(rows).set_index('mouse')


def _fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import RidgeCV
    mu = np.nanmean(Xtr, 0)
    Xtr = np.where(np.isnan(Xtr), mu, Xtr); Xte = np.where(np.isnan(Xte), mu, Xte)
    sd = Xtr.std(0); sd[sd == 0] = 1
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    m = RidgeCV(alphas=ALPHAS).fit(Xtr, ytr)
    return m.predict(Xte)


def cv_predict(F, y, groups):
    """Out-of-fold predictions; one fold per unique value of `groups` (mouse -> LOO, lab -> leave-one-lab-out)."""
    X = F.to_numpy(float)
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        pred[te] = _fit_predict(X[~te], y[~te], X[te])
    return pred


def score(y, pred):
    from scipy.stats import spearmanr, pearsonr
    return dict(spearman=spearmanr(y, pred)[0], pearson=pearsonr(y, pred)[0],
                R2=1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def permutation_null(F, y, groups, n_perm=500, within=None, seed=0, n_jobs=12):
    """Spearman of out-of-fold predictions with the target permuted (across all mice, or within `within` groups)."""
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_perm):
        if within is None:
            perms.append(rng.permutation(y))
        else:
            yp = y.copy()
            for g in np.unique(within):
                w = np.flatnonzero(within == g)
                yp[w] = rng.permutation(y[w])
            perms.append(yp)
    def one(yp):
        return score(yp, cv_predict(F, yp, groups))['spearman']
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(yp) for yp in perms))


def kfold_groups(n, k=10, seed=0):
    """Random k-fold assignment (one group label per mouse); repeated with different seeds."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n) % k)


def cv_repeated(F, y, k=10, repeats=10, seed=0):
    """Mean Spearman over `repeats` random k-fold splits (less affected than leave-one-out by the negative bias of
    out-of-fold predictions when there is no signal)."""
    return float(np.mean([score(y, cv_predict(F, y, kfold_groups(len(y), k, seed + r)))['spearman'] for r in range(repeats)]))


def permutation_null_repeated(F, y, n_perm=300, within=None, k=10, repeats=3, seed=0, n_jobs=12):
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_perm):
        if within is None:
            perms.append(rng.permutation(y))
        else:
            yp = y.copy()
            for g in np.unique(within):
                w = np.flatnonzero(within == g)
                yp[w] = rng.permutation(y[w])
            perms.append(yp)
    return np.array(Parallel(n_jobs=n_jobs)(delayed(cv_repeated)(F, yp, k, repeats, seed) for yp in perms))


def session1_trial_metrics(S1):
    """Per mouse, from its first training session: trial count, median reaction time (first movement - stimulus),
    median trial elongation (goCue - quiescencePeriod - trial start: how much longer than planned the quiescence period
    lasted, as segmentation_functions defines it), fraction correct (reference), and wheel-movement vigour from the
    movements inside trials: median peak speed and the 25 / 50 / 75th percentiles of mean speed (wheel_segmentation
    labels + load_mean_speeds, fixed-threshold intervals)."""
    L = wseg.load_labels((15,), c=wseg.cohort().query('eid in @S1.eid'))
    L = L[L.trial >= 0].merge(wseg.load_mean_speeds(), on=['eid', 'movement'], how='left')
    mv = L.groupby('eid').agg(peak_median=('peak', 'median'), speed_q25=('mean_speed', lambda v: v.quantile(.25)),
                              speed_q50=('mean_speed', 'median'), speed_q75=('mean_speed', lambda v: v.quantile(.75)))
    rows = []
    for r in S1.itertuples():
        tr = pd.read_parquet(wseg.ws._dm_path(r.mouse, r.eid) / f'trials_{r.eid}_{r.mouse}')
        rt = (tr.firstMovement_times - wseg.wmc.stim_times(tr)).to_numpy(float)
        rt = rt[(rt > 0) & (rt < 60)]
        el = (tr.goCue_times - tr.quiescencePeriod - tr.intervals_0).to_numpy(float)
        el = el[np.isfinite(el)]
        rows.append(dict(mouse=r.mouse, eid=r.eid, trial_count=len(tr),
                         reaction_time=np.median(rt) if len(rt) else np.nan,
                         elongation=np.median(el) if len(el) else np.nan,
                         frac_correct=(tr.feedbackType > 0).mean()))
    out = pd.DataFrame(rows).set_index('eid').join(mv).reset_index().set_index('mouse')
    return out.drop(columns='eid')

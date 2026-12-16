"""
Pan dataset (dopamine/pan/): the paper's day-0 analysis re-implemented in Python, following its code
(github YSanchezAraujo/PRE_VIS_DA_CURR_BIO: alex_figure_1_4_supp_1/download_data.py, pipeline/base/preprocess.jl,
design_matrix.jl, encoding_model.jl, day0_run_encoding_model.jl, figures/figure_3d_to_h.jl, beh_model.stan).

    signal_paper(eid)      as download_data.py + preprocess.jl: 470 nm rows with include == True FIRST, then
                           photobleaching correction dF/F against a centred rolling mean of 60 s (window in samples =
                           60 x frame rate), then resampled to 50 Hz and z-scored per region; times > 0 only (day 0)
    day0_kernels(eid, subject)   encoding model of day0_run_encoding_model.jl: one kernel per stimulus side x contrast
                           (6.25 / 12.5 / 25 / 100 %), 1 s (50 bins) from stimulus onset (goCue), 16 raised-cosine
                           basis functions (make_cosine_basis_linear), fitted only on the 1-s stimulus windows
                           (truncate_design_matrix_day0) with Bayesian ridge (bayes_ridge ~ sklearn BayesianRidge);
                           summary per kernel = its L2 norm over time. -> norms[region][side][contrast]
    contrast_modulation    figure_3d_to_h.jl: day-0 DMS CONTRA kernel norm at 100 % minus at 6.25 % ("conmod")
    daily_weights(subject) behaviour per training day: the paper fits a hierarchical Bayesian logistic model (STAN:
                           bias, tanh-transformed left / right contrast, exponential choice-history kernel; per-session
                           weights with a shared multivariate prior). Here: per-day L2-regularised logistic regression with
                           the same predictors (bias, left, right contrast, choice-history kernel with alpha fixed), weights
                           signed so that positive = correct use of that side
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import panvazquez as pv          # noqa: E402

FS = 50.
WINDOW = 50
NFUNC = 16
CONTRASTS = [0.0625, 0.125, 0.25, 1.]


def signal_paper(eid, window_s=60., day0=True):
    a = pv.DATA / 'alf' / eid
    x = pd.read_parquet(a / 'photometry.signal.pqt')
    roi = pd.read_parquet(a / 'photometryROI.locations.pqt')
    x = x[(x.wavelength == 470) & x.include.astype(bool)].reset_index(drop=True)
    fr = round(1 / np.diff(x.times.to_numpy()).mean())
    t = x.times.to_numpy()
    grid = np.arange(t[0], t[-1], 1 / FS)
    out = pd.DataFrame(dict(times=grid))
    for r, reg in roi.brain_region.items():
        v = x[r].astype(float)
        F = v.rolling(int(window_s * fr), center=True).mean()
        d = ((v - F) / F).to_numpy()
        ok = np.isfinite(d)
        g = np.interp(grid, t[ok], d[ok])
        out[reg] = (g - g.mean()) / g.std()
    if day0:
        out = out[out.times > 0].reset_index(drop=True)
    return out


def cosine_basis(nB=NFUNC, window=WINDOW):
    peaks = np.linspace(1, window, nB); dc = peaks[1] - peaks[0]
    tg = np.arange(1, window + 1)[:, None]
    return (np.cos(np.clip((tg - peaks[None]) * np.pi / dc / 2, -np.pi, np.pi)) + 1) / 2   # (window, nB)


def day0_kernels(eid, subject):
    from sklearn.linear_model import BayesianRidge
    sig = signal_paper(eid)
    tr = pd.read_parquet(pv.DATA / 'alf' / eid / '_ibl_trials.table.pqt')
    t = sig.times.to_numpy()
    st = tr.goCue_times.to_numpy()
    keep = np.isfinite(st) & (st > t[0])
    tr, st = tr[keep].reset_index(drop=True), st[keep]
    idx = np.searchsorted(t, st)                    # first sample at or after the event (findfirst(t .>= event))
    ok = idx < len(t)
    tr, idx = tr[ok].reset_index(drop=True), idx[ok]
    B = cosine_basis()
    n = len(t)
    cols = []
    for side, c in (('right', tr.contrastRight.to_numpy()), ('left', tr.contrastLeft.to_numpy())):
        for v in CONTRASTS:
            onsets = idx[np.isclose(c, v)]
            F = np.zeros((n, WINDOW))
            for lag in range(WINDOW):
                i = onsets + lag
                F[i[i < n], lag] = 1.
            cols.append(F @ B)
    X = np.hstack(cols)
    rows = np.unique(np.concatenate([np.arange(i, min(i + WINDOW, n)) for i in idx]))   # stimulus windows only
    out = {}
    for reg in ('NAcc', 'DMS', 'DLS'):
        m = BayesianRidge(fit_intercept=True).fit(X[rows], sig[reg].to_numpy()[rows])
        W = m.coef_.reshape(2 * len(CONTRASTS), NFUNC)
        K = W @ B.T                                     # (8, window): kernels in time
        out[reg] = {side: {v: float(np.linalg.norm(K[k * len(CONTRASTS) + j])) for j, v in enumerate(CONTRASTS)}
                    for k, side in enumerate(('right', 'left'))}
        out[reg]['kernels'] = K
        out[reg]['r2'] = float(m.score(X[rows], sig[reg].to_numpy()[rows]))
    return out


def contrast_modulation(norms, subject, region='DMS'):
    side = pv.contra_side(subject, region)
    return norms[region][side][1.] - norms[region][side][0.0625]


def _choice_kernel(choice, alpha=.3):
    k = np.zeros(len(choice))
    for i in range(len(choice) - 1):
        k[i + 1] = k[i] + alpha * (choice[i] - k[i])
    return k


def daily_weights(subject, max_day=20, C=1.0, coh=np.log1p(np.exp(-2.))):
    """Per training day: bias, left and right stimulus weights (positive = correct use), choice-history weight.
    Contrast transform tanh(coh * c) / tanh(coh) as beh_model.stan (coh = softplus(-2), the prior mean)."""
    from sklearn.linear_model import LogisticRegression
    s = pv.sessions(); s = s[(s.subject == subject) & (s.training_day <= max_day)]
    rows = []
    for d, g in s.groupby('training_day'):
        T = pd.concat([pd.read_parquet(pv.DATA / 'alf' / e / '_ibl_trials.table.pqt') for e in g.eid])
        T = T[np.isfinite(T.firstMovement_times) & (T.choice != 0)]
        if len(T) < 30:
            continue
        f = lambda c: np.tanh(coh * np.nan_to_num(c)) / np.tanh(coh)
        ch = T.choice.to_numpy()                       # IBL +1 reports LEFT, -1 RIGHT
        X = np.c_[f(T.contrastLeft), f(T.contrastRight), _choice_kernel(ch)]
        y = (ch == 1).astype(int)                      # 1 = reported left
        m = LogisticRegression(C=C).fit(X, y)
        rows.append(dict(subject=subject, day=d, bias_left=m.intercept_[0], w_left=m.coef_[0][0], w_right=-m.coef_[0][1],
                         w_history=m.coef_[0][2], n=len(T)))
    return pd.DataFrame(rows)


def day_split3(d):
    return np.where(d < 8, 1, np.where(d < 15, 2, 3))


# ------------------------------------------------------------------------------------------------
# Smoothly drifting daily weights (instead of the paper's STAN hierarchy)
# ------------------------------------------------------------------------------------------------
def _trials_days(subject, max_day=20, coh=np.log1p(np.exp(-2.))):
    s = pv.sessions(); s = s[(s.subject == subject) & (s.training_day <= max_day)]
    Xs, ys, ds = [], [], []
    for d, g in s.groupby('training_day'):
        T = pd.concat([pd.read_parquet(pv.DATA / 'alf' / e / '_ibl_trials.table.pqt') for e in g.eid])
        T = T[np.isfinite(T.firstMovement_times) & (T.choice != 0)]
        if not len(T):
            continue
        f = lambda c: np.tanh(coh * np.nan_to_num(c)) / np.tanh(coh)
        ch = T.choice.to_numpy()
        Xs.append(np.c_[np.ones(len(T)), f(T.contrastLeft), -f(T.contrastRight), _choice_kernel(ch)])
        ys.append((ch == 1).astype(float)); ds.append(np.full(len(T), d))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ds)


def smooth_weights(subject, lam=None, lams=(1, 3, 10, 30, 100, 300), ridge=1e-2, max_day=20, seed=0):
    """Logistic regression with one weight vector per training day (bias, left, right, choice history; left / right
    signed so that positive = correct use) and a random-walk penalty lam * sum_d ||w_d - w_{d-1}||^2 (+ a small
    ridge): daily weights that drift smoothly, the role the shared prior plays in the paper's STAN model. lam is chosen
    by 5-fold cross-validated log-likelihood over trials when not given. -> (DataFrame day x weights, lam)."""
    from scipy.optimize import minimize
    X, y, d = _trials_days(subject, max_day)
    days = np.unique(d); di = np.searchsorted(days, d); D, P = len(days), X.shape[1]

    def fit(Xf, yf, dif, lam):
        def f(w):
            W = w.reshape(D, P)
            z = np.einsum('ij,ij->i', Xf, W[dif])
            ll = np.sum(yf * z - np.logaddexp(0, z))
            dW = np.diff(W, axis=0)
            obj = -ll + lam * np.sum(dW ** 2) + ridge * np.sum(W ** 2)
            p = 1 / (1 + np.exp(-z))
            g = np.zeros((D, P))
            np.add.at(g, dif, -(yf - p)[:, None] * Xf)
            g[1:] += 2 * lam * dW; g[:-1] -= 2 * lam * dW
            g += 2 * ridge * W
            return obj, g.ravel()
        return minimize(f, np.zeros(D * P), jac=True, method='L-BFGS-B').x.reshape(D, P)

    if lam is None:
        rng = np.random.default_rng(seed); fold = rng.integers(0, 5, len(y)); score = {}
        for l in lams:
            ll = 0.
            for k in range(5):
                tr, te = fold != k, fold == k
                W = fit(X[tr], y[tr], di[tr], l)
                z = np.einsum('ij,ij->i', X[te], W[di[te]])
                ll += np.sum(y[te] * z - np.logaddexp(0, z))
            score[l] = ll
        lam = max(score, key=score.get)
    W = fit(X, y, di, lam)
    return pd.DataFrame(W, columns=['bias_left', 'w_left', 'w_right', 'w_history']).assign(subject=subject, day=days), lam

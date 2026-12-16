"""
Runners for the dynamic GLM-HMM (Cuturela, Pillow et al. 2024; code in dynamic_glmhmm/, see PROVENANCE.md), following
their fitting procedure (fit_cluster_*.py) but called locally on our mice through dglmhmm_adapter.

    fit_many(mice, Ks)             quick fits with fixed sigma / alpha (dglmhmm_adapter.fit_mouse), in parallel
    global_standard(mice, K)       standard GLM-HMM on the mice pooled (several random inits; best kept): initialisation
                                   of the per-mouse partial fits, as their fit_cluster_standardGLMHMM_all.py
    partial_cv(mouse, K, fold)     their fit_eval_CV_partial_model over SIGMAS (first = standard GLM-HMM), one CV fold
    choose_sigma(mice, K)          sigma with the best held-out log-likelihood, averaged over mice and folds
    dynamic_cv(mouse, K, fold, i)  their fit_eval_CV_dynamic_model over ALPHAS, initialised from the partial fit with SIGMAS[i]
    cv_search(mice, Ks)            all of the above in order, cached in OUT / 'cv'

    python run_fits.py --stage cv --n-jobs 9          the cross-validated search on the subset (subset())
    python run_fits.py --stage quick --n-jobs 3       fixed-setting fits of the example mice (examples())
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import argparse
import numpy as np
import pandas as pd
import dglmhmm_adapter as da

CODE = da.CODE
CV = da.OUT / 'cv'
FOLDS = 5
SIGMAS = [10 ** x for x in np.arange(-3, 1, .5)] + [10 ** x for x in np.arange(1, 4, 1.)]   # as their fit_cluster_partialGLMHMM.py
CHOSEN = dict(K=2, sigma=1., alpha=2., tag='_cv')    # from cv_search on subset() (3_cv_search.ipynb)
ALPHAS = [2 * 10 ** x for x in np.arange(-1, 6, .5)]                                       # as their fit_cluster_dynamicGLMHMM.py
P_TANH = 5


def subset(n_per_q=5, seed=0):
    """n mice per learning-speed quartile (learners), at random."""
    g = ms_speed()
    have = set(da.ms.wc.cohort().mouse)
    rng = np.random.default_rng(seed)
    return [str(m) for q in da.ms.SPEED_QS for m in sorted(rng.choice(sorted(set(g[g == q].index) & have), n_per_q, replace=False))]


def examples(seed=1):
    """10 example mice: 2 per quartile from the CV subset + 2 non-learners."""
    g = ms_speed()
    sub = subset()
    rng = np.random.default_rng(seed)
    out = []
    for q in da.ms.SPEED_QS:
        pool = [m for m in sub if g[m] == q]
        out += list(rng.choice(pool, 2, replace=False))
    nl = sorted(set(g[g == 'nonlearner'].index) & set(da.ms.wc.cohort().mouse))
    out += list(rng.choice(nl, 2, replace=False))
    return [str(m) for m in out]


def ms_speed():
    return da.ms.speed_groups().dropna()


# ---------------------------------------------------------------------------------------------------------------------
def fit_many(mice, Ks=(2, 3), n_jobs=3, **kw):
    from joblib import Parallel, delayed
    def one(m, K):
        import dglmhmm_adapter as d
        t = __import__('time').time()
        try:
            d.fit_mouse(m, K=K, **kw)
            return m, K, 'ok', __import__('time').time() - t
        except Exception as ex:                   # noqa: BLE001
            return m, K, f'{type(ex).__name__}: {ex}'[:200], 0.
    return Parallel(n_jobs=n_jobs)(delayed(one)(m, K) for m in mice for K in Ks)


def _design(mouse):
    x, y, sessInd, cs, rt, df = da.design(mouse, pTanh=P_TANH)
    return x, y.astype(int), list(sessInd)


def global_standard(mice, K, n_init=3, maxiter=250, overwrite=False):
    f = CV / f'global_standard_K{K}.npz'
    if f.exists() and not overwrite:
        return dict(np.load(f))
    sys.path.insert(0, str(CODE))
    import dynamic_glmhmm
    xs, ys, sess = [], [], [0]
    for m in mice:
        x, y, s = _design(m)
        xs.append(x); ys.append(y); sess += [i + sess[-1] for i in s[1:]]
    x, y = np.concatenate(xs), np.concatenate(ys)
    N, D = x.shape
    best = None
    for init in range(n_init):
        np.random.seed(init)
        mdl = dynamic_glmhmm.dynamic_GLMHMM(N, K, D, 2)
        present = np.ones(N).astype(int)
        P0, pi0, W0 = mdl.generate_param(sessInd=sess, transitionDistribution=['dirichlet', (5, 1)],
                                         weightDistribution=['uniform', (-4, 4)], model_type='standard')
        P, pi, W, _ = mdl.fit(x, y, present, initP=P0, initpi=pi0, initW=W0, sigma=np.ones((K, D)), sessInd=sess,
                              maxIter=maxiter, tol=1e-4, L2penaltyW=1, priorDirP=[10, 1], model_type='standard', fit_init_states=False)
        _, ll, _ = mdl.evaluate(x, y, sess, present, P, pi, W)
        if best is None or ll > best['ll']:
            best = dict(P=P[np.asarray(sess[:-1])], pi=pi, W=W[np.asarray(sess[:-1])], ll=ll, init=init)
    CV.mkdir(parents=True, exist_ok=True)
    np.savez(f, **best)
    return best


def partial_cv(mouse, K, fold, overwrite=False):
    f = CV / f'{mouse}_partial_K{K}_fold{fold}.npz'
    if f.exists() and not overwrite:
        return 'cached'
    sys.path.insert(0, str(CODE))
    from analysis_utils import split_data, fit_eval_CV_partial_model
    x, y, sessInd = _design(mouse)
    tr, te = split_data(len(y), sessInd, folds=FOLDS, blocks=10, random_state=1)
    g = global_standard(None, K)
    allP, allpi, allW, trainLl, testLlS, testLl, testAcc = fit_eval_CV_partial_model(
        K, x, y, sessInd, tr[fold], te[fold], sigmaList=SIGMAS, maxiter=300, glmhmmW=g['W'], glmhmmP=g['P'], glmhmmpi=g['pi'],
        L2penaltyW=0, priorDirP=[10, 1], fit_init_states=False)
    s0 = np.asarray(sessInd[:-1])
    np.savez(f, allP=allP[:, s0], allpi=allpi, allW=allW[:, s0], testLl=testLl, testLlSessions=testLlS, testAccuracy=testAcc,
             sessInd=np.asarray(sessInd))
    return 'ok'


def choose_sigma(mice, K):
    """Index into [standard] + SIGMAS (0 = standard) with the best mean held-out log-likelihood gain over the standard model."""
    L = np.array([[np.load(CV / f'{m}_partial_K{K}_fold{fo}.npz')['testLl'] for fo in range(FOLDS)] for m in mice])
    gain = (L - L[..., :1]).mean((0, 1))
    return int(np.argmax(gain[1:]) + 1), gain


def dynamic_cv(mouse, K, fold, sigma_ind, overwrite=False):
    f = CV / f'{mouse}_dynamic_K{K}_fold{fold}.npz'
    if f.exists() and not overwrite:
        return 'cached'
    sys.path.insert(0, str(CODE))
    from analysis_utils import split_data, fit_eval_CV_dynamic_model
    from utils import reshape_parameters_session_to_trials
    x, y, sessInd = _design(mouse)
    tr, te = split_data(len(y), sessInd, folds=FOLDS, blocks=10, random_state=1)
    p = np.load(CV / f'{mouse}_partial_K{K}_fold{fold}.npz')
    W, _ = reshape_parameters_session_to_trials(p['allW'][sigma_ind], p['allP'][sigma_ind], sessInd)
    gP = p['allP'][sigma_ind, 0]
    gP = gP / gP.sum(1, keepdims=True)            # their M-step leaves rows summing to ~0.99; their dynamic fit requires 1 +- 1e-3
    allP, allpi, allW, trainLl, testLlS, testLl, testAcc = fit_eval_CV_dynamic_model(
        K, x, y, sessInd, tr[fold], te[fold], alphaList=ALPHAS, maxiter=200, partial_glmhmmW=W, globalP=gP,
        partial_glmhmmpi=None, bestSigma=SIGMAS[sigma_ind - 1], L2penaltyW=0, fit_init_states=False)
    s0 = np.asarray(sessInd[:-1])
    np.savez(f, allP=allP[:, s0], allW=allW[:, s0], testLl=testLl, testLlSessions=testLlS, testAccuracy=testAcc,
             sessInd=np.asarray(sessInd), sigma_ind=sigma_ind)
    return 'ok'


def cv_search(mice, Ks=(2, 3), n_jobs=9):
    from joblib import Parallel, delayed
    log = []
    for K in Ks:                                   # pooled standard fits (one per K, inits in sequence)
        global_standard(mice, K)
        print('global standard done, K =', K, flush=True)
    jobs = [(m, K, fo) for K in Ks for m in mice for fo in range(FOLDS)]
    log += Parallel(n_jobs=n_jobs, verbose=5)(delayed(partial_cv)(m, K, fo) for m, K, fo in jobs)
    for K in Ks:
        si, gain = choose_sigma(mice, K)
        print(f'K = {K}: best sigma index {si} (sigma = {SIGMAS[si - 1]:.3g}); mean held-out gain per trial:', np.round(gain, 4), flush=True)
        np.save(CV / f'best_sigma_K{K}.npy', si)
    log += Parallel(n_jobs=n_jobs, verbose=5)(delayed(dynamic_cv)(m, K, fo, int(np.load(CV / f'best_sigma_K{K}.npy')))
                                              for m, K, fo in jobs)
    return log


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['cv', 'quick', 'chosen', 'all'], required=True)
    ap.add_argument('--n-jobs', type=int, default=9)
    a = ap.parse_args()
    if a.stage == 'quick':
        ex = examples()
        print('example mice:', ex, flush=True)
        for r in fit_many(ex, n_jobs=a.n_jobs):
            print(r, flush=True)
    elif a.stage in ('chosen', 'all'):
        c = dict(CHOSEN); K = c.pop('K')
        mice = examples() if a.stage == 'chosen' else [str(m) for m in da.ms.speed_groups().dropna().index]
        print(len(mice), 'mice', flush=True)
        for r in fit_many(mice, Ks=(K,), n_jobs=a.n_jobs, **c):
            print(r, flush=True)
    else:
        sub = subset()
        print('CV subset:', sub, flush=True)
        CV.mkdir(parents=True, exist_ok=True); pd.Series(sub, name='mouse').to_csv(CV / 'cv_subset.csv', index=False)
        cv_search(sub, n_jobs=a.n_jobs)

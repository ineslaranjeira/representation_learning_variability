"""
Adapter between our learning-cohort trial tables and the dynamic GLM-HMM of Cuturela, Pillow et al. (bioRxiv 2024,
https://doi.org/10.1101/2024.11.30.626182), code in the `dynamic_glmhmm/` submodule (see PROVENANCE.md). Nothing here
changes their model; it only prepares inputs in their format and calls their class.

    mouse_table(mouse)        all cohort training sessions of a mouse (>= 50 trials with a response), in date order, in their dataframe format
                              (subject, date, session, contrastLeft/Right with 0 for absent, choice 0/1 = left/right,
                              correctSide 0/1, RT); no-response trials dropped (as in Ashwood et al. 2022)
    design(mouse)             x (bias, tanh-transformed z-scored signed contrast, previous choice, previous correct side), y,
                              session start indices: their io_utils.get_mouse_design on mouse_table(mouse)
    fit_three_stages(...)     standard -> partial (sigma) -> dynamic (alpha) GLM-HMM, as their demo, timed
"""
import sys
import time
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
CODE = HERE / 'dynamic_glmhmm' / 'code'
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parent / 'learning_milestones'))
import milestones as ms                         # noqa: E402  (learning_milestones: cohort, trial tables)


def mouse_table(mouse, min_trials=50):
    c = ms.wc.cohort()
    c = c[c.mouse == mouse].sort_values('order')
    rows = []
    for r in c.itertuples():
        try:
            tr = ms.session_trials(mouse, r.eid)
        except Exception:                       # noqa: BLE001
            continue
        tr = tr[tr.choice.isin([-1, 1])]
        if len(tr) < min_trials:              # their CV split needs >= (folds - 1) x 10 trials per session
            continue
        rows.append(pd.DataFrame({
            'subject': mouse, 'date': str(r.date), 'session': int(r.order), 'eid': r.eid,
            'contrastLeft': tr.contrastLeft.fillna(0).to_numpy(float), 'contrastRight': tr.contrastRight.fillna(0).to_numpy(float),
            # IBL choice -1 = the response for a RIGHT stimulus (wheel turned so the right stimulus reaches the centre)
            'choice': (tr.choice == -1).astype(int).to_numpy(),
            'correctSide': tr.contrastRight.notna().astype(int).to_numpy(),
            'RT': (tr.firstMovement_times - tr.stim_times).to_numpy(float)}))
    return pd.concat(rows, ignore_index=True)


def design(mouse, pTanh=5):
    import io_utils
    df = mouse_table(mouse)
    x, y, sessInd, correctSide, rt = io_utils.get_mouse_design(df, subject=mouse, sessStop=None, signedStimulus=True, pTanh=pTanh)
    return x, y, sessInd, correctSide, rt, df


def fit_three_stages(x, y, sessInd, K=2, sigma=10 ** 0.5, alpha=200., maxIter=200, tol=1e-4, seed=0):
    """Their demo procedure on all trials (no cross-validation): standard from a random initialisation, partial
    initialised from it, dynamic initialised from partial. Returns the fits and the time of each stage (s)."""
    import dynamic_glmhmm
    np.random.seed(seed)
    N, D = x.shape
    m = dynamic_glmhmm.dynamic_GLMHMM(N, K, D, 2)
    present = np.ones(N)
    out, t = {}, {}
    t0 = time.time()
    initP, initpi, initW = m.generate_param(sessInd=sessInd, transitionDistribution=['dirichlet', (5, 1)],
                                            weightDistribution=['uniform', (-2, 2)], model_type='standard')
    out['standard'] = m.fit(x, y, present, initP=initP, initpi=initpi, initW=initW, sigma=np.ones((K, D)), sessInd=sessInd,
                            maxIter=maxIter, tol=tol, priorDirP=[10, 1], model_type='standard')
    t['standard'] = time.time() - t0; t0 = time.time()
    P, pi, W, _ = out['standard']
    out['partial'] = m.fit(x, y, present, initP=P, initpi=pi, initW=W, sigma=np.ones((K, D)) * sigma, sessInd=sessInd,
                           maxIter=maxIter, tol=tol, priorDirP=[10, 1], model_type='partial')
    t['partial'] = time.time() - t0; t0 = time.time()
    P, pi, W, _ = out['partial']
    P = P / P.sum(-1, keepdims=True)              # their M-step leaves rows summing to ~0.99; their dynamic fit requires 1 +- 1e-3
    out['dynamic'] = m.fit(x, y, present, initP=P, initpi=pi, initW=W, sigma=np.ones((K, D)) * sigma, alpha=alpha, A=P[0],
                           sessInd=sessInd, maxIter=maxIter, tol=tol, priorDirP=None, model_type='dynamic')
    t['dynamic'] = time.time() - t0
    return out, t, m


OUT = ms._co.OUT / 'glmhmm'                       # data/training/learning_cohort/glmhmm


def fit_mouse(mouse, K=2, sigma=10 ** 0.5, alpha=200., maxIter=300, tol=1e-4, seed=0, overwrite=False, tag=''):
    """Fit (standard -> partial -> dynamic) for one mouse on all its trials and cache the result:
    per-session weights / transitions of each stage, per-trial posterior state probabilities (dynamic model, states
    ordered by stimulus weight: state 0 = highest), per-trial table (session, choice, correct side, RT), stage times.
    OUT / <mouse>_K<K><tag>.npz + .pqt (tag distinguishes settings, e.g. '_cv' = cross-validated choice)"""
    f = OUT / f'{mouse}_K{K}{tag}.npz'
    if f.exists() and not overwrite:
        z = dict(np.load(f, allow_pickle=True))
        return z, pd.read_parquet(OUT / f'{mouse}_K{K}{tag}.pqt')
    x, y, sessInd, cs, rt, df = design(mouse)
    out, t, m = fit_three_stages(x, y, sessInd, K=K, sigma=sigma, alpha=alpha, maxIter=maxIter, tol=tol, seed=seed)
    P, pi, W, ll = out['dynamic']
    s0 = np.asarray(sessInd[:-1])
    order = np.argsort(-W[s0, :, 1, 1].mean(0))                 # state 0 = largest mean stimulus weight
    gamma = m.posterior_likelihood_of_each_state(P, pi, W, x, y, np.ones(len(y)), sessInd)
    res = dict(K=K, sigma=sigma, alpha=alpha, sessInd=np.asarray(sessInd), order=order, times=np.array([t[k] for k in ('standard', 'partial', 'dynamic')]))
    for stage, (P_, pi_, W_, ll_) in out.items():
        res[f'{stage}_W'] = W_[s0][:, order][..., 1]           # sessions x K x D (weights of 'choose right')
        res[f'{stage}_P'] = P_[s0][:, order][:, :, order]       # sessions x K x K
        ll_ = np.asarray(ll_); res[f'{stage}_ll'] = ll_[ll_ != 0]
    T = df[['eid', 'date', 'session', 'contrastLeft', 'contrastRight', 'choice', 'correctSide', 'RT']].copy()
    for k in range(K):
        T[f'p_state{k}'] = gamma[:, order[k]]
    T['sess_idx'] = np.searchsorted(np.asarray(sessInd), np.arange(len(T)), side='right') - 1
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, **res)
    T.to_parquet(OUT / f'{mouse}_K{K}{tag}.pqt')
    return res, T

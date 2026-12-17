"""
PROTOTYPE: paw states with a Gaussian mixture instead of k-means, and the wheel's K-selection tests on them.

Same training frames as the production paw states (3.3_wavelet_clusters_uniform / paw_k_sweep: VAR = 'paw',
NORM = 'session', the 3.2 uniform subsample of 2000 frames per session, 332 proficient sessions). Two feature
scales:
    raw   the production features (per-session z-scored wavelet amplitude; right-skewed, skew 2-4 per feature)
    log   the same with LOG = True (log amplitude, then per-session z) -- closer to what a Gaussian mixture assumes
PCA to 95 % variance (fitted on all training frames of the scale).

Two DISJOINT frame pools per session (POOL_N frames each, drawn from its 2000) so the "independent pool" test uses
different frames of the same sessions. Per K and model (GMM full covariance | k-means):
    main fit on pool A          GMM: BIC / frame;   k-means: inertia / frame
    held-out mice (5 folds)     GMM: log-lik / frame, fitted vs held-out mice;   k-means: distortion, same split
    stability                   ARI with another seed (same pool) and with a fit on pool B (labelling pool A)
    sharedness / NMI            % of mice using each state, effective n mice, NMI with mouse / lab / session
At K = 8 also: GMM vs production k-means (ARI, contingency, state profiles, max posterior).

    python paw_gmm_prototype.py [--n-jobs 8]      -> data/paw_gmm_prototype/{summary.csv, k8_*.pkl}
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import argparse
import pickle
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
PI = HERE.parent
sys.path.insert(0, str(HERE))
import wavelet_clusters as wc            # noqa: E402
import paw_k_sweep as pk                 # noqa: E402  (the production knobs)

KS = [4, 6, 8, 10, 12, 16, 20]
POOL_N = 600
N_FOLDS = 5
OUT = PI / 'data' / 'paw_gmm_prototype'


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
def mouse_lab():
    rl = PI.parent / 'representation_learning' / 'wheel_segmentation'
    sys.path.insert(0, str(rl))
    import wheel_segmentation as wseg
    return wseg.mouse_lab()


def frames(log):
    """-> P (PCs of every training frame), frame table (tag, mouse, eid, row), raw standardised X, pca, n_pc."""
    tags, subs, eps = wc.load_subsamples(pk.VAR, pk.SETS)
    T = wc.training_frames(pk.VAR, pk.SETS, tags, subs, eps, log, pk.NORM, pk.BALANCE, pk.SEED)
    pca, n_pc, _ = wc.fit_pca(T.X_train, pk.CUTOFF, pk.VAR)
    P = pca.transform(T.X_train)[:, :n_pc]
    F = pd.DataFrame(T.TRAIN_ROWS, columns=['set', 'tag', 'row'])
    F['eid'], F['mouse'] = F.tag.str[:36], F.tag.str[37:]
    return P, F, T.X_train, pca, n_pc


def pools(F, seed=0):
    """Two disjoint index sets, POOL_N frames per session each."""
    rng = np.random.default_rng(seed)
    A, B = [], []
    for _, ix in F.groupby('tag').groups.items():
        p = rng.permutation(ix.to_numpy())
        A.append(p[:POOL_N]); B.append(p[POOL_N:2 * POOL_N])
    return np.sort(np.concatenate(A)), np.sort(np.concatenate(B))


# ------------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------------
def fit(model, X, k, seed=0, n_init=1):
    if model == 'gmm':
        from sklearn.mixture import GaussianMixture
        return GaussianMixture(k, covariance_type='full', n_init=n_init, random_state=seed, reg_covar=1e-4,
                               max_iter=500).fit(X)
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=max(n_init, 3), random_state=seed).fit(X)


def score(model, m, X):
    """GMM: mean log-lik per frame; k-means: minus mean squared distance to the nearest centroid."""
    return m.score(X) if model == 'gmm' else m.score(X) / len(X)


def job(task, model, k, PA, PB=None, held=None, seed=0):
    if task == 'main':
        m = fit(model, PA, k, seed=0, n_init=2)
        lab = m.predict(PA)
        out = dict(lab=lab, fit_score=score(model, m, PA),
                   bic=m.bic(PA) / len(PA) if model == 'gmm' else np.nan, m=m)
        if model == 'gmm':
            out['max_post'] = m.predict_proba(PA).max(1)
        return dict(task=task, model=model, k=k, **out)
    if task == 'seed':
        return dict(task=task, model=model, k=k, lab=fit(model, PA, k, seed=seed).predict(PA))
    if task == 'pool':
        return dict(task=task, model=model, k=k, lab=fit(model, PB, k).predict(PA))
    m = fit(model, PA[~held], k)                                    # fold
    return dict(task=task, model=model, k=k, train=score(model, m, PA[~held]), heldout=score(model, m, PA[held]))


def mouse_spread(lab, mouse, k):
    ct = pd.crosstab(lab, mouse).reindex(range(k), fill_value=0)
    within = ct / ct.sum(0)
    frac = ct.div(ct.sum(1).replace(0, np.nan), axis=0)
    eff = np.exp(-(frac * np.log(frac.where(frac > 0))).sum(1))
    return pd.DataFrame({'n_mice_using': (within >= .25 / k).sum(1), 'eff_n_mice': eff, 'top_mouse_frac': frac.max(1)})


def run(log, n_jobs):
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
    scale = 'log' if log else 'raw'
    P, F, X, pca, n_pc = frames(log)
    A, B = pools(F)
    PA, PB, FA = P[A], P[B], F.iloc[A].reset_index(drop=True)
    FA['lab'] = FA.mouse.map(mouse_lab()).fillna('unknown')
    mice = np.array(sorted(FA.mouse.unique()))
    folds = np.array_split(np.random.default_rng(0).permutation(mice), N_FOLDS)
    helds = [FA.mouse.isin(f).to_numpy() for f in folds]
    print(f'{scale}: {len(P):,} frames, {n_pc} PCs; pool {len(PA):,} frames, {len(mice)} mice', flush=True)
    jobs = []
    for model in ('gmm', 'kmeans'):
        for k in KS:
            jobs += [delayed(job)('main', model, k, PA), delayed(job)('seed', model, k, PA, seed=1),
                     delayed(job)('pool', model, k, PA, PB)]
            jobs += [delayed(job)('fold', model, k, PA, held=h) for h in helds]
    jobs.sort(key=lambda j: -j[1][2])                               # biggest K first
    res = Parallel(n_jobs=n_jobs, verbose=5)(jobs)
    rows, n_mice = [], len(mice)
    rng = np.random.default_rng(0)
    for model in ('gmm', 'kmeans'):
        for k in KS:
            R = [r for r in res if r['model'] == model and r['k'] == k]
            m = next(r for r in R if r['task'] == 'main')
            fo = pd.DataFrame([r for r in R if r['task'] == 'fold'])
            lab = m['lab']
            sp = mouse_spread(lab, FA.mouse.values, k)
            pct = 100 * sp.n_mice_using / n_mice
            rows.append(dict(scale=scale, model=model, K=k, bic_per_frame=m['bic'], fit_score=m['fit_score'],
                             train=fo.train.mean(), heldout=fo.heldout.mean(), heldout_sd=fo.heldout.std(),
                             ari_seed=ari(lab, next(r['lab'] for r in R if r['task'] == 'seed')),
                             ari_pool=ari(lab, next(r['lab'] for r in R if r['task'] == 'pool')),
                             pct_mice_using_min=pct.min(), pct_mice_using_median=pct.median(),
                             eff_mice_frac_min=sp.eff_n_mice.min() / n_mice, smallest_share=np.bincount(lab, minlength=k).min() / len(lab),
                             mean_max_post=m['max_post'].mean() if model == 'gmm' else np.nan,
                             NMI_mouse=nmi(lab, FA.mouse), NMI_lab=nmi(lab, FA.lab), NMI_session=nmi(lab, FA.tag),
                             NMI_mouse_shuffled=nmi(rng.permutation(lab), FA.mouse)))
            if k == 8:
                with open(OUT / f'k8_{scale}_{model}.pkl', 'wb') as f:
                    pickle.dump(dict(model=m['m'], lab=lab, max_post=m.get('max_post'), pool=A, pca=pca, n_pc=n_pc), f)
    # production k-means (all training frames, n_init 10, raw scale), labels on pool A, for the K = 8 comparison
    if not log:
        S = wc.fit_states(P, X, 8, pk.SEED, pk.N_INIT)
        prod = S.train_states[A]
        with open(OUT / 'k8_production.pkl', 'wb') as f:
            pickle.dump(dict(lab=prod, X_pool=X[A], frames=FA), f)
    else:
        with open(OUT / 'k8_log_frames.pkl', 'wb') as f:
            pickle.dump(dict(X_pool=X[A], frames=FA), f)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    ap.add_argument('--scales', nargs='+', default=['raw', 'log'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    for s in a.scales:
        d = run(s == 'log', a.n_jobs)
        f = OUT / 'summary.csv'
        if f.exists():
            old = pd.read_csv(f)
            d = pd.concat([old[old.scale != d.scale.iloc[0]], d], ignore_index=True)
        d.to_csv(f, index=False)
        print(d[d.scale == s].round(3).to_string(), flush=True)

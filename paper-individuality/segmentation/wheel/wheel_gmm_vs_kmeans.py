"""
GMM vs k-means for the WHEEL movements (proficient LD1 sessions, 2-count detector), with exactly the tests and code
of paw_gmm_prototype.py, so paw and wheel can be compared side by side.

Data: the K-selection pools of wheel_k_selection_2count (1500 movements per mouse; pool A = seed 0, pool B = seed 1).
Features: sign-aligned shapes -> PCA 95 % + log duration, z-scored (wheel_segmentation.features), fitted once on pool A
and applied to pool B (as the paw prototype's fixed PCA). Same jobs as the paw: main fit, other seed, fit on pool B,
5 folds of held-out mice; GMM log-lik / k-means distortion.

    python wheel_gmm_vs_kmeans.py [--n-jobs 8]     -> data/paw_gmm_prototype/summary_wheel.csv
"""
import os
os.environ['WHEEL_DETECTOR'] = '2count'
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import argparse
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # segmentation
import wheel_k_selection_2count as wk     # noqa: E402
import paw_gmm_prototype as pg            # noqa: E402

KS = [4, 6, 8, 10, 12, 15, 20]


def run(n_jobs):
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
    wseg = wk.wseg
    S0, P0 = wk.load_pool(0)
    S1, P1 = wk.load_pool(1)
    SA0, SA1 = wseg.align(S0), wseg.align(S1)
    fm = wseg.features_fit(SA0, P0.duration.to_numpy())
    PA, PB = wseg.features(fm, SA0, P0.duration.to_numpy()), wseg.features(fm, SA1, P1.duration.to_numpy())
    mice = np.array(sorted(P0.mouse.unique()))
    folds = np.array_split(np.random.default_rng(0).permutation(mice), pg.N_FOLDS)
    helds = [P0.mouse.isin(f).to_numpy() for f in folds]
    print(f'wheel: pool {len(PA):,} movements, {PA.shape[1]} features, {len(mice)} mice', flush=True)
    jobs = []
    for model in ('gmm', 'kmeans'):
        for k in KS:
            jobs += [delayed(pg.job)('main', model, k, PA), delayed(pg.job)('seed', model, k, PA, seed=1),
                     delayed(pg.job)('pool', model, k, PA, PB)]
            jobs += [delayed(pg.job)('fold', model, k, PA, held=h) for h in helds]
    jobs.sort(key=lambda j: -j[1][2])
    res = Parallel(n_jobs=n_jobs, verbose=5)(jobs)
    rows, rng = [], np.random.default_rng(0)
    labs = {}
    for model in ('gmm', 'kmeans'):
        for k in KS:
            R = [r for r in res if r['model'] == model and r['k'] == k]
            m = next(r for r in R if r['task'] == 'main')
            fo = pd.DataFrame([r for r in R if r['task'] == 'fold'])
            lab = m['lab']
            labs[(model, k)] = lab
            sp = pg.mouse_spread(lab, P0.mouse.values, k)
            pct = 100 * sp.n_mice_using / len(mice)
            rows.append(dict(scale='wheel', model=model, K=k, bic_per_frame=m['bic'], fit_score=m['fit_score'],
                             train=fo.train.mean(), heldout=fo.heldout.mean(), heldout_sd=fo.heldout.std(),
                             ari_seed=ari(lab, next(r['lab'] for r in R if r['task'] == 'seed')),
                             ari_pool=ari(lab, next(r['lab'] for r in R if r['task'] == 'pool')),
                             pct_mice_using_min=pct.min(), pct_mice_using_median=pct.median(),
                             eff_mice_frac_min=sp.eff_n_mice.min() / len(mice),
                             smallest_share=np.bincount(lab, minlength=k).min() / len(lab),
                             mean_max_post=m['max_post'].mean() if model == 'gmm' else np.nan,
                             NMI_mouse=nmi(lab, P0.mouse), NMI_lab=nmi(lab, P0.lab), NMI_session=nmi(lab, P0.eid),
                             NMI_mouse_shuffled=nmi(rng.permutation(lab), P0.mouse)))
    d = pd.DataFrame(rows)
    d['ari_gmm_vs_kmeans'] = [ari(labs[('gmm', k)], labs[('kmeans', k)]) for k in d.K]
    pg.OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(pg.OUT / f'summary_wheel{wk._SFX}.csv', index=False)
    return d


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(run(a.n_jobs).round(3).to_string())

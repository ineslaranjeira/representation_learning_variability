"""
How many wheel-movement clusters? K selection on the full cohort (all mice, training sessions T1..T5).

For every K in KS, on the fit pool of wheel_segmentation (N_PER_CELL movements per mouse x stage, seed 0):

  fit          features (PCA 95 % + log duration) + full-covariance GMM, N_INIT inits -> BIC / movement
  held-out     leave-mice-out (N_FOLDS folds of mice; features + GMM refitted on the other mice): log-likelihood
               per movement of held-out vs fitted mice. Extra clusters that only fit individual mice stop
               improving the held-out likelihood / widen the gap.
  stability    ARI of the pool labels between (a) GMMs started from other seeds on the same pool and (b) a GMM
               fitted on an independent pool (pool seed 1; features refitted) and used to label pool 0.
  sharedness   per cluster: % of mice using it (its share in the mouse >= 0.25 / K), effective number of mice,
               largest single-mouse fraction; NMI of the labels with mouse / lab / stage (shuffled = floor).

Outputs
  data/training/wheel_segmentation/k_selection/   summary.csv, clusters_K<k>.csv, gmm_K<k>.pkl (+ features)
  representation_learning/wheel_segmentation/figures/k_selection/
      summary.png        all criteria vs K
      shapes_K<k>.png    every cluster: random members + median (aligned velocity), stats in the title
      usage_K<k>.png     cluster share per stage, % of mice using each cluster, share per lab

    python k_selection.py --stage fit         # 1: BIC + held-out mice + clusters (figures drawn after it)
    python k_selection.py --stage stability   # 2: seed / independent-pool ARI (adds to summary.png)
    python k_selection.py                     # both, in that order
    python k_selection.py --ks 10 15 20       # subset of K
    python k_selection.py --stage plots       # redraw from the saved results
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
sys.path.insert(0, str(HERE))
import wheel_segmentation as wseg        # noqa: E402

KS = [6, 10, 15, 20, 25, 30, 40]
N_FOLDS = 5
INIT_SEEDS = [1, 2]
POOL_SEEDS = (0, 1)
RES_DIR = wseg.OUT_DIR / 'k_selection'
FIG_DIR = HERE / 'figures' / 'k_selection'


# ------------------------------------------------------------------------------------------------
# Jobs (each returns a small dict; run in parallel over K x task)
# ------------------------------------------------------------------------------------------------
def _features(SA, dur):
    fm = wseg.features_fit(SA, dur)
    return fm, wseg.features(fm, SA, dur)


def job_main(k, SA, dur, peak):
    fm, F = _features(SA, dur)
    gm = wseg.fit_gmm(F, k)
    raw = gm.predict(F)
    order = wseg.order_by_peak(raw, peak, k)
    return dict(task='main', k=k, gm=gm, fm=fm, order=order, lab=order[raw], bic=gm.bic(F) / len(F),
                converged=gm.converged_)


def job_seed(k, SA, dur, seed):
    fm, F = _features(SA, dur)
    gm = wseg.fit_gmm(F, k, seed=seed)
    return dict(task='seed', k=k, seed=seed, lab=gm.predict(F))


def job_pool(k, SA0, dur0, SA1, dur1):
    """Fit on pool 1 (own features), label pool 0."""
    fm, F1 = _features(SA1, dur1)
    gm = wseg.fit_gmm(F1, k)
    return dict(task='pool', k=k, lab=gm.predict(wseg.features(fm, SA0, dur0)))


def job_fold(k, SA, dur, held):
    tr, te = ~held, held
    fm, Ftr = _features(SA[tr], dur[tr])
    gm = wseg.fit_gmm(Ftr, k, n_init=1)
    return dict(task='fold', k=k, ll_train=gm.score(Ftr), ll_heldout=gm.score(wseg.features(fm, SA[te], dur[te])))


# ------------------------------------------------------------------------------------------------
# Run
# ------------------------------------------------------------------------------------------------
def _parallel(jobs, n_jobs):
    order = np.argsort([-j[1][0] for j in jobs], kind='stable')     # biggest K first: long fits start early
    return Parallel(n_jobs=n_jobs, verbose=5)(jobs[i] for i in order)


def _save_summary(summ):
    """Merge new columns / rows into summary.csv (stages and K subsets can be run separately)."""
    f = RES_DIR / 'summary.csv'
    if f.exists():
        old = pd.read_csv(f, index_col='K')
        summ = summ.combine_first(old)
    summ.sort_index().to_csv(f)
    return summ.sort_index()


def run_fit(ks, n_jobs):
    """Stage 1: main fit (BIC, clusters, sharedness) + leave-mice-out log-likelihood."""
    S0, P0 = wseg.build_pool(seed=POOL_SEEDS[0])
    SA0, d0 = wseg.align(S0), P0.duration.to_numpy()
    print(f'pool: {len(P0):,} movements, {P0.mouse.nunique()} mice, {P0.eid.nunique()} sessions', flush=True)
    mice = np.array(sorted(P0.mouse.unique()))
    folds = np.array_split(np.random.default_rng(wseg.SEED).permutation(mice), N_FOLDS)
    helds = [P0.mouse.isin(f).to_numpy() for f in folds]
    jobs = []
    for k in ks:
        jobs.append(delayed(job_main)(k, SA0, d0, P0.peak.to_numpy()))
        jobs += [delayed(job_fold)(k, SA0, d0, h) for h in helds]
    out = _parallel(jobs, n_jobs)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    lab_mouse = wseg.mouse_lab()
    P0 = P0.assign(lab_name=P0.mouse.map(lab_mouse).fillna('unknown'))
    rng = np.random.default_rng(0)
    rows = []
    for k in ks:
        R = [o for o in out if o['k'] == k]
        m = next(o for o in R if o['task'] == 'main')
        with open(RES_DIR / f'gmm_K{k}.pkl', 'wb') as f:
            pickle.dump(dict(gm=m['gm'], fm=m['fm'], order=m['order'], k=k, pool_seed=POOL_SEEDS[0],
                             n_per_cell=wseg.N_PER_CELL), f)
        lab = m['lab']
        np.save(RES_DIR / f'labels_pool0_K{k}.npy', lab)
        fo = pd.DataFrame([o for o in R if o['task'] == 'fold'])
        sp = wseg.mouse_spread(lab, P0.mouse.values, k)
        n_mice = P0.mouse.nunique()
        D = wseg.describe(lab, P0, k).join(sp)
        D['pct_mice_using'] = 100 * D.n_mice_using / n_mice
        D.to_csv(RES_DIR / f'clusters_K{k}.csv')
        rows.append(dict(
            K=k, converged=m['converged'], bic_per_mov=m['bic'],
            ll_train=fo.ll_train.mean(), ll_heldout=fo.ll_heldout.mean(), ll_heldout_sd=fo.ll_heldout.std(),
            pct_mice_using_median=D.pct_mice_using.median(), pct_mice_using_min=D.pct_mice_using.min(),
            n_clusters_le25pct_mice=int((D.pct_mice_using <= 25).sum()),
            eff_mice_frac_median=sp.eff_n_mice.median() / n_mice, eff_mice_frac_min=sp.eff_n_mice.min() / n_mice,
            top_mouse_frac_max=sp.top_mouse_frac.max(), smallest_share=D.share.min(),
            NMI_mouse=wseg.nmi(lab, P0.mouse), NMI_lab=wseg.nmi(lab, P0.lab_name),
            NMI_stage=wseg.nmi(lab, P0.stage.astype(str)), NMI_mouse_shuffled=wseg.nmi(rng.permutation(lab), P0.mouse)))
    return _save_summary(pd.DataFrame(rows).set_index('K'))


def run_stability(ks, n_jobs):
    """Stage 2: ARI of the stage-1 labels with other GMM seeds and with a fit on an independent pool."""
    S0, P0 = wseg.build_pool(seed=POOL_SEEDS[0])
    S1, P1 = wseg.build_pool(seed=POOL_SEEDS[1])
    SA0, SA1 = wseg.align(S0), wseg.align(S1)
    d0, d1 = P0.duration.to_numpy(), P1.duration.to_numpy()
    jobs = []
    for k in ks:
        jobs += [delayed(job_seed)(k, SA0, d0, s) for s in INIT_SEEDS]
        jobs.append(delayed(job_pool)(k, SA0, d0, SA1, d1))
    out = _parallel(jobs, n_jobs)
    rows = []
    for k in ks:
        lab = np.load(RES_DIR / f'labels_pool0_K{k}.npy')
        R = [o for o in out if o['k'] == k]
        rows.append(dict(K=k, ari_seed=np.mean([wseg.ari(lab, o['lab']) for o in R if o['task'] == 'seed']),
                         ari_pool=next(wseg.ari(lab, o['lab']) for o in R if o['task'] == 'pool')))
    return _save_summary(pd.DataFrame(rows).set_index('K'))


# ------------------------------------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 8, 'figure.dpi': 120, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
    return plt


def plot_summary(summ):
    plt = _style()
    ks = summ.index.values
    fig, axs = plt.subplots(2, 3, figsize=(10, 5))
    a = axs[0, 0]
    a.plot(ks, summ.ll_train, 'o-', label='fitted mice'); a.plot(ks, summ.ll_heldout, 'o-', label='held-out mice')
    a.fill_between(ks, summ.ll_heldout - summ.ll_heldout_sd, summ.ll_heldout + summ.ll_heldout_sd, alpha=.2, color='C1')
    a.set_title('log-likelihood / movement'); a.legend(frameon=False)
    a = axs[0, 1]
    a.plot(ks, summ.ll_train - summ.ll_heldout, 'o-', color='k'); a.set_title('gap: fitted − held-out mice')
    a = axs[0, 2]
    a.plot(ks, summ.bic_per_mov, 'o-', color='k'); a.set_title('BIC / movement (pool)')
    a.axvline(summ.bic_per_mov.idxmin(), color='.7', lw=.8, ls='--')
    a = axs[1, 0]
    if 'ari_seed' in summ:
        a.plot(ks, summ.ari_seed, 'o-', label='other GMM seeds'); a.plot(ks, summ.ari_pool, 'o-', label='independent pool')
        a.legend(frameon=False)
    else:
        a.text(.5, .5, 'stability not run yet\n(k_selection.py --stage stability)', ha='center', va='center', transform=a.transAxes)
    a.set_ylim(0, 1); a.set_title('stability (ARI with the K fit)')
    a = axs[1, 1]
    a.plot(ks, summ.pct_mice_using_median, 'o-', label='median cluster'); a.plot(ks, summ.pct_mice_using_min, 'o-', label='least-used cluster')
    a2 = a.twinx(); a2.bar(ks, summ.n_clusters_le25pct_mice, width=1.5, color='C3', alpha=.3)
    a2.set_ylabel('clusters used by ≤ 25 % of mice', color='C3'); a2.spines['right'].set_visible(True)
    a.set_ylim(0, 105); a.set_title('% of mice using a cluster'); a.legend(frameon=False, loc='lower left')
    a = axs[1, 2]
    for col, lbl in [('NMI_mouse', 'mouse'), ('NMI_lab', 'lab'), ('NMI_stage', 'stage (T1–T5)'), ('NMI_mouse_shuffled', 'mouse, shuffled')]:
        a.plot(ks, summ[col], 'o-', label=lbl)
    a.set_title('NMI of labels with …'); a.legend(frameon=False)
    for a in axs.flat:
        a.set_xlabel('K'); a.set_xticks(ks)
    fig.suptitle(f'K selection, all mice (training T1–T5), pool {wseg.N_PER_CELL} movements per mouse × stage', fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'summary.png'); plt.close(fig)


def _colours(D):
    import matplotlib.pyplot as plt
    cm = plt.get_cmap('viridis')
    lp = np.log(D.peak.clip(lower=.3))
    return [cm(x) for x in (lp - lp.min()) / max(lp.max() - lp.min(), 1e-9) * .9]


def plot_shapes(k, S0, P0):
    plt = _style()
    D = pd.read_csv(RES_DIR / f'clusters_K{k}.csv', index_col=0)
    lab = np.load(RES_DIR / f'labels_pool0_K{k}.npy')
    SA = wseg.align(S0)
    col = _colours(D)
    rng = np.random.default_rng(0)
    ncol = 5
    nrow = int(np.ceil(k / ncol))
    x = np.linspace(0, 1, SA.shape[1])
    fig, axs = plt.subplots(nrow, ncol, figsize=(11, 1.8 * nrow), sharex=True, squeeze=False)
    for c, a in zip(range(k), axs.flat):
        ix = np.flatnonzero(lab == c)
        if not len(ix):
            a.set_axis_off(); continue
        sel = rng.choice(ix, min(40, len(ix)), replace=False)
        a.plot(x, SA[sel].T, color=col[c], lw=.4, alpha=.6)
        a.plot(x, np.median(SA[ix], 0), color='k', lw=1.4)
        a.axhline(0, color='.8', lw=.5)
        lim = max(1, np.percentile(np.abs(SA[ix]).max(1), 90)); a.set_ylim(-lim, lim)
        r = D.loc[c]
        a.set_title(f'{c}  {r.share:.1%}  | {r.peak:.1f} rad/s  {r.duration:.2f} s  rev {r.reversals:.0f}\n'
                    f'{r.pct_mice_using:.0f}% mice  | eff {r.eff_n_mice:.0f}  | top mouse {r.top_mouse_frac:.0%}', fontsize=6)
    for a in axs.flat[k:]:
        a.set_axis_off()
    fig.suptitle(f'K = {k}: aligned velocity (rad/s; + = starting direction), 40 random members + median; '
                 f'time normalised (movement ± 50 ms)', fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / f'shapes_K{k}.png'); plt.close(fig)


def plot_usage(k, P0):
    plt = _style()
    D = pd.read_csv(RES_DIR / f'clusters_K{k}.csv', index_col=0)
    lab = np.load(RES_DIR / f'labels_pool0_K{k}.npy')
    col = _colours(D)
    lab_mouse = wseg.mouse_lab()
    P = P0.assign(c=lab, lab_name=P0.mouse.map(lab_mouse).fillna('unknown'))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3), gridspec_kw=dict(width_ratios=[1.2, 1, 1.2]))
    st = pd.crosstab(P.stage.astype(str), P.c, normalize='index').reindex(index=wseg.STAGES, columns=range(k), fill_value=0)
    rel = np.log2(st / st.mean(0))
    im = axs[0].imshow(rel.values, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    axs[0].set_yticks(range(len(st)), st.index); axs[0].set_xticks(range(k))
    axs[0].set_title('share per stage, log2 vs the cluster mean'); plt.colorbar(im, ax=axs[0], fraction=.03)
    axs[1].bar(range(k), D.pct_mice_using, color=col)
    axs[1].axhline(75, color='.6', lw=.6, ls='--'); axs[1].axhline(25, color='.6', lw=.6, ls='--')
    axs[1].set_ylim(0, 100); axs[1].set_xticks(range(k)); axs[1].set_title('% of mice using the cluster')
    lb = pd.crosstab(P.lab_name, P.c, normalize='index').reindex(columns=range(k), fill_value=0)
    im = axs[2].imshow(np.log2(lb / lb.mean(0)).values, aspect='auto', cmap='RdBu_r', vmin=-1.5, vmax=1.5)
    axs[2].set_yticks(range(len(lb)), [f'{l} ({P[P.lab_name == l].mouse.nunique()})' for l in lb.index], fontsize=6)
    axs[2].set_xticks(range(k)); axs[2].set_title('share per lab (n mice), log2 vs the cluster mean')
    plt.colorbar(im, ax=axs[2], fraction=.03)
    for a in axs:
        a.set_xlabel('cluster')
        for t, c in zip(a.get_xticklabels(), col):
            t.set_color(c)
    plt.tight_layout()
    fig.savefig(FIG_DIR / f'usage_K{k}.png'); plt.close(fig)


def plots(ks):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(RES_DIR / 'summary.csv', index_col='K')
    plot_summary(summ)
    S0, P0 = wseg.load_pool(POOL_SEEDS[0])
    for k in ks:
        if (RES_DIR / f'clusters_K{k}.csv').exists():
            plot_shapes(k, S0, P0)
            plot_usage(k, P0)
    print('figures in', FIG_DIR)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ks', type=int, nargs='+', default=KS)
    ap.add_argument('--n-jobs', type=int, default=16)
    ap.add_argument('--stage', choices=['fit', 'stability', 'all', 'plots'], default='all')
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    if a.stage in ('fit', 'all'):
        print(run_fit(a.ks, a.n_jobs).round(3).to_string(), flush=True)
        plots(a.ks)
    if a.stage in ('stability', 'all'):
        print(run_stability(a.ks, a.n_jobs).round(3).to_string(), flush=True)
    plots(a.ks)

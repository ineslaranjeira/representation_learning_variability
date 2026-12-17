"""
How many wheel-movement clusters in the PROFICIENT (LD1) sessions, 2-count detector? The learning cohort's K-selection
tests (representation_learning/wheel_segmentation/k_selection.py), rerun on the paper's 260 LD1 sessions / 56 mice.

Movements: the learning pipeline's fixed-threshold 2-count detector (WHEEL_DETECTOR=2count), already cached for these
sessions by vigor/movement_params/ld1_wheel_params.py (shapes in data/training/wheel_segmentation/shapes_2count,
keyed by eid). Kept: task movements only (trial >= 0, onset before the task end -- the ephys passive protocol follows
the task and its movements carry the last trial index), no encoder-jump artefacts (peak > MAX_PEAK).

Same features / model / criteria as the training run (sign-aligned shapes, PCA 95 % + log duration, full-covariance
GMM; direction = separate label). Differences, because there are no learning stages here:
  pool         N_PER_MOUSE movements per mouse, split equally across its sessions (training: 300 per mouse x stage,
               i.e. up to 1500 per mouse -> the same weight per mouse)
  NMI          with mouse / lab / session (eid) / task epoch, instead of training stage
  transfer     ARI between this fit and the TRAINING 2-count fit at the same K applied to the same movements
               (learning_cohort/wheel/segmentation_2count/k_selection/gmm_K<k>.pkl): do the training types
               re-emerge when the proficient movements are clustered on their own?

Outputs
  data/wheel_k_selection_2count/        pool_seed{0,1}_{shapes.npy,info.pqt}, summary.csv, clusters_K<k>.csv,
                                        gmm_K<k>.pkl, labels_pool0_K<k>.npy
  segmentation/wheel/figures/wheel_k_selection_2count/   summary.png, shapes_K<k>.png, usage_K<k>.png

    python wheel_k_selection_2count.py                       # pools, fit + held-out, stability, transfer, plots
    python wheel_k_selection_2count.py --stage plots         # redraw
    python wheel_k_selection_2count.py --stage label --label-k 10   # label every LD1-session movement (labels/)
"""
import os
os.environ['WHEEL_DETECTOR'] = '2count'
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import argparse
import pickle
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent          # segmentation/wheel
SEG = HERE.parent                                        # segmentation (syllable_pipeline, wheel_movement_clusters, ...)
PI = SEG.parent
RL = PI.parent / 'representation_learning'
for _d in (PI, SEG, PI / 'vigor' / 'movement_params', RL / 'wheel_segmentation'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import wheel_segmentation as wseg        # noqa: E402  (2count: shapes_2count, features, GMM)
import k_selection as ks                 # noqa: E402  (job functions, plot_shapes)
assert wseg.DETECTOR == '2count'

KS = [4, 6, 8, 10, 12, 15, 20, 25, 30, 40]
N_PER_MOUSE = 1500
POOL_SEEDS = (0, 1)
# Which sessions the pools / fit come from (environment variable, so joblib workers inherit it):
#   'ld1' = the 260 LD1 sessions / 56 mice (the first K selection, 2026-12-16);
#   'all' = every session of the paper's syllable file, 332 / 101 mice -- as the paw states, which are fitted on all
#           332: the PAPER's wheel fit. Each cohort has its own result / label / figure folders (suffix '_all').
FIT_COHORT = os.environ.get('WHEEL_FIT_COHORT', 'ld1')
assert FIT_COHORT in ('ld1', 'all')
_SFX = '' if FIT_COHORT == 'ld1' else '_all'
RES_DIR = PI / 'data' / f'wheel_k_selection_2count{_SFX}'
FIG_DIR = HERE / 'figures' / f'wheel_k_selection_2count{_SFX}'
TRAIN_KSEL = PI / 'data' / 'training' / 'learning_cohort' / 'wheel' / 'segmentation_2count' / 'k_selection'


# ------------------------------------------------------------------------------------------------
# Cohort and pools
# ------------------------------------------------------------------------------------------------
SYLLABLE_FILE = PI / 'data' / '8_k_10_bin_syllables_02-10-2026'      # the paper's syllables: their 332 sessions


def sessions(cohort=None):
    """'ld1' = the paper's 260 LD1 sessions / 56 mice (the K-selection and model fit); 'all' = every session of the
    paper's syllable file (332 / 101 mice), for the states files. Lab from lab_controls (LD1) or the QC sheet."""
    cohort = cohort or FIT_COHORT
    import lab_controls as lcn
    L = lcn.LDA[['mouse_name', 'session', 'lab']].drop_duplicates('session')
    L = L.rename(columns={'mouse_name': 'mouse', 'session': 'eid'}).reset_index(drop=True)
    if cohort == 'ld1':
        return L
    s = pd.read_parquet(SYLLABLE_FILE, columns=['sample', 'mouse_name'])
    s = pd.DataFrame({'mouse': s.mouse_name, 'eid': s['sample'].str[:36]}).drop_duplicates('eid')
    lab = wseg.mouse_lab()
    s['lab'] = s.eid.map(L.set_index('eid').lab).fillna(s.mouse.map(lab))
    return s.reset_index(drop=True)


def _info_one(mouse, eid):
    import ld1_wheel_params as lwp
    fs, fi = wseg._paths(mouse, eid)
    d = pd.read_parquet(fi)
    t1 = lwp.task_end(mouse, eid)
    keep = (d.peak < wseg.MAX_PEAK) & (d.trial >= 0) & (d.onset < t1)
    return d.assign(row=np.arange(len(d)), mouse=mouse, eid=eid)[keep.to_numpy()]


def load_info(n_jobs=8):
    c = sessions()
    out = Parallel(n_jobs=n_jobs)(delayed(_info_one)(m, e) for m, e in zip(c.mouse, c.eid))
    info = pd.concat(out, ignore_index=True)
    return info.merge(c[['eid', 'lab']], on='eid', how='left')


def sample_pool(info, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in info.groupby('mouse'):
        sess = g.groupby('eid').groups
        per = int(np.ceil(N_PER_MOUSE / len(sess)))
        take = np.concatenate([rng.choice(ix, min(per, len(ix)), replace=False) for ix in sess.values()])
        idx.append(rng.choice(take, min(N_PER_MOUSE, len(take)), replace=False))
    return np.sort(np.concatenate(idx))


def _pool_paths(seed):
    return RES_DIR / f'pool_seed{seed}_shapes.npy', RES_DIR / f'pool_seed{seed}_info.pqt'


def build_pools(overwrite=False):
    if all(p.exists() for s in POOL_SEEDS for p in _pool_paths(s)) and not overwrite:
        return
    RES_DIR.mkdir(parents=True, exist_ok=True)
    info = load_info()
    print(f'{len(info):,} task movements, {info.mouse.nunique()} mice, {info.eid.nunique()} sessions', flush=True)
    for s in POOL_SEEDS:
        P = info.iloc[sample_pool(info, s)].reset_index(drop=True)
        S = wseg.load_shapes(P)
        P = wseg.add_shape_columns(S, P)
        fs, fi = _pool_paths(s)
        np.save(fs, S)
        P.to_parquet(fi)


def load_pool(seed):
    fs, fi = _pool_paths(seed)
    return np.load(fs), pd.read_parquet(fi)


# ------------------------------------------------------------------------------------------------
# Run
# ------------------------------------------------------------------------------------------------
def _save_summary(summ):
    f = RES_DIR / 'summary.csv'
    if f.exists():
        summ = summ.combine_first(pd.read_csv(f, index_col='K'))
    summ = summ.sort_index()
    summ.to_csv(f)
    return summ


def run_fit(kk, n_jobs):
    S0, P0 = load_pool(POOL_SEEDS[0])
    SA0, d0 = wseg.align(S0), P0.duration.to_numpy()
    print(f'pool: {len(P0):,} movements, {P0.mouse.nunique()} mice, {P0.eid.nunique()} sessions', flush=True)
    mice = np.array(sorted(P0.mouse.unique()))
    folds = np.array_split(np.random.default_rng(wseg.SEED).permutation(mice), ks.N_FOLDS)
    helds = [P0.mouse.isin(f).to_numpy() for f in folds]
    jobs = []
    for k in kk:
        jobs.append(delayed(ks.job_main)(k, SA0, d0, P0.peak.to_numpy()))
        jobs += [delayed(ks.job_fold)(k, SA0, d0, h) for h in helds]
    out = ks._parallel(jobs, n_jobs)
    rng = np.random.default_rng(0)
    n_mice = P0.mouse.nunique()
    rows = []
    for k in kk:
        R = [o for o in out if o['k'] == k]
        m = next(o for o in R if o['task'] == 'main')
        with open(RES_DIR / f'gmm_K{k}.pkl', 'wb') as f:
            pickle.dump(dict(gm=m['gm'], fm=m['fm'], order=m['order'], k=k, pool_seed=POOL_SEEDS[0],
                             n_per_mouse=N_PER_MOUSE, detector='2count'), f)
        lab = m['lab']
        np.save(RES_DIR / f'labels_pool0_K{k}.npy', lab)
        fo = pd.DataFrame([o for o in R if o['task'] == 'fold'])
        sp = wseg.mouse_spread(lab, P0.mouse.values, k)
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
            NMI_mouse=wseg.nmi(lab, P0.mouse), NMI_lab=wseg.nmi(lab, P0.lab), NMI_session=wseg.nmi(lab, P0.eid),
            NMI_epoch=wseg.nmi(lab, P0.epoch.astype(str)),
            NMI_mouse_shuffled=wseg.nmi(rng.permutation(lab), P0.mouse)))
    return _save_summary(pd.DataFrame(rows).set_index('K'))


def run_stability(kk, n_jobs):
    S0, P0 = load_pool(POOL_SEEDS[0])
    S1, P1 = load_pool(POOL_SEEDS[1])
    SA0, SA1 = wseg.align(S0), wseg.align(S1)
    d0, d1 = P0.duration.to_numpy(), P1.duration.to_numpy()
    jobs = []
    for k in kk:
        jobs += [delayed(ks.job_seed)(k, SA0, d0, s) for s in ks.INIT_SEEDS]
        jobs.append(delayed(ks.job_pool)(k, SA0, d0, SA1, d1))
    out = ks._parallel(jobs, n_jobs)
    rows = []
    for k in kk:
        lab = np.load(RES_DIR / f'labels_pool0_K{k}.npy')
        R = [o for o in out if o['k'] == k]
        row = dict(K=k, ari_seed=np.mean([wseg.ari(lab, o['lab']) for o in R if o['task'] == 'seed']),
                   ari_pool=next(wseg.ari(lab, o['lab']) for o in R if o['task'] == 'pool'))
        f = TRAIN_KSEL / f'gmm_K{k}.pkl'
        if f.exists():                       # the training 2-count fit at the same K, applied to these movements
            with open(f, 'rb') as fh:
                row['ari_training_fit'] = wseg.ari(lab, wseg.predict(pickle.load(fh), S0, d0))
        rows.append(row)
    return _save_summary(pd.DataFrame(rows).set_index('K'))


# ------------------------------------------------------------------------------------------------
# Labelling every movement of the LD1 sessions with a chosen K
# ------------------------------------------------------------------------------------------------
LABEL_DIR = RES_DIR / 'labels'


def load_model(k):
    with open(RES_DIR / f'gmm_K{k}.pkl', 'rb') as f:
        return pickle.load(f)


def _label_one(mouse, eid, k, overwrite=False):
    import ld1_wheel_params as lwp
    out = LABEL_DIR / f'labels_K{k}_{eid}_{mouse}.pqt'
    if out.exists() and not overwrite:
        return 'cached'
    fs, fi = wseg._paths(mouse, eid)
    S, d = np.load(fs), pd.read_parquet(fi)
    t1 = lwp.task_end(mouse, eid)
    d['artefact'] = d.peak >= wseg.MAX_PEAK
    d['in_task'] = (d.trial >= 0) & (d.onset < t1) & ~d.artefact
    d['direction'] = wseg.direction(S) if len(S) else []          # first-half sign, +1 = CCW
    d['balance'] = wseg.wmc.balance(S) if len(S) else []          # whole-movement travel balance (CCW +)
    d['reversals'] = [wseg.wmc.reversals(a) for a in S]
    lab = np.full(len(d), -1, int)
    ok = ~d.artefact.to_numpy()
    if ok.any():
        lab[ok] = wseg.predict(load_model(k), S[ok], d.duration.to_numpy()[ok])
    d[f'c{k}'] = lab
    d.assign(mouse=mouse, eid=eid).to_parquet(out)
    return f'ok {len(d)}'


def label_all(k=10, n_jobs=8, overwrite=False, cohort=None):
    """One parquet per session: every movement (onset/offset/duration/peak/epoch/trial), in_task, artefact,
    direction (first half), balance, reversals and its cluster c<k> (-1 = artefact)."""
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    c = sessions(cohort)
    r = Parallel(n_jobs=n_jobs)(delayed(_label_one)(m, e, k, overwrite) for m, e in zip(c.mouse, c.eid))
    return pd.Series(r).str.split().str[0].value_counts()


def load_labels(k=10, in_task=True, cohort=None):
    c = sessions(cohort)
    d = pd.concat([pd.read_parquet(LABEL_DIR / f'labels_K{k}_{e}_{m}.pqt') for m, e in zip(c.mouse, c.eid)],
                  ignore_index=True)
    d = d.merge(c[['eid', 'lab']], on='eid', how='left')
    return d[d.in_task].reset_index(drop=True) if in_task else d


def session_shapes(mouse, eid):
    """The session's signed shapes (n, 200), rows as in its labels file (POSITION, not the 'movement' id: that id
    is 0-based in most sessions but 1-based in 81 of them -- index with shape_rows)."""
    return np.load(wseg._paths(mouse, eid)[0])


def shape_rows(mouse, eid, movement):
    """'movement' ids of a session -> rows of session_shapes (subtracts the session's first id, 0 or 1)."""
    first = pd.read_parquet(LABEL_DIR / f'labels_K10_{eid}_{mouse}.pqt', columns=['movement']).movement.min()
    return np.asarray(movement) - first


DM_DIR = PI / 'data' / 'design_matrices'


def session_trials(mouse, eid):
    return pd.read_parquet(DM_DIR / f'session_trials_{eid}_{mouse}').reset_index(drop=True)


def session_wheel(mouse, eid):
    """60 Hz design-matrix time and wheel velocity (rad/s, CCW +) -- the frames the syllables use."""
    dm = pd.read_parquet(DM_DIR / f'design_matrix_{eid}_{mouse}', columns=['Bin', 'avg_wheel_vel'])
    return dm.Bin.to_numpy(float), dm.avg_wheel_vel.to_numpy(float)


def movement_state(c, direction):
    """Directed state: 1 + 2 * cluster + (CCW), as the wheel13 set; 0 is kept for still."""
    return 1 + 2 * np.asarray(c) + (np.asarray(direction) > 0)


def frame_states(mouse, eid, k=10, directed=True, t=None):
    """State of every 60 Hz design-matrix frame: 0 = not in a (task, non-artefact) movement; else the movement's
    cluster + 1, or with directed = True its directed state (movement_state). -> (t, states)."""
    if t is None:
        t, _ = session_wheel(mouse, eid)
    L = pd.read_parquet(LABEL_DIR / f'labels_K{k}_{eid}_{mouse}.pqt')
    L = L[L.in_task]
    st = movement_state(L[f'c{k}'], L.direction) if directed else L[f'c{k}'].to_numpy() + 1
    out = np.zeros(len(t), int)
    for on, off, s in zip(L.onset.to_numpy(), L.offset.to_numpy(), st):
        i0, i1 = np.searchsorted(t, [on, off])
        out[i0:i1] = s
    return t, out


def _paper_epoch_one(mouse, eid):
    import ld1_wheel_params as lwp
    L = pd.read_parquet(LABEL_DIR / f'labels_K10_{eid}_{mouse}.pqt', columns=['movement', 'onset'])
    return L.assign(paper_epoch=lwp.assign_epoch(L.onset.to_numpy(), lwp.epoch_bounds(session_trials(mouse, eid))),
                    eid=eid)[['eid', 'movement', 'paper_epoch']]


def paper_epochs(n_jobs=8):
    """The paper's trial epoch (Pre-quiescence / Quiescence / Choice / ITI / other) at each movement's onset."""
    c = sessions()
    return pd.concat(Parallel(n_jobs=n_jobs)(delayed(_paper_epoch_one)(m, e) for m, e in zip(c.mouse, c.eid)),
                     ignore_index=True)


# ------------------------------------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------------------------------------
def plot_summary(summ):
    plt = ks._style()
    tr = pd.read_csv(TRAIN_KSEL / 'summary.csv', index_col='K') if (TRAIN_KSEL / 'summary.csv').exists() else None
    kk = summ.index.values
    fig, axs = plt.subplots(2, 3, figsize=(10, 5))
    a = axs[0, 0]
    a.plot(kk, summ.ll_train, 'o-', label='fitted mice'); a.plot(kk, summ.ll_heldout, 'o-', label='held-out mice')
    a.fill_between(kk, summ.ll_heldout - summ.ll_heldout_sd, summ.ll_heldout + summ.ll_heldout_sd, alpha=.2, color='C1')
    a.set_title('log-likelihood / movement'); a.legend(frameon=False)
    a = axs[0, 1]
    a.plot(kk, summ.ll_train - summ.ll_heldout, 'o-', color='k', label='proficient')
    if tr is not None:
        a.plot(tr.index, tr.ll_train - tr.ll_heldout, 'o--', color='.6', ms=3, label='training (2count)')
    a.set_title('gap: fitted − held-out mice'); a.legend(frameon=False)
    a = axs[0, 2]
    a.plot(kk, summ.bic_per_mov, 'o-', color='k'); a.set_title('BIC / movement (pool)')
    a.axvline(summ.bic_per_mov.idxmin(), color='.7', lw=.8, ls='--')
    a = axs[1, 0]
    if 'ari_seed' in summ:
        a.plot(kk, summ.ari_seed, 'o-', label='other GMM seeds'); a.plot(kk, summ.ari_pool, 'o-', label='independent pool')
        if 'ari_training_fit' in summ:
            s = summ.ari_training_fit.dropna()
            a.plot(s.index, s, 's-', color='C2', label='training fit, same K')
        if tr is not None:
            a.plot(tr.index, tr.ari_pool, 'o--', color='.6', ms=3, label='training: independent pool')
        a.legend(frameon=False, fontsize=6)
    a.set_ylim(0, 1); a.set_title('stability (ARI with the K fit)')
    a = axs[1, 1]
    a.plot(kk, summ.pct_mice_using_median, 'o-', label='median cluster'); a.plot(kk, summ.pct_mice_using_min, 'o-', label='least-used cluster')
    a2 = a.twinx(); a2.bar(kk, summ.n_clusters_le25pct_mice, width=1.2, color='C3', alpha=.3)
    a2.set_ylabel('clusters used by ≤ 25 % of mice', color='C3'); a2.spines['right'].set_visible(True)
    a.set_ylim(0, 105); a.set_title('% of mice using a cluster'); a.legend(frameon=False, loc='lower left')
    a = axs[1, 2]
    for col, lbl in [('NMI_mouse', 'mouse'), ('NMI_session', 'session'), ('NMI_lab', 'lab'), ('NMI_epoch', 'task epoch'),
                     ('NMI_mouse_shuffled', 'mouse, shuffled')]:
        a.plot(kk, summ[col], 'o-', label=lbl)
    a.set_title('NMI of labels with …'); a.legend(frameon=False, fontsize=6)
    for a in axs.flat:
        a.set_xlabel('K'); a.set_xticks(kk)
    fig.suptitle(f'K selection, proficient sessions ({FIT_COHORT}: {len(sessions())} sessions, 2-count detector), pool {N_PER_MOUSE} movements per mouse',
                 fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'summary.png'); plt.close(fig)


def plot_usage(k, P0):
    plt = ks._style()
    D = pd.read_csv(RES_DIR / f'clusters_K{k}.csv', index_col=0)
    lab = np.load(RES_DIR / f'labels_pool0_K{k}.npy')
    col = ks._colours(D)
    P = P0.assign(c=lab)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3), gridspec_kw=dict(width_ratios=[1.2, 1, 1.2]))
    ep = pd.crosstab(P.epoch.astype(str), P.c, normalize='index').reindex(columns=range(k), fill_value=0)
    im = axs[0].imshow(np.log2(ep / ep.mean(0)).values, aspect='auto', cmap='RdBu_r', vmin=-1.5, vmax=1.5)
    axs[0].set_yticks(range(len(ep)), ep.index); axs[0].set_xticks(range(k))
    axs[0].set_title('share per task epoch, log2 vs the cluster mean'); plt.colorbar(im, ax=axs[0], fraction=.03)
    axs[1].bar(range(k), D.pct_mice_using, color=col)
    axs[1].axhline(75, color='.6', lw=.6, ls='--'); axs[1].axhline(25, color='.6', lw=.6, ls='--')
    axs[1].set_ylim(0, 100); axs[1].set_xticks(range(k)); axs[1].set_title('% of mice using the cluster')
    lb = pd.crosstab(P.lab, P.c, normalize='index').reindex(columns=range(k), fill_value=0)
    im = axs[2].imshow(np.log2(lb / lb.mean(0)).values, aspect='auto', cmap='RdBu_r', vmin=-1.5, vmax=1.5)
    axs[2].set_yticks(range(len(lb)), [f'{l} ({P[P.lab == l].mouse.nunique()})' for l in lb.index], fontsize=6)
    axs[2].set_xticks(range(k)); axs[2].set_title('share per lab (n mice), log2 vs the cluster mean')
    plt.colorbar(im, ax=axs[2], fraction=.03)
    for a in axs:
        a.set_xlabel('cluster')
        for t, c in zip(a.get_xticklabels(), col):
            t.set_color(c)
    plt.tight_layout()
    fig.savefig(FIG_DIR / f'usage_K{k}.png'); plt.close(fig)


def plots(kk):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary(pd.read_csv(RES_DIR / 'summary.csv', index_col='K'))
    ks.RES_DIR, ks.FIG_DIR = RES_DIR, FIG_DIR          # k_selection.plot_shapes reads clusters / labels from here
    S0, P0 = load_pool(POOL_SEEDS[0])
    for k in kk:
        if (RES_DIR / f'clusters_K{k}.csv').exists():
            ks.plot_shapes(k, S0, P0)
            plot_usage(k, P0)
    print('figures in', FIG_DIR)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ks', type=int, nargs='+', default=KS)
    ap.add_argument('--n-jobs', type=int, default=12)
    ap.add_argument('--stage', choices=['fit', 'stability', 'all', 'plots', 'label'], default='all')
    ap.add_argument('--label-k', type=int, default=10)
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    if a.stage == 'label':
        print(label_all(a.label_k, n_jobs=a.n_jobs))
        sys.exit()
    if a.stage != 'plots':
        build_pools()
    if a.stage in ('fit', 'all'):
        print(run_fit(a.ks, a.n_jobs).round(3).to_string(), flush=True)
    if a.stage in ('stability', 'all'):
        print(run_stability(a.ks, a.n_jobs).round(3).to_string(), flush=True)
    plots(a.ks)

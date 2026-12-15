"""
Syllable (and wheel-state) use vs learning speed: loaders and mouse-level statistics for
representation_learning/syllables/.

Two data sources:
  * load_stage(stage): the left-paw (single camera) syllables of one training stage (Early = session 1, Late = last
    training session, Pre-rec = biased, Proficient), via paper-individuality/learning_individuality/syllable_data.py
    (newest file for its default SYLLABLES) and session_filters' QC exclusions -- the same files and screens as
    syllable_correlations.ipynb / lda_trajectories, so the four stages share one state space.
  * load_features(k_wheel): the paper's proficient LDA features (both-paw syllables + wheel states), see below.

The proficient part was copied (not moved) from paper-individuality/non_emerging/session_metric_individuality.ipynb,
Part 1, restricted to the two learning-speed measures, and extended with the proficient wheel-movement states. That
notebook stays the source of fig_ld1 D/E and is unchanged.

Sessions / features: the cached LDA feature matrices of 4_mice/wheel_lda_test.py
(data/syllable_sweeps/wheel/features_wheel<K>.pqt): the 260 proficient sessions / 56 mice of the paper's LDA, one row
per session = mean over its trials of the one-hot codes per trial bin (4 epochs x 10 bins):
    syllables  7 paw one-hots (paw state 1 = dropped reference) + whisk + lick  -> 360 columns
    wheel      K_WHEEL - 1 wheel one-hots (state 0 = still dropped)             -> 40 (K_WHEEL - 1) columns
The syllable part is byte-identical to the production features (wheel_lda_test docstring). Dropped references are
reconstructed (paw 1 = 1 - other paw states; still = 1 - wheel states), so every state is shown.

Learning speed (one value per MOUSE):
    log_training  log(training_days) from paper-individuality/learning_prediction/training_time_05-05-2026 (scored at graduation);
                  mice with log value exactly 0 or 1 dropped (LDA_behavior's pipeline-artefact rule)
    log_to_3lv    log(ordinal of the first session with >= 3 contrasts), vigor/wheel/wheel_preprocessing;
                  left-censored mice (already >= 3 contrasts on their first recorded session) and mice that never
                  reach 3 contrasts dropped. rho ~ .7 with log_training: not independent.

Correlations are at the MOUSE level (mouse-mean usage vs the mouse's learning speed; null = learning speed permuted
across mice), the only unit that is not pseudoreplicated for a per-mouse trait.
"""
import sys
import pathlib
import pickle
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PI = REPO / 'paper-individuality'
for _d in (PI, PI / 'learning_individuality', PI / 'vigor' / 'wheel'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

FEATURE_DIR = PI / 'data' / 'syllable_sweeps' / 'wheel'
WHEEL_MODEL_DIR = PI / 'data' / 'wheel_movement_states'
TRAINING_FILE = REPO / 'paper-individuality' / 'learning_prediction' / 'training_time_05-05-2026'
N_PAW, N_BINS, EPOCHS = 8, 40, ('Quiescence', 'Stimulus', 'Choice', 'ITI')     # 4 epochs x 10 bins
EPOCH_OF_BIN = np.repeat(np.arange(4), 10)
SYLLABLES = [f'Paw {i}' for i in range(N_PAW)] + ['Whisk', 'Lick']
SPEED_LABEL = {'log_training': 'learning speed: log training days',
               'log_to_3lv': 'learning speed: log sessions to 3rd contrast'}


# ------------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------------
def load_features(k_wheel=13):
    """-> (syllables (sessions, 40, 10), wheel (sessions, 40, k_wheel), mouse Series indexed by session)."""
    f = pd.read_parquet(FEATURE_DIR / f'features_wheel{k_wheel}.pqt')
    mouse = f.pop('mouse_name')
    X = f.to_numpy(float)
    n_syl, n_wh = (N_PAW - 1 + 2), k_wheel - 1
    assert X.shape[1] == N_BINS * (n_syl + n_wh), f'unexpected feature layout {X.shape}'
    B = X[:, :N_BINS * n_syl].reshape(-1, N_BINS, n_syl)
    paw = B[:, :, :N_PAW - 1]
    syl = np.concatenate([paw[:, :, :1], 1 - paw.sum(2, keepdims=True), paw[:, :, 1:], B[:, :, N_PAW - 1:]], axis=2)
    assert np.nanmax(np.abs(syl[:, :, :N_PAW].sum(2) - 1)) < 1e-9, 'paw states do not sum to 1: layout changed'
    W = X[:, N_BINS * n_syl:].reshape(-1, N_BINS, n_wh)
    wh = np.concatenate([1 - W.sum(2, keepdims=True), W], axis=2)              # state 0 = still
    return syl, wh, mouse


def wheel_state_names(k_wheel=13):
    """'still', then 'U<c> <vigor> CW/CCW' for the sided no-split model (state = 1 + 2c + CCW)."""
    with open(WHEEL_MODEL_DIR / f'model_k{k_wheel}_nosplit_sided.pkl', 'rb') as f:
        d = pickle.load(f)['desc']
    names = ['still']
    for c, r in d.iterrows():
        names += [f'{r.label} {r.vigor} CW', f'{r.label} {r.vigor} CCW']
    return names, d


# Mice whose recorded training does not start naive (checked on Alyx, 2026-11-30): PL034's first session ever is a
# biased session and its first training session is 97 % correct with 4 contrasts; DY_010's first training session
# already has 3 contrasts and is 78 % correct (earlier training never uploaded). Their learning speed is not measured.
EXCLUDE_SPEED = ('PL034', 'DY_010')


def learning_speed():
    """Per-mouse learning speed: DataFrame index mouse_name, columns log_training, log_to_3lv (EXCLUDE_SPEED dropped)."""
    tt = pd.read_parquet(TRAINING_FILE)
    tt['log_training'] = np.log(tt['training_days'])
    tt = tt[~tt['log_training'].isin([0, 1]) & ~tt.mouse_name.isin(EXCLUDE_SPEED)].set_index('mouse_name')
    import wheel_preprocessing as wp
    to3 = wp.sessions_to_n_levels(n=3, persist=1)
    to3 = to3[(to3 > 1) & to3.notna()].drop(index=list(EXCLUDE_SPEED), errors='ignore')
    out = pd.DataFrame({'log_training': tt['log_training']})
    return out.join(np.log(to3.astype(float)).rename('log_to_3lv'), how='outer')


def mouse_lab():
    """Lab per mouse from the QC sheet's rig names (as representation_learning/archive/representation_learning_v0/dataset_overview)."""
    import session_filters as sf
    sheet = sf.load_session_table()[['mouse_name', 'rig_name']].dropna()
    sheet['lab'] = sheet.rig_name.str.extract(r'_iblrig_(.+?)_(?:ephys|behavior)')[0].replace({'angelaki': 'angelakilab'})
    return sheet.groupby('mouse_name').lab.agg(lambda v: v.mode().iloc[0])


# ------------------------------------------------------------------------------------------------
# Mouse-level correlation profiles
# ------------------------------------------------------------------------------------------------
def mouse_means(series, mouse):
    """(sessions, bins, states) -> (mice, bins, states) means, and the mouse order."""
    m = pd.Index(pd.unique(mouse))
    idx = m.get_indexer(mouse)
    out = np.zeros((len(m), *series.shape[1:]))
    np.add.at(out, idx, series)
    return out / np.bincount(idx)[:, None, None], m


def _colwise_r(Mat, v):
    Mc = Mat - Mat.mean(0, keepdims=True)
    vc = v - v.mean()
    den = np.sqrt((Mc ** 2).sum(0)) * np.sqrt((vc ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (Mc.T @ vc) / den, np.nan)


def profile(series, mouse, speed, n_perms=1000, seed=0, lab=None):
    """Per-(bin, state) Pearson r across mice between mouse-mean usage and learning speed.

    Null: learning speed permuted across mice (or within lab if `lab` is given: mouse -> lab Series).
    Returns dict(r, lo, hi (pointwise 95 % band), p_max (family-wise: max |r| over all cells vs the null max),
    n_out, n_cells, n_mice)."""
    M, mice = mouse_means(series, mouse)
    v = speed.reindex(mice).to_numpy(float)
    ok = np.isfinite(v)
    M, v, mice = M[ok], v[ok], mice[ok]
    shape = M.shape[1:]
    Mat = M.reshape(len(M), -1)
    r = _colwise_r(Mat, v)
    rng = np.random.default_rng(seed)
    groups = None if lab is None else pd.Series(lab).reindex(mice).fillna('unknown').to_numpy()
    null = np.empty((n_perms, Mat.shape[1]))
    for p in range(n_perms):
        if groups is None:
            vp = rng.permutation(v)
        else:
            vp = v.copy()
            for g in np.unique(groups):
                w = np.flatnonzero(groups == g)
                vp[w] = rng.permutation(v[w])
        null[p] = _colwise_r(Mat, vp)
    lo, hi = np.nanpercentile(null, [2.5, 97.5], axis=0)
    p_max = (np.nanmax(np.abs(null), 1)[:, None] >= np.abs(r)[None]).mean(0)
    out = dict(r=r.reshape(shape), lo=lo.reshape(shape), hi=hi.reshape(shape), p_max=p_max.reshape(shape),
               n_mice=len(v), n_cells=r.size)
    out['n_out'] = int(((out['r'] < out['lo']) | (out['r'] > out['hi'])).sum())
    out['p_family'] = float((np.nanmax(np.abs(null), 1) >= np.nanmax(np.abs(r))).mean())
    return out


def summary_table(series, names, mouse, speed, lab=None, n_perms=2000, seed=0):
    """Coarse version: usage per state over the whole trial and per epoch (mouse means) vs learning speed.
    Spearman rho; permutation p across mice and within lab; BH-FDR over the table."""
    from scipy.stats import spearmanr, rankdata
    M, mice = mouse_means(series, mouse)
    v = speed.reindex(mice).to_numpy(float)
    ok = np.isfinite(v)
    M, v, mice = M[ok], v[ok], mice[ok]
    groups = None if lab is None else pd.Series(lab).reindex(mice).fillna('unknown').to_numpy()
    rng = np.random.default_rng(seed)
    rv = rankdata(v)
    perms_free = np.array([rng.permutation(rv) for _ in range(n_perms)])
    if groups is not None:
        perms_lab = np.tile(rv, (n_perms, 1))
        for g in np.unique(groups):
            w = np.flatnonzero(groups == g)
            for p in range(n_perms):
                perms_lab[p, w] = rng.permutation(rv[w])
    z = lambda a: (a - a.mean(-1, keepdims=True)) / a.std(-1, keepdims=True)
    Zf = z(perms_free)
    Zl = z(perms_lab) if groups is not None else None
    rows = []
    windows = [('whole trial', slice(None))] + [(e, EPOCH_OF_BIN == i) for i, e in enumerate(EPOCHS)]
    for wname, sel in windows:
        U = M[:, sel, :].mean(1)
        for s, nm in enumerate(names):
            x = rankdata(U[:, s])
            if x.std() == 0:
                continue
            xz = z(x)
            rho = float(xz @ z(rv) / len(x))
            row = dict(window=wname, state=nm, rho=rho, p=float((np.abs(Zf @ xz / len(x)) >= abs(rho) - 1e-12).mean()))
            if Zl is not None:
                row['p_within_lab'] = float((np.abs(Zl @ xz / len(x)) >= abs(rho) - 1e-12).mean())
            rows.append(row)
    T = pd.DataFrame(rows)
    for col in [c for c in T if c.startswith('p')]:
        T[col.replace('p', 'q', 1)] = _bh(T[col].to_numpy())
    T.attrs['n_mice'] = len(v)
    return T


# ------------------------------------------------------------------------------------------------
# Training-stage syllables (single-camera state space, shared by all four stages)
# ------------------------------------------------------------------------------------------------
STAGES = ('Early', 'Late', 'Pre-rec', 'Proficient')
TRIAL_EPOCHS = ['Pre-quiescence', 'Quiescence', 'Choice', 'ITI']


def load_stage(stage, qc='filtered_out'):
    """One stage's syllables -> (recon (sessions, 40 bins, features), mouse array, session array, feature names).

    As syllable_correlations.build_multi_timepoint: proficient QC exclusions removed from every file, then the
    stage's own exclusion list; trials with a missing epoch dropped; per session the mean over its trials of
    syllable_data.binarize, reference states restored with syllable_data.reconstruct."""
    import syllable_data as sdat
    from session_filters import exclusions_by_timepoint
    excl = exclusions_by_timepoint(qc)
    n_paw, n_wheel = sdat.n_states(**sdat.SYLLABLES)
    seq = pd.read_parquet(sdat.syllable_file(stage, **sdat.SYLLABLES))
    seq['session'] = seq['sample'].str[:36]
    seq = seq[~seq.session.isin(excl['Proficient']) & ~seq.session.isin(excl.get(stage, []))]
    design = (seq.pivot(index=['mouse_name', 'session', 'sample', 'trial_type'], columns='broader_label',
                        values='binned_sequence').reset_index().dropna())
    codes = np.vstack(design[TRIAL_EPOCHS].apply(lambda r: np.hstack(r), axis=1))
    F = pd.DataFrame(sdat.binarize(codes, n_paw, n_wheel))
    F['session'] = design['session'].values
    per = F.groupby('session', sort=True).mean()
    recon = sdat.reconstruct(per.to_numpy(), n_paw, n_wheel)
    mouse = design.drop_duplicates('session').set_index('session').mouse_name.reindex(per.index).to_numpy()
    return recon, mouse, per.index.to_numpy(), sdat.feature_names(n_paw, n_wheel)


# ------------------------------------------------------------------------------------------------
# One mouse-level test
# ------------------------------------------------------------------------------------------------
def mouse_test(x, speed, lab=None, n_perms=10000, seed=0):
    """Spearman rho across mice between a per-mouse value x (Series indexed by mouse) and learning speed, with a
    permutation p (speed shuffled across mice) and, if `lab` (mouse -> lab) is given, a within-lab permutation p
    (speed shuffled only among mice of the same lab: asks for the relation BEYOND labs differing)."""
    from scipy.stats import rankdata
    d = pd.DataFrame({'x': x, 'y': speed.reindex(x.index)}).dropna()
    rx, ry = rankdata(d.x), rankdata(d.y)
    z = lambda a: (a - a.mean(-1, keepdims=True)) / a.std(-1, keepdims=True)
    rho = float(z(rx) @ z(ry) / len(d))
    rng = np.random.default_rng(seed)
    P = np.array([rng.permutation(ry) for _ in range(n_perms)])
    out = dict(rho=rho, p=float((np.abs(z(P) @ z(rx) / len(d)) >= abs(rho) - 1e-12).mean()), n=len(d))
    if lab is not None:
        g = pd.Series(lab).reindex(d.index).fillna('unknown').to_numpy()
        PL = np.tile(ry, (n_perms, 1))
        for gg in np.unique(g):
            w = np.flatnonzero(g == gg)
            for p in range(n_perms):
                PL[p, w] = rng.permutation(ry[w])
        out['p_within_lab'] = float((np.abs(z(PL) @ z(rx) / len(d)) >= abs(rho) - 1e-12).mean())
    return out


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    out = np.empty_like(adj)
    out[o] = np.clip(adj, 0, 1)
    return out


def _bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out

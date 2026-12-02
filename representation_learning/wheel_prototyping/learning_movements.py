"""
Wheel movement clusters fitted ACROSS LEARNING (prototype, few mice) -- for the learning tensor.

Unlike the proficient model (segmentation/wheel_movement_clusters.py, fitted on expert sessions only, few states
for the LDA), the clusters here are fitted on a pool sampled evenly over each mouse's whole learning curve, with
more clusters (K up to 40), to see what movement types exist early vs late and whether they recur across mice.

Movements / shapes exactly as the proficient model: IBL alf `wheelMoves` intervals, +-50 ms pad, signed absolute
velocity (rad/s, CCW +) time-normalised to 200 bins, 60 Hz velocity (training / biased: the 200 Hz wheel-only design
matrices averaged into 1/60 s bins, as wheel_states_stages; proficient: the BWM design matrices' avg_wheel_vel).

Stages per mouse: its training sessions (training_wheel_200Hz manifest, session_index order) cut into N_TRAIN_BINS
equal parts of ITS OWN curve (T1..T5; T1 contains session 1), then Pre-rec (biased, QC sheet) and Proficient
(LDA cohort sessions).

Features: PCA (95 % variance) of the signed shapes + log10 duration, z-scored, one full-covariance GMM per K. No
direction split: direction lives in the signed shape. Clusters are numbered by direction (CW, both, CCW), then
median peak speed.

Caches (new files only): data/training/wheel_learning_shapes/{shapes_<eid>_<mouse>.npy, info_<eid>_<mouse>.pqt}

    python learning_movements.py fetch        # download missing wheelMoves / build missing biased DMs
    python learning_movements.py shapes       # extract + cache the movement shapes of every cohort session
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = pathlib.Path(__file__).resolve().parent
REPO_ = HERE.parents[1]
sys.path.insert(0, str(REPO_ / 'paper-individuality' / 'learning_individuality' / 'wheel'))   # wheel_states_stages
import wheel_states_stages as ws          # noqa: E402  (sets the sys.path for wheel_movement_clusters)
import wheel_movement_clusters as wmc     # noqa: E402

MICE = ['NYU-46', 'DY_016', 'ZFM-01936', 'CSHL049', 'ZM_2241', 'NR_0019', 'PL015', 'UCLA048']
N_TRAIN_BINS = 5
STAGES = [f'T{i + 1}' for i in range(N_TRAIN_BINS)] + ['Pre-rec', 'Proficient']
SHAPES_DIR = ws.TRAIN_DIR / 'wheel_learning_shapes'
LEARNING_FILE = ws.REPO / 'paper-individuality' / 'learning_prediction' / 'training_time_05-05-2026'
MAX_PEAK = 30.0          # rad/s; above = encoder jump artefact (real movements stay < ~15)
N_PER_CELL = 300         # movements per mouse x stage in the fit pool
VAR = 0.95
N_INIT, SEED = 3, 0


# ------------------------------------------------------------------------------------------------
# Cohort
# ------------------------------------------------------------------------------------------------
def training_days():
    return pd.read_parquet(LEARNING_FILE).set_index('mouse_name').training_days


def cohort(mice=MICE):
    """One row per session: mouse, eid, kind (training / biased / proficient), order (session_index for training),
    position (0..1 along the training curve), stage."""
    man = pd.read_csv(ws.DM_TRAINING / 'manifest.csv')
    man = man[man.mouse.isin(mice) & (man.status == 'ok')].sort_values(['mouse', 'session_index'])
    tr = man[['mouse', 'eid', 'session_index']].rename(columns={'session_index': 'order'}).assign(kind='training')
    tr['position'] = tr.groupby('mouse').order.transform(lambda o: (o.rank() - 1) / max(len(o) - 1, 1))
    tr['stage'] = ['T%d' % (min(int(p * N_TRAIN_BINS), N_TRAIN_BINS - 1) + 1) for p in tr.position]
    s = ws.sessions()
    s = s[s.mouse.isin(mice) & s.timepoint.isin(['Pre-rec', 'Proficient'])]
    other = s.rename(columns={'timepoint': 'stage'}).assign(
        kind=lambda d: d.stage.map({'Pre-rec': 'biased', 'Proficient': 'proficient'}), order=np.nan, position=np.nan)
    c = pd.concat([tr, other[tr.columns]], ignore_index=True).drop_duplicates(['mouse', 'eid'])
    c['stage'] = pd.Categorical(c.stage, STAGES, ordered=True)
    return c.sort_values(['mouse', 'stage', 'order']).reset_index(drop=True)


def _fetch_retry(mouse, eid, tries=6):
    """ws._fetch_one, serially, backing off when Alyx rate-limits (HTTP 429)."""
    import time
    for i in range(tries):
        r = ws._fetch_one(mouse, eid)
        if '429' not in r:
            return r
        time.sleep(10 * (i + 1))
    return r


def fetch(c=None):
    c = cohort() if c is None else c
    todo = c[c.kind != 'proficient']
    res = [_fetch_retry(m, e) for m, e in zip(todo.mouse, todo.eid)]
    prof = c[c.kind == 'proficient']
    missing = [(m, e) for m, e in zip(prof.mouse, prof.eid) if not wmc.has_movements('proficient', m, e)]
    if missing:
        wmc.fetch('proficient', missing)
    return pd.Series(res, index=pd.MultiIndex.from_frame(todo[['mouse', 'eid']]))


# ------------------------------------------------------------------------------------------------
# Movements
# ------------------------------------------------------------------------------------------------
def _paths(mouse, eid):
    return SHAPES_DIR / f'shapes_{eid}_{mouse}.npy', SHAPES_DIR / f'info_{eid}_{mouse}.pqt'


def _extract(kind, mouse, eid):
    if kind == 'proficient':
        S, info = wmc.session_shapes('proficient', mouse, eid)
        return S, info.drop(columns=['mouse', 'eid', 'stim_side', 'correct'], errors='ignore')
    if ws._dm_path(mouse, eid) is None or not (ws.MOVES / f'intervals_{eid}_{mouse}.npy').exists():
        return None, None
    t, v, iv, tr = ws.load_stage_session(mouse, eid)
    S, info = wmc.shapes(t, v, iv)
    if len(info):
        ep = [wmc.epoch_of(o, tr) for o in info.onset]
        info['epoch'] = [a for a, _ in ep]
        info['trial'] = [b for _, b in ep]
    return S, info


def cache_one(kind, mouse, eid, overwrite=False):
    fs, fi = _paths(mouse, eid)
    if fs.exists() and fi.exists() and not overwrite:
        return 'cached'
    try:
        S, info = _extract(kind, mouse, eid)
    except Exception as e:
        return f'error: {type(e).__name__}: {e}'[:200]
    if S is None:
        return 'missing input'
    np.save(fs, S.astype(np.float32))
    info.to_parquet(fi)
    return f'ok {len(info)}'


def cache_shapes(c=None, n_jobs=8):
    c = cohort() if c is None else c
    SHAPES_DIR.mkdir(exist_ok=True)
    res = Parallel(n_jobs=n_jobs)(delayed(cache_one)(k, m, e) for k, m, e in zip(c.kind, c.mouse, c.eid))
    return pd.Series(res, index=pd.MultiIndex.from_frame(c[['mouse', 'eid']]))


def load_movements(c=None):
    """All cached movements of the cohort: shapes (n, 200) and one table row per movement with session context.
    Encoder-jump artefacts (peak > MAX_PEAK) dropped."""
    c = cohort() if c is None else c
    Ss, Is = [], []
    for r in c.itertuples(index=False):
        fs, fi = _paths(r.mouse, r.eid)
        if not fs.exists():
            continue
        S, info = np.load(fs), pd.read_parquet(fi)
        if not len(info):
            continue
        info = info.assign(mouse=r.mouse, eid=r.eid, kind=r.kind, stage=r.stage, order=r.order, position=r.position)
        Ss.append(S)
        Is.append(info)
    S, info = np.concatenate(Ss), pd.concat(Is, ignore_index=True)
    ok = (info.peak < MAX_PEAK).to_numpy()
    info = info[ok].reset_index(drop=True)
    info['stage'] = pd.Categorical(info.stage, STAGES, ordered=True)
    info['balance'] = wmc.balance(S[ok])
    info['reversals'] = [wmc.reversals(a) for a in S[ok]]
    info['direction'] = direction(S[ok])
    return S[ok], info


# ------------------------------------------------------------------------------------------------
# Pool and fit
# ------------------------------------------------------------------------------------------------
def sample_pool(info, n_per_cell=N_PER_CELL, seed=SEED):
    """Indices of n_per_cell movements per mouse x stage, split equally over the cell's sessions."""
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in info.groupby(['mouse', 'stage'], observed=True):
        sess = g.groupby('eid').groups
        per = int(np.ceil(n_per_cell / len(sess)))
        take = np.concatenate([rng.choice(ix, min(per, len(ix)), replace=False) for ix in sess.values()])
        idx.append(rng.choice(take, min(n_per_cell, len(take)), replace=False))
    return np.sort(np.concatenate(idx))


def direction(S):
    """+1 / -1 = sign of the FIRST HALF's net travel (CCW +): the direction the movement starts in (matches the
    reported side 0.90 on correct choice movements vs 0.84 for the whole-movement sign, 7_wheel_state_definition)."""
    d = np.sign(S[:, :S.shape[1] // 2].sum(1))
    d[d == 0] = 1
    return d.astype(int)


def align(S):
    """Shapes flipped so that every movement starts positive. A GMM on SIGNED shapes puts mirror images (CW / CCW
    of the same shape) into one origin-centred Gaussian; aligned, a cluster is a shape and direction is a separate
    label (cluster x direction = the state)."""
    return S * direction(S)[:, None].astype(S.dtype)          # keep float32 (full cohort ~ 4.5M x 200)


def order_by_peak(raw, peak, k):
    """Mixture label -> cluster number by median peak speed (0 = slowest)."""
    med = pd.Series(peak).groupby(raw).median().reindex(range(k)).fillna(np.inf)
    return np.array([dict(zip(med.sort_values().index, range(k)))[r] for r in range(k)])


def features_fit(S, duration):
    from sklearn.decomposition import PCA
    pca = PCA().fit(S)
    n_pc = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), VAR) + 1)
    F0 = np.column_stack([pca.transform(S)[:, :n_pc], np.log10(duration)])
    return dict(pca=pca, n_pc=n_pc, MU=F0.mean(0), SD=F0.std(0))


def features(fm, S, duration):
    F = np.column_stack([fm['pca'].transform(S)[:, :fm['n_pc']], np.log10(duration)])
    return (F - fm['MU']) / fm['SD']


def fit_gmm(F, k, n_init=N_INIT, seed=SEED):
    from sklearn.mixture import GaussianMixture
    return GaussianMixture(k, covariance_type='full', n_init=n_init, random_state=seed, reg_covar=1e-4).fit(F)


def order_clusters(raw, balance, peak, k):
    """Mixture label -> cluster number: CW (balance < -.5), both, CCW (> .5) by median balance, then median peak."""
    d = pd.DataFrame({'raw': raw, 'b': balance, 'p': peak}).groupby('raw').median().reindex(range(k))
    d['side'] = np.where(d.b > .5, 2, np.where(d.b < -.5, 0, 1))
    d = d.fillna({'p': np.inf}).sort_values(['side', 'p'])
    return np.array([dict(zip(d.index, range(k)))[r] for r in range(k)])


def describe(lab, info, k):
    """Per cluster: share, median peak / duration / reversals / balance, side, epoch shares."""
    d = info.assign(c=lab)
    g = d.groupby('c')
    out = pd.DataFrame({'share': g.size() / len(d), 'peak': g.peak.median(), 'duration': g.duration.median(),
                        'reversals': g.reversals.median(), 'abs_balance': g.balance.apply(lambda b: b.abs().median()),
                        'CCW_share': g.direction.apply(lambda x: (x > 0).mean())}).reindex(range(k))
    ep = pd.crosstab(d.c, d.epoch, normalize='index').reindex(range(k))
    return out.join(ep)


# ------------------------------------------------------------------------------------------------
# Shared vs mouse-specific
# ------------------------------------------------------------------------------------------------
def mouse_spread(lab, mouse, k):
    """Per cluster, on a mouse-balanced pool: n mice using it (>= 1/4 of the uniform share, i.e. its share in that
    mouse >= 0.25 / k), the largest single-mouse fraction of its members, and its effective number of mice
    (exp entropy of the member distribution over mice)."""
    ct = pd.crosstab(lab, mouse).reindex(range(k), fill_value=0)
    within = ct / ct.sum(0)                         # cluster share inside each mouse
    frac = ct.div(ct.sum(1).replace(0, np.nan), axis=0)       # mouse composition of each cluster
    eff = np.exp(-(frac * np.log(frac.where(frac > 0))).sum(1))
    return pd.DataFrame({'n_mice_using': (within >= .25 / k).sum(1), 'top_mouse_frac': frac.max(1),
                         'eff_n_mice': eff})


def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return normalized_mutual_info_score(a, b)


def heldout_ll(S, info, pool, k, n_folds=4, seed=SEED):
    """Leave-mice-out: fit features + GMM on the pool of the other mice; mean log-likelihood per movement of the
    pool movements of the held-out mice vs the fitted ones (same fold)."""
    mice = np.array(sorted(info.mouse.unique()))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(mice), n_folds)
    rows = []
    for f, held in enumerate(folds):
        is_held = info.mouse.iloc[pool].isin(held).to_numpy()
        tr_ix, te_ix = pool[~is_held], pool[is_held]
        fm = features_fit(S[tr_ix], info.duration.iloc[tr_ix])
        gm = fit_gmm(features(fm, S[tr_ix], info.duration.iloc[tr_ix]), k, n_init=1)
        rows.append(dict(k=k, fold=f, ll_train=gm.score(features(fm, S[tr_ix], info.duration.iloc[tr_ix])),
                         ll_heldout=gm.score(features(fm, S[te_ix], info.duration.iloc[te_ix]))))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    c = cohort()
    print(c.groupby(['mouse', 'stage'], observed=True).size().unstack())
    if 'fetch' in sys.argv[1:]:
        r = fetch(c)
        print(r.str.split(':').str[0].value_counts())
        print(r[r.str.contains('error')])
    if 'shapes' in sys.argv[1:]:
        r = cache_shapes(c)
        print(r.str.split(' ').str[0].value_counts())
        print(r[~r.str.startswith(('ok', 'cached'))])

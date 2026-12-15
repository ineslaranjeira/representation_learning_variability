"""
Wheel-movement segmentation over the whole learning curve: final pipeline (all mice, training sessions).

Prototyped in representation_learning/wheel_prototyping (notebooks 9-12, learning_movements.py) on 8-16 mice;
this module runs the same procedure on the full cohort.

Cohort: every training session of the 102 mice in the 200 Hz wheel design-matrix manifest
(paper-individuality/data/training/training_wheel_200Hz/manifest.csv). Biased / proficient sessions are NOT
included (different rig for proficient; Pre-rec looked like T5 in the prototype). Stages per mouse = its training
sessions cut into N_STAGES equal parts of ITS OWN curve (T1..T5; T1 holds session 1).

Movements: IBL alf `wheelMoves` intervals, +-50 ms pad, signed velocity (rad/s, CCW +) at 60 Hz, time-normalised
to 200 bins (wheel_movement_clusters.shapes). Encoder-jump artefacts (peak > MAX_PEAK) are dropped.
Shapes are SIGN-ALIGNED (flipped so each starts positive); direction (sign of the first half) is a separate label,
so a state = shape cluster x direction.

Fit pool: N_PER_CELL movements per mouse x stage, split equally across the cell's sessions -> every mouse and
every stage weighs the same. Features = PCA (95 % variance) of the aligned shapes + log10 duration, z-scored;
one full-covariance GMM per K.

Caches (data/training/wheel_segmentation/)
  intervals_fixed/   movement intervals, fixed thresholds (see INTERVALS below)
  shapes/            per-session shapes + movement table, {shapes,info}_<eid>_<mouse>
  pool_*, k_selection/
(INTERVALS = 'alyx' uses the stored Alyx intervals and the prototype's cache data/training/wheel_learning_shapes/.)

    python wheel_segmentation.py fetch     # (alyx mode) download + cache any training session still missing
    python wheel_segmentation.py shapes    # recompute fixed-threshold intervals + shapes for every session
    python wheel_segmentation.py pool      # build and save the fit pool (seed 0)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import time
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PI = REPO / 'paper-individuality'
for _d in (PI, PI / 'learning_individuality', PI / 'learning_individuality' / 'wheel', PI / 'segmentation'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import wheel_states_stages as ws          # noqa: E402  training DMs, wheelMoves fetch, 60 Hz loader
import wheel_movement_clusters as wmc     # noqa: E402  shapes, epochs, balance, reversals

MANIFEST = ws.DM_TRAINING / 'manifest.csv'
OUT_DIR = ws.TRAIN_DIR / 'wheel_segmentation'
# Movement intervals: Alyx `wheelMoves` were cut with thresholds in ENCODER COUNTS, i.e. 4x apart in radians
# between sessions extracted as X4 vs X1, and the stored training sessions mix both (training rigs are all X1 /
# Bpod). INTERVALS = 'fixed' recomputes every session from the design-matrix position with ONE threshold in
# radians (IBL's 8 / 1.5 counts at X1 resolution = 0.049 / 0.0092 rad, the finest every session supports);
# 'alyx' uses the stored intervals (and the prototype's shape cache).
INTERVALS = 'fixed'
ENC_RES_X1 = 1024
# Detector version (environment variable WHEEL_DETECTOR, so joblib workers inherit it): '8count' = the original
# segmentation (8 counts within 200 ms, onset 1.5 counts); '2count' = the finer detector (2 / 1 counts,
# 9_finer_detection_preview). Each version writes to its own folders (suffix '' for 8count, '_2count' otherwise).
DETECTORS = {'8count': (8, 1.5), '2count': (2, 1)}       # (pos_thresh, pos_thresh_onset) in X1 encoder counts
DETECTOR = os.environ.get('WHEEL_DETECTOR', '8count')
assert DETECTOR in DETECTORS, f'WHEEL_DETECTOR must be one of {list(DETECTORS)}'
SUFFIX = '' if DETECTOR == '8count' else f'_{DETECTOR}'
MOVES_FIXED = OUT_DIR / f'intervals_fixed{SUFFIX}'
SHAPES_DIR = OUT_DIR / f'shapes{SUFFIX}' if INTERVALS == 'fixed' else ws.TRAIN_DIR / 'wheel_learning_shapes'
LEARNING_FILE = REPO / 'paper-individuality' / 'learning_prediction' / 'training_time_05-05-2026'

N_STAGES = 5
STAGES = [f'T{i + 1}' for i in range(N_STAGES)]
MAX_PEAK = 30.0          # rad/s; above = encoder jump artefact (real movements stay < ~15)
N_PER_CELL = 300         # movements per mouse x stage in the fit pool
VAR = 0.95
N_INIT, SEED = 3, 0


# ------------------------------------------------------------------------------------------------
# Cohort
# ------------------------------------------------------------------------------------------------
def cohort(mice=None):
    """One row per training session: mouse, eid, order (session_index), position (0..1 along the mouse's training
    curve), stage (T1..T5)."""
    man = pd.read_csv(MANIFEST)
    man = man[man.status == 'ok']
    if mice is not None:
        man = man[man.mouse.isin(mice)]
    c = man[['mouse', 'eid', 'session_index']].rename(columns={'session_index': 'order'})
    c = c.sort_values(['mouse', 'order']).reset_index(drop=True)
    c['position'] = c.groupby('mouse').order.transform(lambda o: (o.rank() - 1) / max(len(o) - 1, 1))
    c['stage'] = pd.Categorical(['T%d' % (min(int(p * N_STAGES), N_STAGES - 1) + 1) for p in c.position],
                                STAGES, ordered=True)
    return c


def training_days():
    return pd.read_parquet(LEARNING_FILE).set_index('mouse_name').training_days


def mouse_lab():
    """Lab per mouse: most common rig lab over the mouse's QC-sheet rows (as archive/representation_learning_v0/dataset_overview.ipynb)."""
    import session_filters as sf
    sheet = sf.load_session_table()[['mouse_name', 'rig_name']].dropna()
    sheet['lab'] = sheet.rig_name.str.extract(r'_iblrig_(.+?)_(?:ephys|behavior)')[0].replace({'angelaki': 'angelakilab'})
    lab = sheet.groupby('mouse_name').lab.agg(lambda v: v.mode().iloc[0])
    return pd.concat([lab, pd.Series({'NYU-11': 'angelakilab'})]).groupby(level=0).first()


# ------------------------------------------------------------------------------------------------
# Per-session movement cache
# ------------------------------------------------------------------------------------------------
def _paths(mouse, eid):
    return SHAPES_DIR / f'shapes_{eid}_{mouse}.npy', SHAPES_DIR / f'info_{eid}_{mouse}.pqt'


def has_shapes(mouse, eid):
    return all(p.exists() for p in _paths(mouse, eid))


def _fetch_retry(mouse, eid, tries=6):
    """wheelMoves download, serial, backing off when Alyx rate-limits (HTTP 429)."""
    for i in range(tries):
        r = ws._fetch_one(mouse, eid)
        if '429' not in r:
            return r
        time.sleep(10 * (i + 1))
    return r


def movement_thresholds():
    """(pos_thresh, pos_thresh_onset) in rad: the DETECTOR's encoder counts at X1 resolution (IBL's 8 / 1.5 by default)."""
    import brainbox.behavior.wheel as wh
    return tuple(wh.cm_to_rad(wh.samples_to_cm(np.array(DETECTORS[DETECTOR]), resolution=ENC_RES_X1)))


def fixed_intervals(mouse, eid, overwrite=False):
    """Movement intervals recomputed from the 200 Hz design-matrix position with the fixed thresholds (IBL's
    extract_wheel_moves procedure: 1 kHz interpolation + brainbox movements). Reproduces the Alyx intervals
    99-100 % when given the same thresholds. Cached in MOVES_FIXED."""
    f = MOVES_FIXED / f'intervals_{eid}_{mouse}.npy'
    if f.exists() and not overwrite:
        return np.load(f)
    import brainbox.behavior.wheel as wh
    d = ws._dm_path(mouse, eid)
    dm = pd.read_parquet(d / f'design_matrix_{eid}_{mouse}', columns=['times', 'position'])
    ok = dm.position.notna().to_numpy()
    t, p = dm.times.to_numpy()[ok], dm.position.to_numpy()[ok]
    th, th_on = movement_thresholds()
    pos, tt = wh.interpolate_position(t, p, freq=1000)
    on, off, *_ = wh.movements(tt, pos, freq=1000, pos_thresh=th, pos_thresh_onset=th_on)
    iv = np.c_[on, off]
    MOVES_FIXED.mkdir(parents=True, exist_ok=True)
    np.save(f, iv)
    return iv


def cache_one(mouse, eid, overwrite=False):
    """Extract the movement shapes of one training session (60 Hz velocity) + their epoch / trial."""
    fs, fi = _paths(mouse, eid)
    if fs.exists() and fi.exists() and not overwrite:
        return 'cached'
    if ws._dm_path(mouse, eid) is None:
        return 'missing input'
    if INTERVALS == 'alyx' and not (ws.MOVES / f'intervals_{eid}_{mouse}.npy').exists():
        return 'missing input'
    try:
        t, v, iv, tr = ws.load_stage_session(mouse, eid)
        if INTERVALS == 'fixed':
            iv = fixed_intervals(mouse, eid, overwrite)
        S, info = wmc.shapes(t, v, iv)
        if len(info):
            ep = [wmc.epoch_of(o, tr) for o in info.onset]
            info['epoch'] = [a for a, _ in ep]
            info['trial'] = [b for _, b in ep]
    except Exception as e:
        return f'error: {type(e).__name__}: {e}'[:200]
    SHAPES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(fs, S.astype(np.float32))
    info.to_parquet(fi)
    return f'ok {len(info)}'


def fetch_missing(c=None):
    """Download wheelMoves (serially) and cache shapes for every cohort session without a shapes file."""
    c = cohort() if c is None else c
    todo = c[[not has_shapes(m, e) for m, e in zip(c.mouse, c.eid)]]
    out = {}
    for m, e in zip(todo.mouse, todo.eid):
        out[(m, e)] = _fetch_retry(m, e) + ' | ' + cache_one(m, e)
    return pd.Series(out, dtype=object)


def cache_all(c=None, n_jobs=12, overwrite=False):
    """(Re)compute intervals (fixed mode) and shapes for every cohort session, in parallel."""
    from joblib import Parallel, delayed
    c = cohort() if c is None else c
    res = Parallel(n_jobs=n_jobs, verbose=2)(delayed(cache_one)(m, e, overwrite) for m, e in zip(c.mouse, c.eid))
    return pd.Series(res, index=pd.MultiIndex.from_frame(c[['mouse', 'eid']]))


# ------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------
def load_info(c=None):
    """Movement table of the whole cohort (no shapes): one row per movement, with `row` = its row in the session's
    shapes file. Artefacts (peak > MAX_PEAK) dropped."""
    c = cohort() if c is None else c
    out = []
    for r in c.itertuples(index=False):
        fs, fi = _paths(r.mouse, r.eid)
        if not fi.exists():
            continue
        d = pd.read_parquet(fi)
        if not len(d):
            continue
        out.append(d.assign(row=np.arange(len(d)), mouse=r.mouse, eid=r.eid, order=r.order, position=r.position,
                            stage=r.stage))
    info = pd.concat(out, ignore_index=True)
    info = info[info.peak < MAX_PEAK].reset_index(drop=True)
    info['stage'] = pd.Categorical(info.stage, STAGES, ordered=True)
    return info


def load_shapes(info):
    """Shapes (n, 200, float32) of the rows of `info`, read session by session (keeps memory to what is asked)."""
    S = np.empty((len(info), 200), np.float32)
    pos = np.arange(len(info))
    for (m, e), ix in pd.Series(pos).groupby([info.mouse.values, info.eid.values]):
        S[ix.values] = np.load(_paths(m, e)[0], mmap_mode='r')[info.row.values[ix.values]]
    return S


def add_shape_columns(S, info):
    """balance / reversals / direction computed from the (signed) shapes."""
    return info.assign(balance=wmc.balance(S), reversals=[wmc.reversals(a) for a in S], direction=direction(S))


# ------------------------------------------------------------------------------------------------
# Pool
# ------------------------------------------------------------------------------------------------
def sample_pool(info, n_per_cell=N_PER_CELL, seed=SEED):
    """Indices into `info` of n_per_cell movements per mouse x stage, split equally over the cell's sessions."""
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in info.groupby(['mouse', 'stage'], observed=True):
        sess = g.groupby('eid').groups
        per = int(np.ceil(n_per_cell / len(sess)))
        take = np.concatenate([rng.choice(ix, min(per, len(ix)), replace=False) for ix in sess.values()])
        idx.append(rng.choice(take, min(n_per_cell, len(take)), replace=False))
    return np.sort(np.concatenate(idx))


def pool_paths(seed=SEED, n_per_cell=N_PER_CELL):
    tag = f'pool_n{n_per_cell}_seed{seed}'
    return OUT_DIR / f'{tag}_shapes.npy', OUT_DIR / f'{tag}_info.pqt'


def build_pool(info=None, seed=SEED, n_per_cell=N_PER_CELL, overwrite=False):
    """Sample, load and save the fit pool: signed shapes + movement table (with balance / reversals / direction)."""
    fs, fi = pool_paths(seed, n_per_cell)
    if fs.exists() and fi.exists() and not overwrite:
        return np.load(fs), pd.read_parquet(fi)
    info = load_info() if info is None else info
    P = info.iloc[sample_pool(info, n_per_cell, seed)].reset_index(drop=True)
    S = load_shapes(P)
    P = add_shape_columns(S, P)
    OUT_DIR.mkdir(exist_ok=True)
    np.save(fs, S)
    P.to_parquet(fi)
    return S, P


def load_pool(seed=SEED, n_per_cell=N_PER_CELL):
    fs, fi = pool_paths(seed, n_per_cell)
    P = pd.read_parquet(fi)
    P['stage'] = pd.Categorical(P.stage, STAGES, ordered=True)
    return np.load(fs), P


# ------------------------------------------------------------------------------------------------
# Features and fit
# ------------------------------------------------------------------------------------------------
def direction(S):
    """+1 / -1 = sign of the FIRST HALF's net travel (CCW +): the direction the movement starts in."""
    d = np.sign(S[:, :S.shape[1] // 2].sum(1))
    d[d == 0] = 1
    return d.astype(int)


def align(S):
    """Shapes flipped so every movement starts positive (cluster = shape; direction is a separate label)."""
    return S * direction(S)[:, None].astype(S.dtype)


def features_fit(SA, duration, var=VAR):
    from sklearn.decomposition import PCA
    pca = PCA().fit(SA)
    n_pc = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), var) + 1)
    F0 = np.column_stack([pca.transform(SA)[:, :n_pc], np.log10(duration)])
    return dict(pca=pca, n_pc=n_pc, MU=F0.mean(0), SD=F0.std(0))


def features(fm, SA, duration):
    F = np.column_stack([fm['pca'].transform(SA)[:, :fm['n_pc']], np.log10(duration)])
    return (F - fm['MU']) / fm['SD']


def fit_gmm(F, k, n_init=N_INIT, seed=SEED):
    from sklearn.mixture import GaussianMixture
    return GaussianMixture(k, covariance_type='full', n_init=n_init, random_state=seed, reg_covar=1e-4,
                           max_iter=500).fit(F)


def order_by_peak(raw, peak, k):
    """Mixture label -> cluster number by median peak speed (0 = slowest)."""
    med = pd.Series(peak).groupby(raw).median().reindex(range(k)).fillna(np.inf)
    return np.array([dict(zip(med.sort_values().index, range(k)))[r] for r in range(k)])


def describe(lab, info, k):
    """Per cluster: share, median peak / duration / reversals / |balance|, CCW share, epoch shares."""
    d = info.assign(c=lab)
    g = d.groupby('c')
    out = pd.DataFrame({'share': g.size() / len(d), 'peak': g.peak.median(), 'duration': g.duration.median(),
                        'reversals': g.reversals.median(), 'abs_balance': g.balance.apply(lambda b: b.abs().median()),
                        'CCW_share': g.direction.apply(lambda x: (x > 0).mean())}).reindex(range(k))
    return out.join(pd.crosstab(d.c, d.epoch, normalize='index').reindex(range(k)))


# ------------------------------------------------------------------------------------------------
# Shared vs mouse-specific
# ------------------------------------------------------------------------------------------------
def mouse_spread(lab, mouse, k):
    """Per cluster, on a mouse-balanced pool: n mice using it (its share in that mouse >= 0.25 / k), the largest
    single-mouse fraction of its members, and its effective number of mice (exp entropy over mice)."""
    ct = pd.crosstab(lab, mouse).reindex(range(k), fill_value=0)
    within = ct / ct.sum(0)
    frac = ct.div(ct.sum(1).replace(0, np.nan), axis=0)
    eff = np.exp(-(frac * np.log(frac.where(frac > 0))).sum(1))
    return pd.DataFrame({'n_mice_using': (within >= .25 / k).sum(1), 'top_mouse_frac': frac.max(1),
                         'eff_n_mice': eff})


def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return normalized_mutual_info_score(a, b)


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(a, b)


# ------------------------------------------------------------------------------------------------
# Labelling every session with a fitted model
# ------------------------------------------------------------------------------------------------
LABEL_DIR = OUT_DIR / 'labels'


def load_model(k):
    """Saved K-selection fit (k_selection.py): dict(gm, fm, order, k, ...)."""
    import pickle
    with open(OUT_DIR / 'k_selection' / f'gmm_K{k}.pkl', 'rb') as f:
        return pickle.load(f)


def predict(model, S, duration):
    """Cluster (0..k-1, numbered by median peak speed) of signed shapes S."""
    F = features(model['fm'], align(S), np.asarray(duration))
    return model['order'][model['gm'].predict(F)]


def label_session(mouse, eid, models, overwrite=False):
    """Label one session's movements with each K; saves one parquet per session:
    movement table (onset, offset, duration, peak, epoch, trial, direction, artefact) + column c<k> per K
    (-1 = artefact, peak > MAX_PEAK)."""
    ks = list(models)
    out = LABEL_DIR / f'labels_{eid}_{mouse}.pqt'
    if out.exists() and not overwrite:
        d = pd.read_parquet(out)
        if all(f'c{k}' in d for k in ks):
            return 'cached'
    fs, fi = _paths(mouse, eid)
    if not fs.exists():
        return 'missing shapes'
    S, info = np.load(fs), pd.read_parquet(fi)
    d = info.assign(direction=direction(S) if len(S) else [], artefact=(info.peak >= MAX_PEAK).to_numpy())
    ok = ~d.artefact.to_numpy()
    for k in ks:
        lab = np.full(len(d), -1, int)
        if ok.any():
            lab[ok] = predict(models[k], S[ok], d.duration.to_numpy()[ok])
        d[f'c{k}'] = lab
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out)
    return f'ok {len(d)}'


def label_all(ks=(15,), c=None, n_jobs=12, overwrite=False):
    from joblib import Parallel, delayed
    c = cohort() if c is None else c
    models = {k: load_model(k) for k in ks}
    res = Parallel(n_jobs=n_jobs)(delayed(label_session)(m, e, models, overwrite) for m, e in zip(c.mouse, c.eid))
    return pd.Series(res, index=pd.MultiIndex.from_frame(c[['mouse', 'eid']]))


def load_labels(ks, c=None):
    """All labelled movements of the cohort, with session context (artefacts dropped)."""
    c = cohort() if c is None else c
    out = []
    for r in c.itertuples(index=False):
        f = LABEL_DIR / f'labels_{r.eid}_{r.mouse}.pqt'
        if f.exists():
            d = pd.read_parquet(f)
            out.append(d.assign(mouse=r.mouse, eid=r.eid, order=r.order, position=r.position, stage=r.stage))
    d = pd.concat(out, ignore_index=True)
    d = d[~d.artefact].reset_index(drop=True)
    d['stage'] = pd.Categorical(d.stage, STAGES, ordered=True)
    return d[['mouse', 'eid', 'order', 'position', 'stage', 'movement', 'onset', 'offset', 'duration', 'peak',
              'epoch', 'trial', 'direction'] + [f'c{k}' for k in ks]]


def _mean_speed_one(mouse, eid):
    """Per movement: mean |velocity| (rad/s) over the movement itself (the +-50 ms padding of the time-normalised
    shape left out), keyed by the IBL movement index."""
    fs, fi = _paths(mouse, eid)
    if not fs.exists():
        return None
    S, info = np.load(fs), pd.read_parquet(fi)
    if not len(info):
        return None
    nt = S.shape[1]
    pad = np.round(nt * 0.05 / (info.duration.to_numpy() + 0.1)).astype(int)
    idx = np.arange(nt)
    inside = (idx[None, :] >= pad[:, None]) & (idx[None, :] < nt - pad[:, None])
    ms = (np.abs(S) * inside).sum(1) / inside.sum(1)
    return pd.DataFrame({'eid': eid, 'movement': info.movement.to_numpy(), 'mean_speed': ms})


def load_mean_speeds(c=None, n_jobs=12, overwrite=False):
    """Mean speed of every movement of the cohort (cached in OUT_DIR / mean_speed.pqt)."""
    f = OUT_DIR / 'mean_speed.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = cohort() if c is None else c
    out = pd.concat([d for d in Parallel(n_jobs=n_jobs)(delayed(_mean_speed_one)(m, e) for m, e in zip(c.mouse, c.eid))
                     if d is not None], ignore_index=True)
    out.to_parquet(f)
    return out


def _epoch_times_one(mouse, eid):
    """Seconds spent in each trial epoch (as wheel_movement_clusters.epoch_of defines them: pre-stim = trial start ->
    stimulus, response = stimulus -> feedback, post-feedback = feedback -> next trial start / session end) + n trials."""
    d = ws._dm_path(mouse, eid)
    if d is None:
        return None
    tr = pd.read_parquet(d / f'trials_{eid}_{mouse}')
    start = tr.intervals_0.to_numpy(float)
    stim = wmc.stim_times(tr).to_numpy(float)
    fb = tr.feedback_times.to_numpy(float)
    nxt = np.append(start[1:], tr.intervals_1.to_numpy(float)[-1])
    ok = np.isfinite(start) & np.isfinite(stim) & np.isfinite(fb) & (stim >= start) & (fb >= stim) & (nxt >= fb)
    return dict(eid=eid, n_trials=int(ok.sum()), t_pre_stim=float((stim - start)[ok].sum()),
                t_response=float((fb - stim)[ok].sum()), t_post_feedback=float((nxt - fb)[ok].sum()))


def load_epoch_times(c=None, n_jobs=12, overwrite=False):
    """Per session: time in each epoch and number of valid trials (cached in OUT_DIR / epoch_times.pqt)."""
    f = OUT_DIR / 'epoch_times.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = cohort() if c is None else c
    out = pd.DataFrame([r for r in Parallel(n_jobs=n_jobs)(delayed(_epoch_times_one)(m, e) for m, e in zip(c.mouse, c.eid))
                        if r is not None])
    out.to_parquet(f)
    return out


if __name__ == '__main__':
    c = cohort()
    print(f'{c.mouse.nunique()} mice, {len(c)} training sessions')
    if 'fetch' in sys.argv[1:]:
        r = fetch_missing(c)
        print(r.to_string() if len(r) else 'nothing missing')
    if 'shapes' in sys.argv[1:]:
        r = cache_all(c)
        print(r.str.split(' ').str[0].value_counts().to_string())
        print(r[~r.str.startswith(('ok', 'cached'))].to_string())
    if 'pool' in sys.argv[1:]:
        S, P = build_pool(overwrite='--overwrite' in sys.argv)
        print(f'pool: {len(P):,} movements, {P.mouse.nunique()} mice, {P.eid.nunique()} sessions')
        print(P.groupby('stage', observed=True).size().to_string())

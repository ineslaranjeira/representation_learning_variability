"""
Learning milestones: how wheel behaviour becomes conditioned on trial events (representation_learning/learning_milestones/).

    DETECTORS          movement detector versions of wheel_segmentation: '8count' (IBL's default thresholds) and '2count'
                       (finer); each has its own K = 15 movement-type fit and per-session labels
    label_dir(det)     folder of the per-session movement labels of a detector
    first_sessions()   session 1 (first training session in the wheel cohort) of every mouse
    session_moves(mouse, eid, det, n_trials)   labelled movements of the first n_trials trials (artefacts dropped)
    entropy(p)         Shannon entropy in bits
    TYPE_MEAN_SPEED_2C, TYPE_REVERSALS_2C   per-type values of the 2-count K = 15 fit (copied from wheel_cohort's 2count branch)
    session_trials(mouse, eid)              the session's trial table
    session_states(mouse, eid, group_of)    movement intervals of the session with a state per movement (group of its type)
    event_states(...)                       state in each time bin around each event (0 = still, g + 1 = group g, -1 = artefact)
    event_mi(X, n_states)                   I(state; time bin) and its per-bin contribution KL(p(state | bin) || p(state))
    shifted_events(...)                     pseudo-events: the real events circularly shifted by one random offset

The default detector of this folder is '2count' (0_detector_choice: its types are used slightly more evenly on session 1).
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', RL / 'wheel_segmentation'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import wheel_cohort as wc                 # noqa: E402  (imported with the default 8-count detector)

K = 15
DETECTORS = ('8count', '2count')
DET = '2count'
# 2-count K = 15 fit (wheel_cohort.py, `if _wseg.DETECTOR == '2count'` branch): mean |velocity| (rad/s), mean reversals
TYPE_MEAN_SPEED_2C = [0.21, 0.29, 0.37, 0.58, 0.73, 0.92, 0.57, 0.95, 0.65, 0.66, 1.19, 1.15, 1.12, 1.01, 1.72]
TYPE_REVERSALS_2C = [0.27, 2.08, 0.74, 2.82, 1.04, 0.41, 2.03, 1.45, 7.17, 4.62, 1.27, 2.37, 3.36, 8.1, 5.73]
_SEG = pathlib.Path(str(wc.OUT_DIR).removesuffix(wc._wseg.SUFFIX))


def label_dir(det):
    return pathlib.Path(f'{_SEG}{"" if det == "8count" else "_" + det}') / 'labels'


def first_sessions():
    c = wc.cohort()
    return c[c.order == 1].reset_index(drop=True)


def session_moves(mouse, eid, det, n_trials=None):
    """Movements of trials 0..n_trials-1 (None = all trials; movements before trial 0 are dropped)."""
    d = pd.read_parquet(label_dir(det) / f'labels_{eid}_{mouse}.pqt')
    d = d[~d.artefact & d.c15.between(0, K - 1) & (d.trial >= 0)]
    if n_trials is not None:
        d = d[d.trial < n_trials]
    return d


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def session_trials(mouse, eid):
    import wheel_states_stages as ws
    import wheel_movement_clusters as wmc
    tr = pd.read_parquet(ws._dm_path(mouse, eid) / f'trials_{eid}_{mouse}').reset_index(drop=True)
    tr['stim_times'] = wmc.stim_times(tr)
    return tr


def n_states(group_of, direction=False):
    """Number of states: still + groups (x 2 directions if direction)."""
    g = int(np.max(group_of)) + 1
    return 1 + g * (2 if direction else 1)


def session_states(mouse, eid, group_of, det=DET, direction=False):
    """All movements of the session (incl. before trial 0), sorted by onset, with state = group_of[type] + 1 (-1 = artefact).
    direction=True: movements starting clockwise (direction -1) get state + n_groups, so states 1..G = group g starting
    counter-clockwise, G+1..2G = clockwise. Direction = sign of the net travel in the first half of the movement."""
    d = pd.read_parquet(label_dir(det) / f'labels_{eid}_{mouse}.pqt').sort_values('onset')
    ok = ~d.artefact.to_numpy() & (d.c15.to_numpy() >= 0)
    st = np.full(len(d), -1, int)
    st[ok] = np.asarray(group_of)[d.c15.to_numpy()[ok]] + 1
    if direction:
        st[ok] += (int(np.max(group_of)) + 1) * (d.direction.to_numpy()[ok] < 0)
    return d.onset.to_numpy(float), d.offset.to_numpy(float), st


def session_direction_states(mouse, eid, det=DET):
    """Movements of the session with state = 1 if the movement starts counter-clockwise (direction +1), 2 if clockwise,
    -1 = artefact (for the stimulus-side identity MI)."""
    d = pd.read_parquet(label_dir(det) / f'labels_{eid}_{mouse}.pqt').sort_values('onset')
    st = np.where(d.direction.to_numpy() > 0, 1, 2)
    st[d.artefact.to_numpy() | (d.c15.to_numpy() < 0)] = -1
    return d.onset.to_numpy(float), d.offset.to_numpy(float), st


def state_at(t, onset, offset, st):
    """State at times t (any shape): the state of the movement covering t, else 0 (still)."""
    i = np.searchsorted(onset, t, side='right') - 1
    inside = (i >= 0) & (t < offset[np.clip(i, 0, None)])
    return np.where(inside, st[np.clip(i, 0, None)], 0)


def event_states(events, onset, offset, st, window=(-1., 2.), dt=.05):
    """(n_events, n_bins) states at the bin centres around each event."""
    c = np.arange(window[0] + dt / 2, window[1], dt)
    return state_at(np.asarray(events)[:, None] + c[None, :], onset, offset, st), c


def event_mi(X, n_states):
    """I(state; time bin) in bits, bins weighted equally, artefact samples (-1) dropped; and per-bin KL contributions.
    X: (n_events, n_bins) or (n_null, n_events, n_bins); returns arrays without the events axis."""
    X = np.asarray(X)
    oh = np.stack([(X == s) for s in range(n_states)], -1).sum(-3).astype(float)    # (..., n_bins, n_states)
    pb = oh / np.maximum(oh.sum(-1, keepdims=True), 1)
    pm = pb.mean(-2, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        kl = np.where(pb > 0, pb * np.log2(pb / pm), 0.).sum(-1)
    return kl.mean(-1), kl


def shifted_events(events, t0, t1, n, rng):
    """n sets of pseudo-events: events circularly shifted inside [t0, t1) by one random offset per set."""
    span = t1 - t0
    off = rng.uniform(.1 * span, .9 * span, n)
    return t0 + (np.asarray(events)[None, :] - t0 + off[:, None]) % span


# ------------------------------------------------------------------------------------------------
# Movement-type groups and event-locked information (notebook 1)
# ------------------------------------------------------------------------------------------------
def type_features(sessions, n_trials=100, det=DET):
    """Per type (2-count fit): median duration / peak speed on these sessions + the fit's mean speed and reversals."""
    D = pd.concat([session_moves(r.mouse, r.eid, det, n_trials) for r in sessions.itertuples()])
    F = D.groupby('c15').agg(duration=('duration', 'median'), peak=('peak', 'median'), n=('c15', 'size'))
    F['speed'], F['reversals'] = TYPE_MEAN_SPEED_2C, TYPE_REVERSALS_2C
    F['share'] = F.n / F.n.sum()
    return F


def type_linkage(F):
    """Ward linkage of the types on z-scored log duration, log peak, log mean speed, log(1 + reversals)."""
    from scipy.cluster.hierarchy import linkage
    Z = np.column_stack([np.log(F.duration), np.log(F.peak), np.log(F.speed), np.log1p(F.reversals)])
    return linkage((Z - Z.mean(0)) / Z.std(0), 'ward')


def type_groups(sessions=None, n_groups=4):
    """Group of each of the 15 types (0..n_groups-1, numbered by median peak speed): Ward clustering of type_features
    on the session-1 movements (first 100 trials), as in notebook 1."""
    from scipy.cluster.hierarchy import fcluster
    F = type_features(first_sessions() if sessions is None else sessions)
    g = fcluster(type_linkage(F), n_groups, 'maxclust') - 1
    order = F.groupby(g).peak.median().sort_values().index
    return pd.Series(g).map({o: i for i, o in enumerate(order)}).to_numpy()


EVENTS = ('trial start', 'stimulus', 'reward', 'error')


def event_times(tr, n_trials):
    t = tr.iloc[:n_trials]
    return {'trial start': t.intervals_0.dropna().to_numpy(float),
            'stimulus': t.stim_times.dropna().to_numpy(float),
            'reward': t.feedback_times[t.feedbackType == 1].dropna().to_numpy(float),
            'error': t.feedback_times[t.feedbackType == -1].dropna().to_numpy(float)}


def mouse_event_mi(mouse, eid, group_of, n_trials=100, n_null=500, window=(-1., 2.), dt=.05, min_events=10, seed=0,
                   start=0, tr=None, states=None, direction=False):
    """Per event type: I(state; time bin) for the real events of trials start..start+n_trials-1 and for n_null
    circularly shifted pseudo-event sets (shift range = the span of those trials), per-bin KL and state probabilities
    (real, null mean)."""
    rng = np.random.default_rng(seed)
    ns = n_states(group_of, direction)
    tr = session_trials(mouse, eid) if tr is None else tr
    on, off, st = session_states(mouse, eid, group_of, direction=direction) if states is None else states
    stop = min(start + n_trials, len(tr))
    t0, t1 = tr.intervals_0.iloc[start], tr.intervals_1.iloc[stop - 1]
    out = []
    for ev, e in event_times(tr.iloc[start:stop], stop - start).items():
        row = dict(mouse=mouse, eid=eid, event=ev, n_events=len(e), n_trials=stop - start, start=start)
        if len(e) < min_events or not np.isfinite(t1 - t0) or t1 <= t0:
            out.append(row)
            continue
        X, c = event_states(e, on, off, st, window, dt)
        mi, kl = event_mi(X, ns)
        E0 = shifted_events(e, t0, t1, n_null, rng)
        Xn = state_at(E0[..., None] + c, on, off, st)
        mi0, kl0 = event_mi(Xn, ns)
        p = np.stack([(X == s).mean(0) for s in range(ns)])
        p0 = np.stack([(Xn == s).mean((0, 1)) for s in range(ns)])
        out.append(dict(row, mi=mi, mi_null=mi0.mean(), mi_null_sd=mi0.std(), p_val=(1 + (mi0 >= mi).sum()) / (n_null + 1),
                        kl=kl, kl_null=kl0.mean(0), p_state=p, p_state_null=p0, bins=c))
    return out


def summarise(rows):
    """Scalars of mouse_event_mi rows: corrected MI, its before / after-event parts, fraction moving (pseudo-events),
    window entropy H(state)."""
    R = pd.DataFrame(rows)
    for c in ('mi', 'mi_null', 'mi_null_sd', 'p_val'):
        if c not in R:
            R[c] = np.nan
    R['mi_corr'] = R.mi - R.mi_null
    has = R.mi.notna()
    for c in ('mi_pre', 'mi_post', 'moving', 'H'):
        R[c] = np.nan
    if has.any():
        B = R.loc[has, 'bins'].iloc[0]
        R.loc[has, 'mi_pre'] = [(k - k0)[B < 0].sum() / len(B) for k, k0 in zip(R.kl[has], R.kl_null[has])]
        R.loc[has, 'mi_post'] = [(k - k0)[B >= 0].sum() / len(B) for k, k0 in zip(R.kl[has], R.kl_null[has])]
        R.loc[has, 'moving'] = [1 - p[0].mean() for p in R.p_state_null[has]]
        R.loc[has, 'H'] = [entropy(p.mean(1)) for p in R.p_state[has]]
    return R.drop(columns=[c for c in ('kl', 'kl_null', 'p_state', 'p_state_null', 'bins') if c in R])


# ------------------------------------------------------------------------------------------------
# All training sessions in blocks of trials (notebook 2)
# ------------------------------------------------------------------------------------------------
import zlib                                 # noqa: E402
sys.path.insert(0, str(RL / 'learning_cohort'))
import cohort as _co                        # noqa: E402
OUT = _co.OUT / 'learning_milestones'
BLOCK = 100
DIRECTION = True                            # notebook 2: states = still + group x initial direction (9 states)


# ---- identity MI: in each bin, I(state ; which kind of event) -------------------------------------------------------
IDENTITY = {'feedback type': 'feedback', 'stimulus side': 'stimulus', 'contrast': 'stimulus'}   # label -> aligned to


def identity_labels(tr):
    """Per trial: (event time, label) for each identity variable; NaN label = trial not used.
    feedback type: +1 / -1, no-response trials (choice 0) dropped. stimulus side: 0 = left, 1 = right.
    contrast: |contrast|."""
    side = np.where(tr.contrastLeft.notna(), 0, np.where(tr.contrastRight.notna(), 1, np.nan))
    con = tr.contrastLeft.fillna(tr.contrastRight).abs().to_numpy(float)
    fb = np.where(tr.choice.to_numpy() != 0, tr.feedbackType.to_numpy(float), np.nan)
    return {'feedback type': (tr.feedback_times.to_numpy(float), fb),
            'stimulus side': (tr.stim_times.to_numpy(float), side),
            'contrast': (tr.stim_times.to_numpy(float), con)}


def identity_mi(X, lab, n_states, n_perm, rng, min_per_label=5):
    """Per-bin I(state ; label) (bits) for X (n_trials, n_bins), and the mean / sd over n_perm label permutations.
    Artefact samples (-1) are left out of the counts. Labels with < min_per_label trials are dropped; None if < 2 remain."""
    _, lab = np.unique(lab, return_inverse=True)
    keep = np.bincount(lab) >= min_per_label
    if keep.sum() < 2:
        return None
    ok = keep[lab]
    X, lab = X[ok], np.searchsorted(np.flatnonzero(keep), lab[ok])
    S = np.stack([(X == s) for s in range(n_states)], -1).astype(float)          # (t, b, s)
    L = np.eye(keep.sum())[lab]                                                  # (t, l)

    def mi(J):                                                                   # J (..., b, l, s) counts
        p = J / np.maximum(J.sum((-1, -2), keepdims=True), 1)
        pl, ps = p.sum(-1, keepdims=True), p.sum(-2, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(p > 0, p * np.log2(p / (pl * ps)), 0.).sum((-1, -2))
    real = mi(np.einsum('tl,tbs->bls', L, S))
    P = np.stack([L[rng.permutation(len(L))] for _ in range(n_perm)])
    null = mi(np.einsum('ptl,tbs->pbls', P, S))
    return real, null.mean(0), null.std(0)


def block_identity(mouse, eid, tr, states, a, b, n_perm, rng, window=(-1., 2.), dt=.05, ns=9):
    """Identity MI rows for trials a..b-1 (columns as summarise(): mi, mi_null, mi_corr, mi_pre, mi_post), same states for all."""
    out = []
    for name, (t, lab) in identity_labels(tr.iloc[a:b]).items():
        ok = np.isfinite(t) & np.isfinite(lab)
        row = dict(mouse=mouse, eid=eid, event=name, kind='identity', n_trials=b - a, start=a, n_events=int(ok.sum()))
        res = None
        if ok.sum() >= 10:
            X, c = event_states(t[ok], *states, window, dt)
            res = identity_mi(X, lab[ok], ns, n_perm, rng)
        if res is not None:
            real, null, sd = res
            d = real - null
            row.update(mi=real.mean(), mi_null=null.mean(), mi_corr=d.mean(),
                       mi_pre=d[c < 0].sum() / len(c), mi_post=d[c >= 0].sum() / len(c))
        out.append(row)
    return out


def block_accuracy(tr):
    """Fraction correct on easy trials (|contrast| >= 0.5, response given) and on all trials with a response."""
    con = tr.contrastLeft.fillna(tr.contrastRight).abs()
    resp = tr.choice != 0
    easy = resp & (con >= .5)
    return dict(acc_easy=(tr.feedbackType[easy] == 1).mean() if easy.sum() >= 5 else np.nan,
                acc_all=(tr.feedbackType[resp] == 1).mean() if resp.sum() >= 5 else np.nan)


def _blocks_one(mouse, eid, group_of, block, n_null, min_block, n_perm=100):
    try:
        tr = session_trials(mouse, eid)
        states = session_states(mouse, eid, group_of, direction=DIRECTION)
        ns = n_states(group_of, DIRECTION)
        rows, idr = [], []
        for a in range(0, len(tr), block):
            if len(tr) - a < min_block:
                break
            b = min(a + block, len(tr))
            seed = zlib.crc32(f'{eid}{a}'.encode())
            acc = block_accuracy(tr.iloc[a:b])
            r = mouse_event_mi(mouse, eid, group_of, n_trials=block, n_null=n_null, start=a, tr=tr, states=states, seed=seed,
                               direction=DIRECTION)
            rows += [dict(x, kind='timing', **acc) for x in r]
            idr += [dict(x, **acc) for x in block_identity(mouse, eid, tr, states, a, b, n_perm,
                                                           np.random.default_rng(seed + 1), ns=ns)]
        if not rows:
            return None
        return pd.concat([summarise(rows), pd.DataFrame(idr)], ignore_index=True)
    except Exception as ex:                  # noqa: BLE001
        return pd.DataFrame([dict(mouse=mouse, eid=eid, error=f'{type(ex).__name__}: {ex}'[:200])])


def training_blocks(group_of, block=BLOCK, n_null=200, min_block=None, n_jobs=12, overwrite=False):
    """Per block of `block` consecutive trials of every cohort session (last block kept if it has >= min_block trials,
    default block / 2): timing MI per event (kind 'timing'), identity MI per label (kind 'identity') and easy / overall
    accuracy. Cached in OUT / block_mi_<block>.pqt; recomputed if the type grouping changes."""
    min_block = block // 2 if min_block is None else min_block
    f = OUT / f'block_mi_{block}{"_dir" if DIRECTION else ""}.pqt'
    key = ','.join(map(str, group_of)) + '|' + ','.join(EVENTS) + '|' + ','.join(IDENTITY) + f'|acc|dir{int(DIRECTION)}'
    if f.exists() and not overwrite:
        R = pd.read_parquet(f)
        if R.group_of.iloc[0] == key:
            return R
    from joblib import Parallel, delayed
    c = wc.cohort()
    res = Parallel(n_jobs=n_jobs)(delayed(_blocks_one)(r.mouse, r.eid, group_of, block, n_null, min_block)
                                  for r in c.itertuples())
    R = pd.concat([r for r in res if r is not None], ignore_index=True)
    R = R.merge(c[['mouse', 'eid', 'date', 'order']], on=['mouse', 'eid'], how='left')
    R['group_of'] = key
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_parquet(f)
    return R


def _behaviour_one(mouse, eid, block, min_block):
    try:
        tr = session_trials(mouse, eid)
    except Exception:                        # noqa: BLE001
        return None
    rt = (tr.firstMovement_times - tr.stim_times).to_numpy(float)
    rows = []
    for a in range(0, len(tr), block):
        if len(tr) - a < min_block:
            break
        r = rt[a:a + block]
        r = r[np.isfinite(r) & (r > 0)]
        rows.append(dict(mouse=mouse, eid=eid, start=a, rt_median=np.median(r) if len(r) >= 5 else np.nan,
                         **block_accuracy(tr.iloc[a:a + block])))
    return pd.DataFrame(rows)


def block_behaviour(block=BLOCK, min_block=None, n_jobs=12, overwrite=False):
    """Per block (same blocks as training_blocks): median reaction time (first movement - stimulus onset, s; > 0 only)
    and easy / overall accuracy. Cached in OUT / block_behaviour_<block>.pqt."""
    min_block = block // 2 if min_block is None else min_block
    f = OUT / f'block_behaviour_{block}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = wc.cohort()
    res = Parallel(n_jobs=n_jobs)(delayed(_behaviour_one)(r.mouse, r.eid, block, min_block) for r in c.itertuples())
    B = pd.concat([r for r in res if r is not None], ignore_index=True)
    B.to_parquet(f)
    return B


# ------------------------------------------------------------------------------------------------
# One block in detail (notebook 3)
# ------------------------------------------------------------------------------------------------
STATE_NAMES_DIR = ['still'] + [f'G{g} {d}' for d in ('CCW', 'CW') for g in range(4)]


def block_detail(mouse, eid, start, group_of, block=BLOCK, n_null=200, n_perm=200, window=(-1., 2.), dt=.05, seed=0):
    """Everything behind one block's numbers: for each timing event the state matrix X (events x bins), its per-bin KL
    (real and pseudo-event mean); for each identity variable X, the labels and per-bin MI (real and permutation mean);
    plus per-trial reaction time / choice / side / feedback for sorting rasters."""
    rng = np.random.default_rng(seed)
    tr = session_trials(mouse, eid)
    states = session_states(mouse, eid, group_of, direction=DIRECTION)
    ns = n_states(group_of, DIRECTION)
    b = min(start + block, len(tr))
    t = tr.iloc[start:b].copy()
    t['rt'] = t.firstMovement_times - t.stim_times
    t['side'] = np.where(t.contrastLeft.notna(), 'left', np.where(t.contrastRight.notna(), 'right', None))
    t['contrast'] = t.contrastLeft.fillna(t.contrastRight).abs()
    out = dict(trials=t, timing={}, identity={}, n_states=ns)
    t0, t1 = tr.intervals_0.iloc[start], tr.intervals_1.iloc[b - 1]
    ev = {'trial start': t.intervals_0, 'stimulus': t.stim_times,
          'reward': t.feedback_times.where(t.feedbackType == 1), 'error': t.feedback_times.where(t.feedbackType == -1)}
    for name, e in ev.items():
        idx = e.dropna().index
        if len(idx) < 10:
            continue
        X, c = event_states(e.loc[idx].to_numpy(float), *states, window, dt)
        mi, kl = event_mi(X, ns)
        E0 = shifted_events(e.loc[idx].to_numpy(float), t0, t1, n_null, rng)
        mi0, kl0 = event_mi(state_at(E0[..., None] + c, *states), ns)
        out['timing'][name] = dict(X=X, trials=idx, kl=kl, kl_null=kl0.mean(0), mi_corr=mi - mi0.mean())
    out['bins'] = np.arange(window[0] + dt / 2, window[1], dt)
    for name, (tt, lab) in identity_labels(t).items():
        ok = np.isfinite(tt) & np.isfinite(lab)
        if ok.sum() < 10:
            continue
        X, c = event_states(tt[ok], *states, window, dt)
        res = identity_mi(X, lab[ok], ns, n_perm, rng)
        if res is None:
            continue
        out['identity'][name] = dict(X=X, labels=lab[ok], trials=t.index[ok], mi=res[0], mi_null=res[1],
                                     mi_corr=(res[0] - res[1]).mean())
    return out


# ------------------------------------------------------------------------------------------------
# Video behaviours at three snapshot sessions (notebook 4)
# ------------------------------------------------------------------------------------------------
_DATA = RL.parent / 'paper-individuality' / 'data'
VIDEO_STATES = _DATA / 'training' / 'states_files_left_paw_wheel_k8_stages_lick-100ms'
VIDEO_TRIALS = _DATA / 'design_matrices' / '1_camera_setup'
STAGES = ('session_1', 'last_training', 'biased')
# identifiable_states digits (paw = left paw + wheel joint state, 8 states; whisking 2; licking 2, 100 ms lick HMM)
VIDEO_BEHAVIOURS = {'paw': (0, 8), 'whisking': (1, 2), 'licking': (2, 2)}
WHEEL_THR = .2                              # rad/s; wheel reference states in notebook 4


def video_sessions(first_biased_only=True):
    """Snapshot sessions with video states: stage, mouse, eid, date, file (states), trials (session_trials).
    biased: the mouse's first biased session with video states (by date) unless first_biased_only=False."""
    rows = []
    for st in STAGES:
        for f in (VIDEO_STATES / st).glob('8_states_file_*'):
            eid = f.name.split('_')[3]
            mouse = f.name.split(eid + '_')[1]
            rows.append(dict(stage=st, mouse=mouse, eid=eid, file=f,
                             trials=VIDEO_TRIALS / st / f'session_trials_{eid}_{mouse}'))
    S = pd.DataFrame(rows)
    S = S[[t.exists() for t in S.trials]]
    d = pd.read_parquet(_co.OUT / 'sessions_all.pqt').drop_duplicates('eid').set_index('eid').date.astype(str)
    S['date'] = S.eid.map(d)
    if first_biased_only:
        S = S.sort_values('date').groupby(['mouse', 'stage'], as_index=False).head(1)
    S['stage'] = pd.Categorical(S.stage, STAGES, ordered=True)
    return S.sort_values(['mouse', 'stage']).reset_index(drop=True)


def video_trials(path):
    import wheel_movement_clusters as wmc
    tr = pd.read_parquet(path).reset_index(drop=True)
    tr['stim_times'] = wmc.stim_times(tr)
    return tr


def video_states(path):
    """Per video bin: time (s, session clock) and the state of each behaviour (-1 = missing)."""
    x = pd.read_parquet(path, columns=['Bin', 'identifiable_states', 'avg_wheel_vel', 'whisker_me', 'l_paw_x', 'l_paw_y'])
    s = x.identifiable_states.astype(str)
    ok = s.str.fullmatch(r'\d{3}')
    out = {'t': x.Bin.to_numpy(float)}
    for b, (i, _) in VIDEO_BEHAVIOURS.items():
        v = np.full(len(x), -1, int)
        v[ok.to_numpy()] = s[ok].str[i].astype(int).to_numpy()
        out[b] = v
    out['raw'] = x
    return out


def bin_lookup(t, st):
    """Callable: times -> state of the nearest video bin (-1 if no bin within half a frame)."""
    dt = np.median(np.diff(t))

    def f(q):
        i = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
        j = np.where(np.abs(t[i - 1] - q) <= np.abs(t[i] - q), i - 1, i)
        return np.where(np.abs(t[j] - q) <= dt / 2 + 1e-6, st[j], -1)
    return f


def _xcorr(a, b, L):
    ok = np.isfinite(a) & np.isfinite(b)
    a = np.where(ok, (a - np.nanmean(a[ok])) / np.nanstd(a[ok]), 0)
    b = np.where(ok, (b - np.nanmean(b[ok])) / np.nanstd(b[ok]), 0)
    n = len(a)
    return np.array([np.dot(a[max(0, k):n + min(0, k)], b[max(0, -k):n - max(0, k)]) / ok.sum() for k in range(-L, L + 1)])


def video_qc(v, max_lag=3., max_ok_lag=.15, min_r=.2):
    """Clock check against the wheel (sampled on the same bins): peak cross-correlation (r) and its lag (s) of
    paw speed and of whisker motion energy with |wheel velocity|. ok = the better of the two peaks has r >= min_r at
    |lag| <= max_ok_lag (an unaligned video gives r ~ 0 or a peak far from 0)."""
    x = v['raw']
    dt = np.median(np.diff(v['t']))
    L = int(max_lag / dt)
    w = np.abs(x.avg_wheel_vel.to_numpy(float))
    out = {}
    for nm, sig in [('paw', np.r_[np.nan, np.hypot(np.diff(x.l_paw_x.to_numpy(float)), np.diff(x.l_paw_y.to_numpy(float)))]),
                    ('me', x.whisker_me.to_numpy(float))]:
        cc = _xcorr(sig, w, L)
        out[f'qc_{nm}_r'], out[f'qc_{nm}_lag'] = cc.max(), (np.argmax(cc) - L) * dt
    best = 'paw' if out['qc_paw_r'] >= out['qc_me_r'] else 'me'
    out['video_ok'] = bool(out[f'qc_{best}_r'] >= min_r and abs(out[f'qc_{best}_lag']) <= max_ok_lag)
    return out


def block_measures(lookup, ns, tr, a, b, n_null=200, n_perm=200, rng=None, window=(-1., 2.), dt=.05, min_events=10):
    """Timing MI (4 events) and identity MI (3 labels) for trials a..b-1 with any state lookup (times -> states)."""
    rng = np.random.default_rng(0) if rng is None else rng
    c = np.arange(window[0] + dt / 2, window[1], dt)
    t = tr.iloc[a:b]
    t0, t1 = tr.intervals_0.iloc[a], tr.intervals_1.iloc[b - 1]
    rows = []
    for ev, e in event_times(t, b - a).items():
        row = dict(kind='timing', event=ev, n_events=len(e))
        if len(e) >= min_events and np.isfinite(t1 - t0):
            X = lookup(e[:, None] + c)
            mi, kl = event_mi(X, ns)
            Xn = lookup(shifted_events(e, t0, t1, n_null, rng)[..., None] + c)
            mi0, kl0 = event_mi(Xn, ns)
            d = kl - kl0.mean(0)
            row.update(mi=mi, mi_null=mi0.mean(), mi_corr=mi - mi0.mean(), mi_post=d[c >= 0].sum() / len(c))
        rows.append(row)
    for name, (tt, lab) in identity_labels(t).items():
        ok = np.isfinite(tt) & np.isfinite(lab)
        row = dict(kind='identity', event=name, n_events=int(ok.sum()))
        if ok.sum() >= min_events:
            res = identity_mi(lookup(tt[ok][:, None] + c), lab[ok], ns, n_perm, rng)
            if res is not None:
                d = res[0] - res[1]
                row.update(mi=res[0].mean(), mi_null=res[1].mean(), mi_corr=d.mean(), mi_post=d[c >= 0].sum() / len(c))
        rows.append(row)
    return rows


def _video_one(r, group_of, block):
    try:
        tr = video_trials(r.trials)
        v = video_states(r.file)
        look = {bh: (bin_lookup(v['t'], v[bh]), ns) for bh, (_, ns) in VIDEO_BEHAVIOURS.items()}
        # wheel reference on the same video bins: still (|v| < 0.2 rad/s) / counter-clockwise / clockwise
        wv = v['raw'].avg_wheel_vel.to_numpy(float)
        ws = np.where(~np.isfinite(wv), -1, np.where(np.abs(wv) < WHEEL_THR, 0, np.where(wv > 0, 1, 2)))
        look['wheel'] = (bin_lookup(v['t'], ws), 3)
        rt = (tr.firstMovement_times - tr.stim_times).to_numpy(float)
        units = [('session', 0, len(tr))] + [('block', a, min(a + block, len(tr))) for a in range(0, len(tr), block)
                                             if len(tr) - a >= block // 2]
        out = []
        for unit, a, b in units:
            seed = zlib.crc32(f'{r.eid}{unit}{a}'.encode())
            rr = rt[a:b]; rr = rr[np.isfinite(rr) & (rr > 0)]
            beh = dict(rt_median=np.median(rr) if len(rr) >= 5 else np.nan, **block_accuracy(tr.iloc[a:b]))
            for bh, (f, ns) in look.items():
                for x in block_measures(f, ns, tr, a, b, rng=np.random.default_rng(seed)):
                    out.append(dict(stage=r.stage, mouse=r.mouse, eid=r.eid, behaviour=bh, unit=unit, start=a,
                                    n_trials=b - a, **beh, **x))
        D = pd.DataFrame(out)
        for k, val in video_qc(v).items():
            D[k] = val
        return D
    except Exception as ex:                          # noqa: BLE001
        return pd.DataFrame([dict(stage=r.stage, mouse=r.mouse, eid=r.eid, error=f'{type(ex).__name__}: {ex}'[:200])])


def video_measures(group_of, block=BLOCK, n_jobs=12, overwrite=False):
    """Timing / identity MI of paw, whisking, licking (and wheel: still / CCW / CW on the video bins) at the snapshot sessions:
    whole session and 100-trial blocks. Cached in OUT / video_mi.pqt."""
    f = OUT / 'video_mi.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    S = video_sessions()
    res = Parallel(n_jobs=n_jobs)(delayed(_video_one)(r, group_of, block) for r in S.itertuples())
    D = pd.concat(res, ignore_index=True)
    D['stage'] = D.stage.astype(str)
    D.to_parquet(f)
    return D


# ------------------------------------------------------------------------------------------------
# The five wheel-movement parameters of the movement simulation, per block over training (notebook 5)
# ------------------------------------------------------------------------------------------------
def _theta5_one(mouse, eid, block=BLOCK, min_block=None, min_moves=20):
    """THETA5 of movement_simulation/movement_sampler (mu_long, speed, length, monotonic, dir_bias; + p_dir, log_rate)
    per block of trials, computed exactly as session_theta() but on the movements of each block. Uses the sampler's
    detector version (default 8-count, as the simulation)."""
    sys.path.insert(0, str(RL / 'movement_simulation'))
    import movement_sampler as msp
    min_block = block // 2 if min_block is None else min_block
    try:
        res = msp._lib_one(mouse, eid, 0)
        if res is None:
            return None
        T = res[0]
        lab = wc.session_labels(mouse, eid)
        lab = lab[~lab.artefact & (lab.trial >= 0)].sort_values('onset')
        T = T.merge(lab[['onset', 'trial']], on='onset', how='left')
        n_tr = int(lab.trial.max()) + 1
        T['log_mean_speed'] = np.log10(T.travel / T.duration)
        T['log_duration'] = np.log10(T.duration)
        T['mono'] = (T.reversals == 0).astype(float)
        rows = []
        for a in range(0, n_tr, block):
            if n_tr - a < min_block:
                break
            g = T[(T.trial >= a) & (T.trial < a + block)]
            row = dict(mouse=mouse, eid=eid, start=a, n_moves=len(g))
            if len(g) >= min_moves:
                gaps = g.gap_after.dropna(); gaps = gaps[gaps > 0]
                minutes = (g.onset.max() + g.duration.iloc[-1] - g.onset.min()) / 60
                pm = msp.pause_mixture(gaps) if len(gaps) >= 10 else {}
                row.update(log_rate=np.log10(len(g) / minutes) if minutes > 0 else np.nan, **pm,
                           speed=g.log_mean_speed.mean(), length=g.log_duration.mean(), monotonic=g.mono.mean(),
                           p_dir=(g.direction > 0).mean(), dir_bias=abs((g.direction > 0).mean() - .5))
            rows.append(row)
        return pd.DataFrame(rows)
    except Exception as ex:                          # noqa: BLE001
        return pd.DataFrame([dict(mouse=mouse, eid=eid, error=f'{type(ex).__name__}: {ex}'[:200])])


def training_theta5(block=BLOCK, n_jobs=12, overwrite=False):
    """THETA5 per block for every cohort session (8-count detector, as the simulation). Cached in OUT / theta5_<block>.pqt."""
    f = OUT / f'theta5_{block}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = wc.cohort()
    res = Parallel(n_jobs=n_jobs)(delayed(_theta5_one)(r.mouse, r.eid, block) for r in c.itertuples())
    D = pd.concat([r for r in res if r is not None], ignore_index=True)
    D = D.merge(c[['mouse', 'eid', 'date', 'order']], on=['mouse', 'eid'], how='left')
    D.to_parquet(f)
    return D


# ------------------------------------------------------------------------------------------------
# Learning-speed groups and colours, as in learning_overview/1_cohort_and_learning_curves
# ------------------------------------------------------------------------------------------------
SPEED_QS = ['Q1', 'Q2', 'Q3', 'Q4']
SPEED_GROUPS = SPEED_QS + ['nonlearner']


def speed_groups(M=None):
    """Quartiles of days to trained among learners (Q1 = fastest) + 'nonlearner'; mice with an incomplete learning curve
    (flag_incomplete_curve) left out (NaN). Same definition as learning_overview notebook 1."""
    M = _co.mouse_table() if M is None else M
    L = M[(M.group == 'learner') & ~M.flag_incomplete_curve]
    g = pd.qcut(L.days_to_trained.rank(method='first'), 4, labels=SPEED_QS).astype(str).reindex(M.index).astype(object)
    g[(M.group == 'nonlearner') & ~M.flag_incomplete_curve] = 'nonlearner'
    return g


def speed_colors():
    """plasma from yellow-orange (fastest) to indigo (slowest quartile); non-learners grey (learning_overview notebook 1)."""
    import matplotlib as mpl
    col = {q: mpl.colormaps['plasma'](v) for q, v in zip(SPEED_QS, (.82, .6, .38, .12))}
    col['nonlearner'] = '#6e6e6e'
    return col


SPEED_LAB = {'Q1': 'fastest quarter', 'Q2': 'second quarter', 'Q3': 'third quarter', 'Q4': 'slowest quarter',
             'nonlearner': 'non-learners'}


# ------------------------------------------------------------------------------------------------
# All block metrics in one table (notebook 6)
# ------------------------------------------------------------------------------------------------
def learning_overview_milestones():
    """learning_overview/milestones.py (same file name as this module, so loaded under another name)."""
    import importlib.util
    sys.path.insert(0, str(RL / 'learning_overview'))
    spec = importlib.util.spec_from_file_location('lo_milestones', RL / 'learning_overview' / 'milestones.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


METRICS = {   # column -> label
    'mu_long': 'pause between bouts', 'speed': 'movement speed', 'length': 'movement duration',
    'monotonic': 'fraction monotonic', 'dir_bias': 'direction bias',
    'T trial start': 'timing MI: trial start', 'T stimulus': 'timing MI: stimulus', 'T reward': 'timing MI: reward',
    'T error': 'timing MI: error', 'I feedback type': 'identity MI: feedback type', 'I stimulus side': 'identity MI: side',
    'I contrast': 'identity MI: contrast', 'log_rt': 'log reaction time', 'acc_easy': 'easy accuracy'}
FAMILIES = {'wheel parameters': ['mu_long', 'speed', 'length', 'monotonic', 'dir_bias'],
            'timing MI': ['T trial start', 'T stimulus', 'T reward', 'T error'],
            'identity MI': ['I feedback type', 'I stimulus side', 'I contrast'],
            'behaviour (RT, accuracy)': ['log_rt', 'acc_easy']}


def mouse_blocks(group_of=None):
    """One row per 100-trial block of every cohort session: the five wheel parameters, timing / identity MI (corrected,
    9 states), easy accuracy, log RT; cumulative trial (block middle), session date, training day, learning-speed group,
    and per mouse the trial / day of 'trained' and of the third contrast (c25)."""
    group_of = type_groups() if group_of is None else group_of
    R = training_blocks(group_of)
    R = R[R.error.isna()]
    W = R.pivot_table(index=['mouse', 'eid', 'start'], columns=['kind', 'event'], values='mi_corr')
    W.columns = [f"{'T' if k == 'timing' else 'I'} {e}" for k, e in W.columns]
    n = R[(R.kind == 'timing') & (R.event == 'stimulus')].set_index(['mouse', 'eid', 'start']).n_trials
    W['n_trials'] = n
    W = W.reset_index()
    T = training_theta5()
    T = T[T.error.isna()] if 'error' in T else T
    W = W.merge(T[['eid', 'start'] + FAMILIES['wheel parameters']], on=['eid', 'start'], how='left')
    W = W.merge(block_behaviour()[['eid', 'start', 'acc_easy', 'rt_median']], on=['eid', 'start'], how='left')
    W['log_rt'] = np.log10(W.rt_median)
    if (OUT / f'task_metrics_{BLOCK}.pqt').exists():
        K = task_metrics()
        K = K[K.error.isna()] if 'error' in K else K
        W = W.merge(K[['eid', 'start'] + list(TASK_METRICS)], on=['eid', 'start'], how='left')
    if (OUT / f'pace_{BLOCK}.pqt').exists():
        W = W.merge(block_pace()[['eid', 'start', 'trials_per_min']], on=['eid', 'start'], how='left')
    c = wc.cohort()[['eid', 'date', 'order']]
    W = W.merge(c, on='eid', how='left').sort_values(['mouse', 'order', 'start']).reset_index(drop=True)
    sess = W.groupby(['mouse', 'eid', 'order'], as_index=False).n_trials.sum().sort_values(['mouse', 'order'])
    sess['offset'] = sess.groupby('mouse').n_trials.cumsum() - sess.n_trials
    W = W.merge(sess[['eid', 'offset']], on='eid')
    W['trial'] = W.offset + W.start + W.n_trials / 2
    lo = learning_overview_milestones()
    import learning_curves as lc
    D = lc.day_table()[['subject', 'date', 'day']]
    W['date'] = W.date.astype(str)
    W = W.merge(D.assign(date=D.date.astype(str)).rename(columns={'subject': 'mouse'}), on=['mouse', 'date'], how='left')
    P = lo.milestone_days()
    W['c25_day'] = W.mouse.map(P.c25)
    W['trained_day'] = W.mouse.map(P.trained)
    first = W.groupby(['mouse', 'day']).offset.min()
    W['c25_trial'] = [first.get((m, d), np.nan) for m, d in zip(W.mouse, W.c25_day)]
    W['trained_trial'] = [first.get((m, d), np.nan) for m, d in zip(W.mouse, W.trained_day)]
    W['speed_g'] = W.mouse.map(speed_groups())
    W['trial_c25'] = W.trial - W.c25_trial
    return W


# ------------------------------------------------------------------------------------------------
# Task-experience metrics per block (notebook 5): reinforcement, outcome sensitivity, waiting, variability, efficiency
# ------------------------------------------------------------------------------------------------
TASK_METRICS = {   # column -> (family, plain label)
    'reward_per_min': ('reinforcement', 'rewards per minute'),
    'water_per_min': ('reinforcement', 'water per minute (µl)'),
    'win_stay': ('outcome sensitivity', 'win-stay: same choice after reward'),
    'lose_shift': ('outcome sensitivity', 'lose-shift: other choice after error'),
    'w_win': ('outcome sensitivity', 'repeat after reward (weight beyond stimulus)'),
    'w_lose': ('outcome sensitivity', 'repeat after error (weight; − = shift)'),
    'post_error_slowing': ('outcome sensitivity', 'post-error slowing (log10 RT after error − after reward)'),
    'I previous outcome': ('outcome sensitivity', 'wheel depends on previous outcome (MI, bits)'),
    'frac_elongated': ('waiting', 'trials elongated by movement (> 0.1 s)'),
    'elongation': ('waiting', 'median elongation (s)'),
    'pre_stim_moves': ('waiting', 'movements before stimulus per trial'),
    'rt_spread': ('variability', 'RT spread (MAD of log10 RT)'),
    'entropy_rate': ('variability', 'movement unpredictability: H(next | previous), bits'),
    'travel': ('efficiency', 'wheel travel stimulus→response (rad)'),
    'corrections': ('efficiency', 'direction changes stimulus→response (mean per trial)'),
}


def _history(t):
    """win-stay / lose-shift and history weights as learning_overview (learning_curves._history_by_date), on one block;
    trials without a choice dropped; repeat-on-error trials kept for the regression (the stimulus term absorbs them)
    but left out of the model-free win-stay / lose-shift (their stimulus is forced)."""
    from sklearn.linear_model import LogisticRegression
    s = t[t.choice.notna() & (t.choice != 0)]
    out = dict(win_stay=np.nan, lose_shift=np.nan, w_win=np.nan, w_lose=np.nan)
    if len(s) < 30:
        return out
    pc, pr = s.choice.shift(1), s.feedbackType.shift(1) > 0
    z = pd.DataFrame({'ch': s.choice, 'pc': pc, 'prew': pr, 'rep': s.repNum.fillna(0) if 'repNum' in s else 0,
                      'signed': np.round(np.nan_to_num(s.contrastRight.to_numpy(float)) - np.nan_to_num(s.contrastLeft.to_numpy(float)), 4)}).iloc[1:]
    same = z.ch == z.pc
    free = z.rep == 0
    out['win_stay'] = same[z.prew & free].mean() if (z.prew & free).sum() >= 5 else np.nan
    out['lose_shift'] = (~same[~z.prew & free]).mean() if (~z.prew & free).sum() >= 5 else np.nan
    prev_right = np.where(z.pc == -1, 1., -1.)
    X = np.column_stack([pd.get_dummies(z.signed).astype(float).to_numpy(), np.where(z.prew, prev_right, 0.),
                         np.where(~z.prew, prev_right, 0.)])
    y = (z.ch == -1).astype(int).to_numpy()
    if len(np.unique(y)) == 2 and z.prew.any() and (~z.prew).any():
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
        out['w_win'], out['w_lose'] = lr.coef_[0][-2], lr.coef_[0][-1]
    return out


def _entropy_rate(seq, k):
    """Plug-in H(s_t | s_{t-1}) (bits) of a state sequence with k states, Miller-Madow corrected."""
    seq = np.asarray(seq)
    if len(seq) < 30:
        return np.nan
    J = np.zeros((k, k))
    np.add.at(J, (seq[:-1], seq[1:]), 1)
    n = J.sum()
    hj = entropy(J.ravel()) + (np.count_nonzero(J) - 1) / (2 * n * np.log(2))
    p = J.sum(1)
    hp = entropy(p) + (np.count_nonzero(p) - 1) / (2 * n * np.log(2))
    return hj - hp


def _task_one(mouse, eid, group_of, block=BLOCK, min_block=None, n_perm=100):
    min_block = block // 2 if min_block is None else min_block
    sys.path.insert(0, str(RL / 'movement_simulation'))
    import movement_sampler as msp
    try:
        tr = session_trials(mouse, eid)
        rt = (tr.firstMovement_times - tr.stim_times).to_numpy(float)
        prev_out = tr.feedbackType.shift(1)
        elong = ((tr.stim_times - tr.intervals_0) - tr.quiescencePeriod).to_numpy(float)
        # movements (8-count, as the wheel parameters): travel, within-movement reversals, initial direction, epoch, trial
        lib = msp._lib_one(mouse, eid, 0)
        lab = wc.session_labels(mouse, eid)
        lab = lab[~lab.artefact & (lab.trial >= 0)].sort_values('onset')
        mv = lib[0].merge(lab[['onset', 'trial', 'epoch']], on='onset', how='left') if lib is not None else None
        # 9-state sequence of movements (2-count, as the MI) for the entropy rate
        d2 = pd.read_parquet(label_dir(DET) / f'labels_{eid}_{mouse}.pqt').sort_values('onset')
        d2 = d2[~d2.artefact & (d2.c15 >= 0) & (d2.trial >= 0)]
        G = int(np.max(group_of)) + 1
        d2['state'] = np.asarray(group_of)[d2.c15.to_numpy()] + G * (d2.direction.to_numpy() < 0)
        states = session_states(mouse, eid, group_of, direction=True)
        ns = n_states(group_of, True)
        rows = []
        for a in range(0, len(tr), block):
            if len(tr) - a < min_block:
                break
            b = min(a + block, len(tr))
            t = tr.iloc[a:b]
            mins = (t.intervals_1.iloc[-1] - t.intervals_0.iloc[0]) / 60
            r = rt[a:b]; ok = np.isfinite(r) & (r > 0)
            lr = np.log10(r[ok])
            po = prev_out.iloc[a:b].to_numpy()
            pes = (np.median(lr[po[ok] == -1]) - np.median(lr[po[ok] == 1])) if ((po[ok] == -1).sum() >= 5 and (po[ok] == 1).sum() >= 5) else np.nan
            e = elong[a:b]; e = e[np.isfinite(e)]
            row = dict(mouse=mouse, eid=eid, start=a, n_trials=b - a,
                       reward_per_min=(t.feedbackType == 1).sum() / mins if mins > 0 else np.nan,
                       water_per_min=t.rewardVolume.fillna(0).sum() / mins if mins > 0 else np.nan,
                       post_error_slowing=pes, **_history(t),
                       frac_elongated=(e > .1).mean() if len(e) else np.nan, elongation=np.median(e) if len(e) else np.nan,
                       rt_spread=np.median(np.abs(lr - np.median(lr))) if len(lr) >= 10 else np.nan)
            # MI between the wheel state around the stimulus and the previous trial's outcome (as identity MI)
            tt, lab_ = t.stim_times.to_numpy(float), po
            okk = np.isfinite(tt) & np.isfinite(lab_)
            res = None
            if okk.sum() >= 10:
                X, c = event_states(tt[okk], *states)
                res = identity_mi(X, lab_[okk], ns, n_perm, np.random.default_rng(zlib.crc32(f'{eid}{a}'.encode())))
            row['I previous outcome'] = (res[0] - res[1]).mean() if res is not None else np.nan
            if mv is not None:
                m = mv[(mv.trial >= a) & (mv.trial < b)]
                row['pre_stim_moves'] = (m.epoch == 'pre-stim').sum() / (b - a)
                resp = m[m.epoch == 'response']
                g = resp.groupby('trial')
                row['travel'] = g.travel.sum().median() if len(resp) else np.nan
                corr = [x.reversals.sum() + (np.diff(np.sign(x.direction.to_numpy())) != 0).sum() for _, x in g] if len(resp) else []
                row['corrections'] = np.mean(corr) if len(resp) else np.nan       # mean: counts are small integers
            s = d2[(d2.trial >= a) & (d2.trial < b)].state.to_numpy()
            row['entropy_rate'] = _entropy_rate(s, ns - 1)
            rows.append(row)
        return pd.DataFrame(rows)
    except Exception as ex:                          # noqa: BLE001
        return pd.DataFrame([dict(mouse=mouse, eid=eid, error=f'{type(ex).__name__}: {ex}'[:200])])


def task_metrics(group_of=None, block=BLOCK, n_jobs=12, overwrite=False):
    """TASK_METRICS per 100-trial block for every cohort session. Cached in OUT / task_metrics_<block>.pqt."""
    f = OUT / f'task_metrics_{block}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    group_of = type_groups() if group_of is None else group_of
    from joblib import Parallel, delayed
    c = wc.cohort()
    res = Parallel(n_jobs=n_jobs)(delayed(_task_one)(r.mouse, r.eid, group_of, block) for r in c.itertuples())
    D = pd.concat([r for r in res if r is not None], ignore_index=True)
    D.to_parquet(f)
    return D


# notebook 6 predictors: the block metrics + the task-experience metrics
METRICS.update({k: v[1] for k, v in TASK_METRICS.items()})
for _k, (_f, _) in TASK_METRICS.items():
    FAMILIES.setdefault(_f, []).append(_k)
_b = FAMILIES.pop('behaviour (RT, accuracy)'); FAMILIES['behaviour (RT, accuracy)'] = _b


# ------------------------------------------------------------------------------------------------
# Pace: trials per minute (notebook 5 / 6)
# ------------------------------------------------------------------------------------------------
def _pace_one(mouse, eid, block=BLOCK, min_block=None):
    min_block = block // 2 if min_block is None else min_block
    try:
        tr = session_trials(mouse, eid)
    except Exception:                                # noqa: BLE001
        return None
    rows = []
    for a in range(0, len(tr), block):
        if len(tr) - a < min_block:
            break
        t = tr.iloc[a:a + block]
        mins = (t.intervals_1.iloc[-1] - t.intervals_0.iloc[0]) / 60
        rows.append(dict(eid=eid, start=a, trials_per_min=len(t) / mins if mins > 0 else np.nan,
                         acc_all_resp=(t.feedbackType[t.choice != 0] == 1).mean() if (t.choice != 0).sum() >= 5 else np.nan))
    return pd.DataFrame(rows)


def block_pace(block=BLOCK, n_jobs=12, overwrite=False):
    """Trials per minute per block (block duration = first trial start -> last trial end). Cached in OUT / pace_<block>.pqt."""
    f = OUT / f'pace_{block}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = wc.cohort()
    res = Parallel(n_jobs=n_jobs)(delayed(_pace_one)(r.mouse, r.eid, block) for r in c.itertuples())
    D = pd.concat([r for r in res if r is not None], ignore_index=True)
    D.to_parquet(f)
    return D


METRICS['trials_per_min'] = 'trials per minute'
FAMILIES['pace'] = ['trials_per_min']
_b = FAMILIES.pop('behaviour (RT, accuracy)'); FAMILIES['behaviour (RT, accuracy)'] = _b

"""
Wheel-movement cohort for the BWM learning cohort and K re-selection on it (representation_learning/wheel_segmentation/; cohort definition:
learning_cohort/cohort.py).

    qc_table()     every session of the wheel window (wheel_stream.sessions()) with the extraction status and the
                   session-QC decision:
                       exclude   IBL extended QC wheel_integrity passing on < 90 % of trials (session_qc.pqt bins
                                 0.9 = [.5, .9) and 0.5 = < .5)
                       fail_*    the same for trial_length and reward_volumes: flagged, NOT excluded (reward_volumes
                                 fails only in 2019 sessions, a logging / version artefact; trial_length fails mostly
                                 in early training sessions, which the first stage needs)
                       critical  IBL overall QC = CRITICAL (kept for now; flagged)
                       no_qc     no IBL QC on Alyx (kept)
    cohort()       sessions with movement shapes that pass QC, in the format wheel_segmentation expects: mouse, eid,
                   order, position (0..1 along the mouse's window), stage T1..T5
    use()          point wheel_segmentation and k_selection at this cohort: pools, K-selection results, figures and
                   per-session labels go to separate folders, so the original 102-mouse results are not overwritten
    session_summary()  one row per labelled session (cached): movement-type usage, speeds, rates (see its docstring)
    epoch_counts()     per session (and optional trial windows): movement counts of each type in each trial epoch
    epoch_features()   -> movement-type probabilities per epoch, movements per trial per epoch, mean speed per epoch
    session_wheel_table()  sessions x the 51 per-epoch wheel features + mouse metadata (notebooks 4, 5)
    speed_quintiles()  learners in 5 quantiles of days to trained (Q1 = fastest) + 'nonlearner'
    session_pcs()      the session PCA of notebook 4 (PC1..PC6 per session)
    raw_wheel(), session_labels()   a session's raw wheel (design matrix or ONE) and labelled movements
    missed_motion()    per session (raw wheel on disk): share of wheel motion outside the detected movements
    movement_params()  per session (first sessions): how often / how vigorous / how monotonic the movements are
    fig_style(nb)      presentation style for the notebooks' figures; returns save(name) -> figures/notebooks/<nb>/
    TYPE_COLORS    colour per type: lightness = mean speed, teal smooth / amber jittery (reversals); type_colors()
    TYPE_NAMES     short descriptive names of the K = 15 clusters of this cohort's fit (numbered by median peak speed)
    --stage label  label every movement of every cohort session with the chosen K (K = 15, picked on the K-selection
                   results: stability peak, every cluster shared across mice; OUT_DIR/labels/labels_<eid>_<mouse>.pqt)

    python wheel_cohort.py --stage pool|fit|stability|plots|all|label [--ks ...] [--n-jobs 6]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                       # noqa: E402
import wheel_stream as wst                # noqa: E402

QC_EXCLUDE = ['_task_wheel_integrity']
QC_FLAG = ['_task_trial_length', '_task_reward_volumes']
QC_FAIL_BINS = (0.9, 0.5)                 # = passing on < 90 % of trials
import wheel_segmentation as _wseg      # noqa: E402  detector version (WHEEL_DETECTOR): own output / figure folders
OUT_DIR = co.OUT / 'wheel' / f'segmentation{_wseg.SUFFIX}'
FIG_DIR = HERE / 'figures' / f'k_selection_cohort{_wseg.SUFFIX}'      # original 102-mouse figures: figures/k_selection
K_FINAL = 15                              # chosen 2026-12-04 from the K-selection results


def qc_table():
    S = wst.sessions()
    log = pd.read_parquet(wst.LOG if wst.LOG.exists() else wst.W / 'log.pqt').drop_duplicates('eid', keep='last').set_index('eid').status
    S['status'] = S.eid.map(log).fillna('not run')
    Q = pd.read_parquet(co.OUT / 'session_qc.pqt').drop_duplicates('eid').set_index('eid')
    q = Q.reindex(S.eid)
    S['ibl_qc'] = q.qc.to_numpy()
    fail = np.zeros(len(S), bool)
    for c in QC_EXCLUDE + QC_FLAG:
        f = q[c].isin(QC_FAIL_BINS).to_numpy()
        S['fail' + c] = f
        if c in QC_EXCLUDE:
            fail |= f
    S['exclude'] = fail
    S['critical'] = S.ibl_qc.eq('CRITICAL').to_numpy()
    S['no_qc'] = S.ibl_qc.isna().to_numpy()
    import wheel_segmentation as wseg
    S['has_shapes'] = [wseg.has_shapes(m, e) for m, e in zip(S.mouse, S.eid)]
    return S


def cohort(stages=5):
    S = qc_table()
    S = S[S.has_shapes & ~S.exclude].copy()
    S['order'] = S.groupby('mouse').date.rank(method='first').astype(int)
    S['position'] = S.groupby('mouse').order.transform(lambda o: (o.rank() - 1) / max(len(o) - 1, 1))
    import wheel_segmentation as wseg
    S['stage'] = pd.Categorical(['T%d' % (min(int(p * stages), stages - 1) + 1) for p in S.position],
                                wseg.STAGES, ordered=True)
    return S[['mouse', 'eid', 'date', 'order', 'position', 'stage', 'group', 'lab', 'critical']].reset_index(drop=True)


def use():
    """Redirect wheel_segmentation / k_selection to this cohort (call before building pools or fitting)."""
    import wheel_segmentation as wseg
    import k_selection as ks
    c = cohort()
    lab = c.groupby('mouse').lab.first()
    wseg.cohort = lambda mice=None: c if mice is None else c[c.mouse.isin(mice)]
    wseg.mouse_lab = lambda: lab
    wseg.OUT_DIR = OUT_DIR
    wseg.LABEL_DIR = LABEL_DIR
    ks.RES_DIR = OUT_DIR / 'k_selection'
    ks.FIG_DIR = FIG_DIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return c


LABEL_DIR = OUT_DIR / 'labels'


def _label_one(mouse, eid, models):
    # joblib workers re-import wheel_segmentation, so the LABEL_DIR redirect of use() is set again here (otherwise
    # the original 102-mouse labels would be overwritten)
    import wheel_segmentation as wseg
    wseg.LABEL_DIR = LABEL_DIR
    try:
        return wseg.label_session(mouse, eid, models)
    except Exception as ex:                       # noqa: BLE001
        return f'error {type(ex).__name__}: {ex}'


def label_all(ks=(K_FINAL,), c=None, n_jobs=6):
    """Label every movement of every cohort session (wheel_segmentation.label_session) with the cohort's K fits."""
    from joblib import Parallel, delayed
    import wheel_segmentation as wseg
    c = use() if c is None else c
    models = {k: wseg.load_model(k) for k in ks}
    res = Parallel(n_jobs=n_jobs)(delayed(_label_one)(m, e, models) for m, e in zip(c.mouse, c.eid))
    return pd.Series(res, index=pd.MultiIndex.from_frame(c[['mouse', 'eid']]))


# Names: one word from each pair, by fixed cuts on the type's typical values (pool, 6_movement_types_K15 M2):
#   slow / fast = mean speed > 1.2 rad/s;  short / long = median duration > 0.45 s;
#   smooth / jittery = mean reversals > 2;  monotonic / non-monotonic = mean reversals < 0.75;
#   a number when several types share the four words (in type order, i.e. by peak speed).
# Old descriptive names (before 2026-12-04) in TYPE_NAMES_OLD.
TYPE_NAMES = {0: 'slow short smooth monotonic 1', 1: 'slow short smooth non-monotonic 1',
              2: 'slow short smooth monotonic 2', 3: 'slow short smooth monotonic 3', 4: 'fast short smooth monotonic',
              5: 'slow long jittery non-monotonic 1', 6: 'slow short smooth non-monotonic 2',
              7: 'slow long smooth non-monotonic 1', 8: 'slow long smooth non-monotonic 2',
              9: 'fast long smooth monotonic', 10: 'fast long jittery non-monotonic 1',
              11: 'slow long jittery non-monotonic 2', 12: 'fast long smooth non-monotonic',
              13: 'fast long jittery non-monotonic 2', 14: 'fast long jittery non-monotonic 3'}
TYPE_NAMES_OLD = {0: 'slow small push', 1: 'small push-return', 2: 'small push', 3: 'push, plateau', 4: 'smooth push',
              5: 'slow jittery bout', 6: 'push-return', 7: 'push, two humps', 8: 'push + return', 9: 'long smooth push',
              10: 'push + corrections', 11: 'long jittery bout', 12: 'fast clean push', 13: 'long fast push',
              14: 'fast long bout'}
# Movement-type colours. LIGHTNESS = mean-speed rank (pale = slow, dark = fast); HUE = smooth (teal) vs jittery (amber),
# by the type's mean number of direction reversals (cut at 2, as 'jittery' in the names); SATURATION = how far from the cut (log scale, each
# side scaled to its own extreme), so 8 (1.7 reversals) is nearly grey. OKLCH, as the paper's state
# palettes. Per-type values: medians / means over the K = 15 fit pool (6_movement_types_K15, M2).
TYPE_MEAN_SPEED = [0.53, 0.67, 0.88, 0.93, 1.32, 0.84, 1.11, 1.07, 1.11, 1.44, 1.29, 1.19, 1.87, 1.68, 2.35]  # rad/s
TYPE_REVERSALS = [0.01, 1.03, 0.06, 0.46, 0.04, 3.32, 1.12, 1.42, 1.72, 0.63, 2.72, 6.25, 1.15, 3.23, 5.22]     # mean
HUE_SMOOTH, HUE_JITTERY, REV_CUT = 180, 75, 2.0   # cut = the 'jittery' cut of the names
if _wseg.DETECTOR == '2count':
    # finer detector (2 counts; its own K = 15 fit, segmentation_2count): same naming cuts and colour rule, values from
    # its fit pool (median over members of the mean |velocity| of the padded shape, mean reversals, median duration)
    TYPE_NAMES = {0: 'slow short smooth monotonic 1', 1: 'slow long jittery non-monotonic 1',
                  2: 'slow short smooth monotonic 2', 3: 'slow long jittery non-monotonic 2',
                  4: 'slow short smooth non-monotonic', 5: 'slow long smooth monotonic',
                  6: 'slow long jittery non-monotonic 3', 7: 'slow long smooth non-monotonic 1',
                  8: 'slow long jittery non-monotonic 4', 9: 'slow long jittery non-monotonic 5',
                  10: 'slow long smooth non-monotonic 2', 11: 'slow long jittery non-monotonic 6',
                  12: 'slow long jittery non-monotonic 7', 13: 'slow long jittery non-monotonic 8',
                  14: 'fast long jittery non-monotonic'}
    TYPE_NAMES_OLD = {}
    TYPE_MEAN_SPEED = [0.21, 0.29, 0.37, 0.58, 0.73, 0.92, 0.57, 0.95, 0.65, 0.66, 1.19, 1.15, 1.12, 1.01, 1.72]
    TYPE_REVERSALS = [0.27, 2.08, 0.74, 2.82, 1.04, 0.41, 2.03, 1.45, 7.17, 4.62, 1.27, 2.37, 3.36, 8.1, 5.73]


def _oklch_to_hex(L, C, h):
    """OKLCH -> hex, reducing chroma until the colour is in sRGB."""
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    for _ in range(300):
        lab = np.array([L, C * np.cos(np.radians(h)), C * np.sin(np.radians(h))])
        lin = np.linalg.inv(M1) @ (np.linalg.inv(M2) @ lab) ** 3
        rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.abs(lin) ** (1 / 2.4) - 0.055)
        if (rgb >= -1e-6).all() and (rgb <= 1 + 1e-6).all():
            break
        C *= 0.98
    return '#' + ''.join(f'{int(round(v * 255)):02X}' for v in np.clip(rgb, 0, 1))


def type_colors(L_range=(0.86, 0.40), c_min=0.07, c_max=0.20, rev_cut=None):
    """Hex colour per movement type (index = type), by the rule above."""
    k = len(TYPE_MEAN_SPEED)
    L = np.interp(np.argsort(np.argsort(TYPE_MEAN_SPEED)), [0, k - 1], L_range)
    gap = np.log((np.asarray(TYPE_REVERSALS) + .5) / ((REV_CUT if rev_cut is None else rev_cut) + .5))
    gap = np.where(gap > 0, gap / gap.max(), gap / -gap.min())
    out = []
    for i in range(k):
        h = HUE_JITTERY if gap[i] > 0 else HUE_SMOOTH
        if h == HUE_JITTERY and L[i] < .6:
            h = 64                                   # dark amber turns brown, not olive
        out.append(_oklch_to_hex(L[i], min(c_min + (c_max - c_min) * abs(gap[i]), .05 + .2 * (1 - L[i])), h))
    return out


TYPE_COLORS = type_colors()

EPOCHS = {'pre-stim': 't_pre_stim', 'response': 't_response', 'post-feedback': 't_post_feedback'}


def _summary_one(mouse, eid, k=K_FINAL):
    import wheel_stream as wst
    f = LABEL_DIR / f'labels_{eid}_{mouse}.pqt'
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    row = dict(eid=eid, n_moves_all=len(d))
    ms = wst.MS / f'{eid}.pqt'
    if len(d) and ms.exists():
        d = d.merge(pd.read_parquet(ms)[['movement', 'mean_speed']], on='movement', how='left')
    else:
        d['mean_speed'] = np.nan
    d = d[~d.artefact & (d.trial >= 0)]
    row['n_moves'] = len(d)
    cnt = d[f'c{k}'].value_counts()
    for c in range(k):
        row[f'u{c}'] = cnt.get(c, 0) / len(d) if len(d) else np.nan
        row[f'v{c}'] = d.mean_speed[d[f'c{k}'] == c].median() if cnt.get(c, 0) else np.nan
    row['mean_speed'] = d.mean_speed.median() if len(d) else np.nan
    row['peak_speed'] = d.peak.median() if len(d) else np.nan
    row['duration'] = d.duration.median() if len(d) else np.nan
    et = wst.W / 'epoch_times' / f'{eid}.pqt'
    E = pd.read_parquet(et) if et.exists() else pd.DataFrame()
    row['n_trials_moves'] = int(d.trial.max()) + 1 if len(d) else 0
    # rates need the epoch times of (nearly) all trials: epoch_times keeps only trials with ordered start <= stim <=
    # feedback, so sessions where most trials fail that (missing stimOn / feedback times) would get inflated rates
    if len(E) and E.iloc[0].n_trials >= .8 * row['n_trials_moves']:
        e = E.iloc[0]
        ne = d.epoch.value_counts()
        tot = sum(e[c] for c in EPOCHS.values())
        row['n_trials'] = e.n_trials
        row['rate_all'] = sum(ne.get(x, 0) for x in EPOCHS) / tot * 60 if tot > 0 else np.nan
        for x, c in EPOCHS.items():
            row['rate_' + x.replace('-', '_')] = ne.get(x, 0) / e[c] * 60 if e[c] > 0 else np.nan
        row['moves_per_trial'] = ne.get('response', 0) / e.n_trials if e.n_trials > 0 else np.nan
    return row


def session_summary(overwrite=False, n_jobs=8):
    """One row per labelled cohort session (movements inside trials, encoder artefacts dropped):
        u0..u14          share of the session's movements of each type (usage)
        v0..v14          median mean speed of that type (rad/s; mean |velocity| over the movement itself)
        mean_speed, peak_speed, duration   medians over the session's movements
        rate_all, rate_pre_stim, rate_response, rate_post_feedback   movements / min of time in that epoch
        moves_per_trial  response-epoch movements per trial
                         (rates NaN when < 80 % of the session's trials have valid epoch times)
        n_moves (inside trials), n_moves_all, n_trials
    plus mouse, date, lab, cohort group, day (training date, 1 = first; learning_curves.day_table) and position along
    training as in learning_overview (0 = first training date, 1 = trained date for learners / last date otherwise).
    Sessions with no movements (ZM_2106's last 14 sessions: extraction gave none) are dropped.
    Cached in OUT_DIR / session_summary.pqt."""
    f = OUT_DIR / 'session_summary.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = cohort()
    rows = Parallel(n_jobs=n_jobs)(delayed(_summary_one)(m, e) for m, e in zip(c.mouse, c.eid))
    S = pd.DataFrame([r for r in rows if r is not None])
    S = c[['mouse', 'eid', 'date', 'lab', 'group']].merge(S, on='eid')
    S = S[S.n_moves > 0].reset_index(drop=True)
    sys.path.insert(0, str(RL / 'learning_overview'))
    import learning_curves as lc
    D = lc.day_table()[['subject', 'date', 'day', 'position']].rename(columns={'subject': 'mouse'})
    S = S.merge(D, on=['mouse', 'date'], how='left')
    S.to_parquet(f)
    return S


EP_SHORT = {'pre-stim': 'pre', 'response': 'resp', 'post-feedback': 'post'}
CLR_PSEUDO = 0.5


def _epoch_one(mouse, eid, windows, k=K_FINAL):
    import wheel_stream as wst
    f = LABEL_DIR / f'labels_{eid}_{mouse}.pqt'
    if not f.exists():
        return []
    d = pd.read_parquet(f)
    ms = wst.MS / f'{eid}.pqt'
    d = d.merge(pd.read_parquet(ms)[['movement', 'mean_speed']], on='movement', how='left') if ms.exists() and len(d) \
        else d.assign(mean_speed=np.nan)
    n_tr = int(d.trial.max()) + 1 if len(d) else 0
    d = d[~d.artefact & (d.trial >= 0) & d.epoch.isin(list(EP_SHORT))]
    rows = []
    for w, (lo, hi) in (windows or {'all': (0, None)}).items():
        hi_ = n_tr if hi is None else min(hi, n_tr)
        if hi_ - lo <= 0:
            continue
        x = d[(d.trial >= lo) & (d.trial < hi_)]
        row = dict(eid=eid, window=w, n_trials=hi_ - lo)
        for ep, sh in EP_SHORT.items():
            xe = x[x.epoch == ep]
            cnt = xe[f'c{k}'].value_counts()
            for c in range(k):
                row[f'n_{sh}_{c}'] = int(cnt.get(c, 0))
            row[f'speedsum_{sh}'] = float(xe.mean_speed.sum()); row[f'speedn_{sh}'] = int(xe.mean_speed.notna().sum())
        rows.append(row)
    return rows


def epoch_counts(sessions=None, windows=None, overwrite=False, n_jobs=8):
    """Counts of each movement type (K = 15) in each trial epoch (pre-stim, response, post-feedback; a movement belongs
    to the epoch its onset falls in), movements inside trials, artefacts dropped. One row per session x window:
        n_<pre|resp|post>_<type>   counts;  speedsum_ / speedn_<epoch>   sum and number of movement mean speeds
        n_trials                   trials in the window (trial index from the labels: trials up to the last one with
                                   a movement)
    windows: {name: (first trial, last trial + 1 or None)}; default one window 'all' = whole session.
    sessions: DataFrame with mouse, eid (default: the whole cohort, cached in OUT_DIR / epoch_counts.pqt)."""
    f = OUT_DIR / 'epoch_counts.pqt'
    cache = sessions is None and windows is None
    if cache and f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    sessions = cohort() if sessions is None else sessions
    res = Parallel(n_jobs=n_jobs)(delayed(_epoch_one)(m, e, windows) for m, e in zip(sessions.mouse, sessions.eid))
    out = pd.DataFrame([r for rr in res for r in rr])
    if cache:
        out.to_parquet(f)
    return out


def epoch_features(counts, by, k=K_FINAL):
    """Counts (epoch_counts rows, summed within `by` groups, e.g. a mouse's training date) -> per group:
        p_<epoch>_<type>   probability of each movement type among the epoch's movements
        clr_<epoch>_<type> centred log-ratio of those probabilities (pseudocount CLR_PSEUDO movements per type):
                           log p - mean over the epoch's 15 types of log p; the coordinates PCA should see, since
                           the 15 probabilities of an epoch are tied by summing to 1
        rate_<epoch>       movements per trial in that epoch
        speed_<epoch>      mean of the movements' mean speeds (rad/s)
        n_<epoch>          number of movements"""
    num = [c for c in counts.columns if c.startswith(('n_', 'speedsum_', 'speedn_'))]
    g = counts.groupby(by)[num].sum()
    out = pd.DataFrame(index=g.index)
    for sh in EP_SHORT.values():
        cols = [f'n_{sh}_{c}' for c in range(k)]
        tot = g[cols].sum(1)
        for c in range(k):
            out[f'p_{sh}_{c}'] = g[f'n_{sh}_{c}'] / tot.replace(0, np.nan)
        lp = np.log((g[cols].to_numpy(float) + CLR_PSEUDO) / (tot.to_numpy(float)[:, None] + k * CLR_PSEUDO))
        lp = lp - lp.mean(1, keepdims=True)
        lp[tot.to_numpy() == 0] = np.nan
        for c in range(k):
            out[f'clr_{sh}_{c}'] = lp[:, c]
        out[f'rate_{sh}'] = tot / g.n_trials.replace(0, np.nan)
        out[f'speed_{sh}'] = g[f'speedsum_{sh}'] / g[f'speedn_{sh}'].replace(0, np.nan)
        out[f'n_{sh}'] = tot
    return out


WHEEL_FEATS = [f'clr_{e}_{c}' for e in EP_SHORT.values() for c in range(K_FINAL)] + \
              [f'rate_{e}' for e in EP_SHORT.values()] + [f'speed_{e}' for e in EP_SHORT.values()]


def speed_quintiles(M):
    """Learners in 5 quantiles of days to trained (Q1 = fastest), 'nonlearner' for non-learners, NaN otherwise."""
    L = M[M.group == 'learner']
    q = pd.qcut(L.days_to_trained.rank(method='first'), 5, labels=[f'Q{i}' for i in range(1, 6)]).astype(str)
    out = q.reindex(M.index).astype(object)
    out[M.group == 'nonlearner'] = 'nonlearner'
    return out


def session_wheel_table():
    """One row per labelled session: mouse metadata + WHEEL_FEATS (centred log-ratio type shares, movements per trial
    and mean speed per epoch). position = 0 at day 1 .. 1 at the trained date (learners) / last day of the window
    (others); stage = T1-T5 bin of position (0-4); speed_group = speed_quintiles; days_to_trained, group, lab."""
    sys.path.insert(0, str(RL / 'learning_overview'))
    import learning_curves as lc
    import cohort as co_
    M = co_.mouse_table()
    S = session_summary()[['mouse', 'eid', 'date', 'day', 'position', 'lab', 'group']]
    F = epoch_features(epoch_counts(), 'eid')
    T = S.merge(F[WHEEL_FEATS], left_on='eid', right_index=True).rename(columns={'mouse': 'subject'})
    T = T.merge(cohort()[['eid', 'order']], on='eid')
    last = T.groupby('subject').day.transform('max')
    nl = T.group != 'learner'
    T.loc[nl, 'position'] = ((T.day - 1) / (last - 1).clip(lower=1))[nl]
    T['stage'] = lc.warp_bins(T, 5)
    T['speed_group'] = T.subject.map(speed_quintiles(M))
    T['days_to_trained'] = T.subject.map(M.days_to_trained)
    T['not_naive'] = T.subject.map(M.flag_not_naive)
    return T.reset_index(drop=True)


def session_pcs(n_pc=6):
    """The session PCA of 4_session_wheel_pca (same code): session_wheel_table() + PC1..PC<n_pc> (weighted PCA, equal
    weight per mouse x stage, signs = increasing along training) and the explained-variance ratios."""
    from scipy import stats
    T = session_wheel_table()
    X = T[WHEEL_FEATS].to_numpy(float)
    w = 1 / T.groupby(['subject', 'stage']).eid.transform('size').to_numpy(float); w /= w.sum()
    mu = np.nansum(X * w[:, None], 0) / np.sum(w[:, None] * np.isfinite(X), 0)
    X = np.where(np.isnan(X), mu, X)
    sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(0)); Z = (X - mu) / sd
    ev, V = np.linalg.eigh((Z * w[:, None]).T @ Z); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
    P = Z @ V[:, :n_pc]
    for i in range(n_pc):
        if stats.spearmanr(P[:, i], T.position)[0] < 0:
            P[:, i] *= -1
        T[f'PC{i + 1}'] = P[:, i]
    return T, ev / ev.sum()


# ------------------------------------------------------------------------------------------------
# Raw wheel (examples, and what the movement detector leaves out)
# ------------------------------------------------------------------------------------------------
def raw_wheel(mouse, eid, one=None):
    """(t, position) of a session's wheel: the 200 Hz design matrix where it is still on disk (original 102-mouse
    cohort), otherwise the ALF wheel through ONE (local cache first)."""
    import wheel_states_stages as ws
    d = ws._dm_path(mouse, eid)
    if d is not None and (d / f'design_matrix_{eid}_{mouse}').exists():
        dm = pd.read_parquet(d / f'design_matrix_{eid}_{mouse}', columns=['times', 'position']).dropna()
        return dm.times.to_numpy(float), dm.position.to_numpy(float)
    if one is None:
        from one.api import ONE
        one = ONE(base_url='https://alyx.internationalbrainlab.org')
    w = one.load_object(eid, 'wheel', collection='alf')
    return np.asarray(w['timestamps'], float), np.asarray(w['position'], float)


def session_labels(mouse, eid):
    """The labelled movements of a session (onset, offset, c15, epoch, trial, direction, artefact, ...)."""
    return pd.read_parquet(LABEL_DIR / f'labels_{eid}_{mouse}.pqt')


PAD = 0.05                                # s; the shapes the clusters are fitted on extend each interval by this


def _missed_one(mouse, eid):
    import wheel_states_stages as ws
    import brainbox.behavior.wheel as wh
    d = ws._dm_path(mouse, eid)
    if d is None or not (d / f'design_matrix_{eid}_{mouse}').exists():
        return None
    t, p = raw_wheel(mouse, eid)
    pos, tt = wh.interpolate_position(t, p, freq=1000)
    tr = pd.read_parquet(d / f'trials_{eid}_{mouse}')
    t0, t1 = np.nanmin(tr.intervals_0), np.nanmax(tr.intervals_1)
    m = (tt >= t0) & (tt <= t1)
    tt, pos = tt[m], pos[m]
    step = np.abs(np.diff(pos)); tm = tt[1:]
    v = np.gradient(pos, tt)
    lab = session_labels(mouse, eid)
    lab = lab[~lab.artefact]
    def inside(pad):
        ins = np.zeros(len(tt), bool)
        i0 = np.searchsorted(tt, lab.onset.to_numpy() - pad); i1 = np.searchsorted(tt, lab.offset.to_numpy() + pad)
        for a, b in zip(i0, i1):
            ins[a:b + 1] = True
        return ins
    ins, insp = inside(0), inside(PAD)
    # stretches of motion outside any interval: connected runs of steps outside, split at >= 100 ms stillness
    out = ~ins[1:] & (step > 0)
    total = step.sum()
    row = dict(eid=eid, mouse=mouse, path_total=total, duration_s=tt[-1] - tt[0],
               frac_path_out=step[~ins[1:]].sum() / total if total else np.nan,
               frac_path_out_pad=step[~insp[1:]].sum() / total if total else np.nan)
    for thr in (.5, 1., 2.):
        fast = np.abs(v) > thr
        row[f'frac_fast{thr:g}_out'] = (fast & ~ins).sum() / fast.sum() if fast.sum() else np.nan
    # where the outside path is: tail (within 0.3 s after an offset), lead (0.3 s before an onset), or elsewhere
    near_off = np.zeros(len(tt), bool); near_on = np.zeros(len(tt), bool)
    for a, b in zip(np.searchsorted(tt, lab.offset.to_numpy()), np.searchsorted(tt, lab.offset.to_numpy() + .3)):
        near_off[a:b] = True
    for a, b in zip(np.searchsorted(tt, lab.onset.to_numpy() - .3), np.searchsorted(tt, lab.onset.to_numpy())):
        near_on[a:b] = True
    o = ~ins[1:]
    row['frac_path_tail'] = step[o & near_off[1:]].sum() / total if total else np.nan
    row['frac_path_lead'] = step[o & near_on[1:] & ~near_off[1:]].sum() / total if total else np.nan
    row['frac_path_isolated'] = step[o & ~near_on[1:] & ~near_off[1:]].sum() / total if total else np.nan
    return row


def missed_motion(overwrite=False, n_jobs=8):
    """Per session with the raw 200 Hz wheel still on disk (the original 102-mouse cohort's ~1,900 sessions), within
    the trials (first trial start .. last trial end), how much wheel motion falls outside the detected movements:
        frac_path_out        share of the wheel path (sum |d position|) outside the movement intervals
        frac_path_out_pad    the same with the intervals padded by PAD (the stretch the shapes / clusters see)
        frac_fast<v>_out     share of the time with |velocity| > v rad/s that is outside the intervals
        frac_path_tail / _lead / _isolated   the outside path split into: within 0.3 s after a movement's offset
                             (tails), within 0.3 s before an onset (lead-ins), elsewhere (movements never detected)
    Cached in OUT_DIR / missed_motion.pqt."""
    f = OUT_DIR / 'missed_motion.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    c = cohort()
    rows = Parallel(n_jobs=n_jobs)(delayed(_missed_one)(m, e) for m, e in zip(c.mouse, c.eid))
    R = pd.DataFrame([r for r in rows if r is not None])
    R.to_parquet(f)
    return R


# ------------------------------------------------------------------------------------------------
# Task-agnostic movement statistics (how often, how vigorous, how monotonic): movement_simulation/0_naive_movement_statistics
# ------------------------------------------------------------------------------------------------
def _params_one(mouse, eid):
    import wheel_segmentation as wseg
    import wheel_stream as wst
    f = LABEL_DIR / f'labels_{eid}_{mouse}.pqt'
    if not f.exists():
        return None
    lab = pd.read_parquet(f)
    fs, fi = wseg._paths(mouse, eid)
    S = np.load(fs)
    if len(S) != len(lab):
        return None
    keep = (~lab.artefact & (lab.trial >= 0)).to_numpy()
    lab, S = lab[keep].reset_index(drop=True), S[keep]
    if len(lab) < 20:
        return None
    dt = (lab.duration.to_numpy() + 2 * PAD) / S.shape[1]
    travel = np.abs(S).sum(1) * dt
    net = np.abs(S.sum(1) * dt)
    rev = np.array([wseg.wmc.reversals(a) for a in S])
    ms = wst.MS / f'{eid}.pqt'
    msp = lab[['movement']].merge(pd.read_parquet(ms)[['movement', 'mean_speed']], on='movement', how='left').mean_speed if ms.exists() else pd.Series(np.nan)
    on, off = lab.onset.to_numpy(), lab.offset.to_numpy()
    o = np.argsort(on); on, off = on[o], off[o]
    gaps = on[1:] - off[:-1]; gaps = gaps[gaps > 0]
    minutes = (off.max() - on.min()) / 60          # first to last movement inside the trials (task-agnostic)
    moving = (off - on).sum() / 60
    return dict(eid=eid, mouse=mouse, n_moves=len(lab), minutes=minutes,
                # how often
                rate_per_min=len(lab) / minutes, frac_time_moving=moving / minutes,
                gap_median=np.median(gaps), gap_log_sd=np.log10(gaps).std(), frac_gaps_short=(gaps < 0.5).mean(),
                # how vigorous
                peak_median=lab.peak.median(), mean_speed_median=float(np.nanmedian(msp)), travel_median=np.median(travel),
                duration_median=lab.duration.median(),
                # how monotonic
                frac_monotonic=(rev == 0).mean(), reversals_mean=rev.mean(), net_over_travel=np.median(net / travel))


MOVE_PARAMS = {'rate_per_min': ('movements per minute', 'how often'), 'frac_time_moving': ('fraction of time moving', 'how often'),
               'gap_median': ('median pause between movements (s)', 'how often'),
               'frac_gaps_short': ('pauses < 0.5 s (fraction; bursts)', 'how often'),
               'peak_median': ('median peak speed (rad/s)', 'how vigorous'), 'mean_speed_median': ('median mean speed (rad/s)', 'how vigorous'),
               'travel_median': ('median travel per movement (rad)', 'how vigorous'), 'duration_median': ('median duration (s)', 'how vigorous'),
               'frac_monotonic': ('monotonic movements (fraction, no reversal)', 'how monotonic'),
               'reversals_mean': ('reversals per movement (mean)', 'how monotonic'),
               'net_over_travel': ('net displacement / travel (median)', 'how monotonic')}


def movement_params(max_order=3, overwrite=False, n_jobs=8):
    """Per session (training sessions 1..max_order of each mouse), task-agnostic statistics of the movements inside
    the trials: how often (rate, time moving, pauses), how vigorous (peak / mean speed, travel, duration), how
    monotonic (share without reversal, reversals, net / travel). Cached in OUT_DIR / movement_params.pqt."""
    f = OUT_DIR / 'movement_params.pqt'
    if f.exists() and not overwrite:
        P = pd.read_parquet(f)
        if P.order.max() >= max_order:
            return P[P.order <= max_order]
    from joblib import Parallel, delayed
    c = cohort(); c = c[c.order <= max_order]
    rows = Parallel(n_jobs=n_jobs)(delayed(_params_one)(m, e) for m, e in zip(c.mouse, c.eid))
    P = pd.DataFrame([r for r in rows if r is not None]).merge(c[['eid', 'order']], on='eid')
    P.to_parquet(f)
    return P


def fig_style(nb, out=None):
    """Figure style for slides: larger fonts, no top / right spines, sharper inline display. Returns save(name), which
    writes every open figure of the current cell as a 300-dpi PNG to figures/notebooks/<nb>/<name>[_<i>].png."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'figure.dpi': 130, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.size': 12,
                         'axes.titlesize': 12, 'axes.labelsize': 12, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
                         'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'normal', 'figure.titlesize': 13})
    out = HERE / 'figures' / 'notebooks' / nb if out is None else pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def save(name):
        nums = plt.get_fignums()
        for i, n in enumerate(nums):
            plt.figure(n).savefig(out / (f'{name}_{i + 1}.png' if len(nums) > 1 else f'{name}.png'))
    return save


if __name__ == '__main__':
    import argparse
    import k_selection as ks
    ap = argparse.ArgumentParser()
    ap.add_argument('--ks', type=int, nargs='+', default=ks.KS)
    ap.add_argument('--n-jobs', type=int, default=6)
    ap.add_argument('--stage', choices=['pool', 'fit', 'stability', 'all', 'plots', 'label'], default='all')
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    c = use()
    import wheel_segmentation as wseg
    print(f'cohort: {len(c)} sessions, {c.mouse.nunique()} mice; CRITICAL kept: {int(c.critical.sum())}', flush=True)
    if a.stage == 'pool':
        for s in ks.POOL_SEEDS:
            S, P = wseg.build_pool(seed=s)
            print(f'pool seed {s}: {len(P):,} movements, {P.mouse.nunique()} mice, {P.eid.nunique()} sessions', flush=True)
    if a.stage in ('fit', 'all'):
        print(ks.run_fit(a.ks, a.n_jobs).round(3).to_string(), flush=True)
    if a.stage in ('stability', 'all'):
        print(ks.run_stability(a.ks, a.n_jobs).round(3).to_string(), flush=True)
    if a.stage in ('fit', 'stability', 'all', 'plots'):
        ks.plots(a.ks)
    if a.stage == 'label':
        ks_label = tuple(a.ks) if a.ks != ks.KS else (K_FINAL,)
        r = label_all(ks_label, c, n_jobs=a.n_jobs)
        st = r.str.split().str[0]
        print(st.value_counts().to_string(), flush=True)
        r[~st.isin(['ok', 'cached'])].to_csv(OUT_DIR / 'labels_failed.csv')
        print('labels in', LABEL_DIR, flush=True)

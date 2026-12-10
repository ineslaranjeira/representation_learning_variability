"""
Open-loop sampler of naive wheel-movement streams (representation_learning/movement_simulation/; analysis in
1_movement_sampler.ipynb). Movements and labels come from wheel_segmentation (wheel_cohort); task-agnostic statistics as
0_naive_movement_statistics. No task: a stream is pauses and real movements, nothing else.

A session is summarised by THETA (task-agnostic, as 0_naive_movement_statistics):
    pauses between movements are BIMODAL (97 % of sessions prefer 2 components by BIC): short pauses inside bouts
    (~0.5 s) and long pauses between bouts (~5 s). A two-component log-normal mixture per session:
    p_short       share of pauses that are short (how bursty)
    mu_short, sd_short, mu_long, sd_long   mean / SD of log10 pause (s) of each component
    log_rate      log10 movements per minute (first to last movement inside the trials; follows from pauses + durations)
    gap_mu, gap_sd   mean / SD of all log10 pauses (descriptive only)
    speed         mean over movements of log10 mean speed (rad/s; travel / duration of the detected movement)
    length        mean over movements of log10 duration (s)
    monotonic     fraction of movements without a direction reversal
    dir_bias      direction bias: |share of movements whose first half goes in the + (CCW) direction - 0.5| (0 = balanced,
                  0.5 = always the same way); p_dir = that share (signed, per session). Day-1 p_dir tracks the signed
                  choice bias across mice at rho .83. In a simulated stream each movement is played in the preferred
                  direction with probability 0.5 + dir_bias (the shapes are sign-aligned, so the direction is free)

    library()            every movement of the day-1 sessions (no artefacts, inside trials): its signed velocity shape
                         (the detected interval only, without the 50 ms pads), duration, travel, mean / peak speed,
                         reversals, type (c15), session. Cached.
    session_theta()      THETA of every day-1 session (+ PC2, days to trained, group). Cached.
    tilt(target)         weights on the library movements: the maximum-entropy reweighting of the library whose
                         weighted mean of (speed, length, monotonic) equals the target (exponential tilting); the
                         library's shapes and the joint distribution of the other properties are kept as much as possible
    simulate(theta)      a stream: pauses ~ log-normal(gap_mu, gap_sd); movements drawn with the tilt weights; returns the
                         movement table and the velocity / position trace at FS Hz
    theta_along(axis, x) THETA predicted from the axis by linear regression over day-1 sessions: axis = 'PC2' (session-1
                         PC2), 'speed' (log10 days to trained, learners) or 'LD1' (the paper's individuality axis from
                         proficient sessions, ~55 mice); x in axis units (see axis_values)
    theta_vary(name, q)  THETA at the cohort medians with ONE component set to its q-quantile

    FIVE-PARAMETER version (used from notebook 1 on): THETA5 = between-bout pause (mu_long: how often), speed, length,
    monotonic, direction bias; the rest of the pause shape (p_short, mu_short, sd_short, sd_long) fixed at the cohort medians
    (mu_long alone explains 86 % of the between-mouse variance of movements per minute). Consecutive pauses are
    independent (P(short | previous short) = P(short)), so each pause is short with probability p_short (Bernoulli).
    theta5(th)           a full THETA from the four values (others fixed)
    theta5_along(axis, x), theta5_vary(name, q)   as theta_along / theta_vary, five-parameter
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview', HERE.parent / 'wheel_segmentation', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import wheel_cohort as wc            # noqa: E402

FS = 100                             # Hz, output trace
THETA = ['log_rate', 'p_short', 'mu_short', 'sd_short', 'mu_long', 'sd_long', 'speed', 'length', 'monotonic', 'dir_bias']
PAUSE = ['p_short', 'mu_short', 'sd_short', 'mu_long', 'sd_long']
TILT = ['speed', 'length', 'monotonic']       # matched by tilting the movement library
FEAT = {'speed': 'log_mean_speed', 'length': 'log_duration', 'monotonic': 'mono'}


import wheel_segmentation as _wseg     # noqa: E402
# detector version (WHEEL_DETECTOR, see wheel_segmentation): the 2-count version caches in simulation_2count; it takes
# the session axes (PC2, PLS1, LD1, learning speed) from the current (8-count) version, so both share the same axes
SUFFIX = _wseg.SUFFIX
OUT_8 = wc.OUT_DIR.parent / 'simulation'        # data/training/learning_cohort/wheel/simulation
OUT = wc.OUT_DIR.parent / f'simulation{SUFFIX}'


def _paths():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / 'sampler_library.pqt', OUT / 'sampler_library_shapes.npy', OUT / 'sampler_theta.pqt'


def _lib_one(mouse, eid, order):
    import wheel_segmentation as wseg
    S = np.load(wseg._paths(mouse, eid)[0])
    if (wc.LABEL_DIR / f'labels_{eid}_{mouse}.pqt').exists():
        lab = wc.session_labels(mouse, eid)
    else:                                   # unlabelled detector version: the same table from the shapes, no type
        info = pd.read_parquet(wseg._paths(mouse, eid)[1])
        lab = info.assign(artefact=(info.peak >= wseg.MAX_PEAK).to_numpy(), direction=wseg.direction(S) if len(S) else [], c15=-1)
    if len(S) != len(lab):
        return None
    keep = (~lab.artefact & (lab.trial >= 0)).to_numpy()
    lab, S = lab[keep].reset_index(drop=True), S[keep]
    if len(lab) < 20:
        return None
    n = S.shape[1]
    dur = lab.duration.to_numpy()
    k0 = np.round(wc.PAD / (dur + 2 * wc.PAD) * n).astype(int)
    core = np.zeros((len(S), 100), np.float32)
    travel, peak = np.empty(len(S)), np.empty(len(S))
    for i in range(len(S)):
        c = S[i, k0[i]:n - k0[i]]
        if len(c) < 2:
            c = S[i]
        core[i] = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(c)), c)
        travel[i] = np.abs(c).mean() * dur[i]
        peak[i] = np.abs(c).max()
    rev = np.array([wseg.wmc.reversals(a) for a in core])
    on, off = lab.onset.to_numpy(), lab.offset.to_numpy()
    o = np.argsort(on)
    gaps = np.r_[on[o][1:] - off[o][:-1], np.nan]
    T = pd.DataFrame(dict(eid=eid, mouse=mouse, order=order, onset=on[o], duration=dur[o], travel=travel[o], peak=peak[o],
                          reversals=rev[o], c15=lab.c15.to_numpy()[o], direction=lab.direction.to_numpy()[o], gap_after=gaps))
    return T, core[o]


def library(overwrite=False, n_jobs=8):
    fl, fs, _ = _paths()
    if fl.exists() and fs.exists() and not overwrite:
        return pd.read_parquet(fl), np.load(fs, mmap_mode='r')
    from joblib import Parallel, delayed
    c = wc.cohort(); c = c[c.order == 1]
    res = [r for r in Parallel(n_jobs=n_jobs)(delayed(_lib_one)(m, e, o) for m, e, o in zip(c.mouse, c.eid, c.order)) if r is not None]
    L = pd.concat([r[0] for r in res], ignore_index=True)
    S = np.concatenate([r[1] for r in res])
    L['mean_speed'] = L.travel / L.duration
    L['log_mean_speed'] = np.log10(L.mean_speed)
    L['log_duration'] = np.log10(L.duration)
    L['mono'] = (L.reversals == 0).astype(float)
    L.to_parquet(fl); np.save(fs, S)
    return L, np.load(fs, mmap_mode='r')


def session_theta(overwrite=False):
    _, _, ft = _paths()
    if ft.exists() and not overwrite:
        return pd.read_parquet(ft)
    L, _ = library()
    rows = []
    for e, g in L.groupby('eid'):
        gaps = g.gap_after.dropna(); gaps = gaps[gaps > 0]
        minutes = (g.onset.max() + g.duration.iloc[-1] - g.onset.min()) / 60
        rows.append(dict(eid=e, mouse=g.mouse.iloc[0], n_moves=len(g), minutes=minutes, log_rate=np.log10(len(g) / minutes),
                         gap_mu=np.log10(gaps).mean(), gap_sd=np.log10(gaps).std(), **pause_mixture(gaps),
                         speed=g.log_mean_speed.mean(), length=g.log_duration.mean(), monotonic=g.mono.mean(),
                         p_dir=(g.direction > 0).mean(), dir_bias=abs((g.direction > 0).mean() - .5)))
    Th = pd.DataFrame(rows)
    if SUFFIX:                              # axes from the current version (same sessions and mice)
        A = pd.read_parquet(OUT_8 / 'sampler_theta.pqt')[['eid', 'PC2', 'days_to_trained', 'group', 'lab', 'speed_group', 'LD1', 'PLS1']]
        Th = Th.merge(A, on='eid')
        Th.to_parquet(ft)
        return Th
    T, _ = wc.session_pcs()
    T = T[~T.not_naive & (T.order == 1)][['eid', 'PC2', 'days_to_trained', 'group', 'lab', 'speed_group']]
    Th = Th.merge(T, on='eid')
    Th['LD1'] = Th.mouse.map(ld1_per_mouse())
    Th['PLS1'] = Th.eid.map(pls1_session1())
    Th.to_parquet(ft)
    return Th


def pls1_session1(n_folds=10, seed=0):
    """Session-1 PLS1 on learning speed, as wheel_segmentation/5_supervised_projections_speed (S4): the 51 per-epoch
    wheel features of each mouse's first session (z-scored over all sessions as in the session PCA), one-component PLS
    on log10 days to trained, fitted on the learners. Scores are OUT OF FOLD for learners (10 folds of mice: each mouse
    scored by a model that did not see it) and from the full model for non-learners. Sign: + = slower learning (as
    PC2)."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import KFold
    T, _ = wc.session_pcs()
    X = T[wc.WHEEL_FEATS].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, 0), X)
    Z = (X - X.mean(0)) / X.std(0)
    s1 = (T.order == 1) & ~T.not_naive
    lrn = s1 & (T.group == 'learner') & T.days_to_trained.notna()
    Zl, y = Z[lrn.to_numpy()], np.log10(T.days_to_trained[lrn].to_numpy())
    sc = pd.Series(np.nan, index=T.eid)
    oof = np.empty(len(y))
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(Zl):
        m = PLSRegression(1, scale=False).fit(Zl[tr], y[tr]); oof[te] = m.transform(Zl[te])[:, 0]
        if np.corrcoef(m.transform(Zl[tr])[:, 0], y[tr])[0, 1] < 0: oof[te] *= -1
    sc[T.eid[lrn].to_numpy()] = oof
    full = PLSRegression(1, scale=False).fit(Zl, y)
    sgn = 1 if np.corrcoef(full.transform(Zl)[:, 0], y)[0, 1] > 0 else -1
    nl = s1 & ~lrn
    sc[T.eid[nl].to_numpy()] = sgn * full.transform(Z[nl.to_numpy()])[:, 0]
    return sc


AXES = ['PC2', 'PLS1', 'speed', 'LD1']
AXC = {'PC2': '#cc4778', 'PLS1': '#d95f02', 'speed': '#1b9e77', 'LD1': '#4a6fb5'}
AXLAB = {'PC2': 'session-1 PC2', 'PLS1': 'session-1 PLS1 (out of fold)', 'speed': 'days to trained (log10; left = fast)',
         'LD1': 'LD1 (~55 mice)'}


def axis_data(Th, ax):
    """(rows, axis values) for an axis: PC2 / PLS1 all mice with a value, speed = learners (log10 days), LD1 = its mice."""
    if ax == 'speed':
        d = Th[Th.group == 'learner']; return d, np.log10(d.days_to_trained)
    d = Th[Th[ax].notna()]; return d, d[ax]


def ld1_per_mouse():
    """The paper's individuality axis LD1 (proficient sessions; paper-individuality/lab_controls.LDA, mean over a mouse's
    sessions). Available for the ~55 mice of the individuality cohort only."""
    sys.path.insert(0, str(HERE.parents[1] / 'paper-individuality'))
    import lab_controls as lcn
    return lcn.LDA.groupby('mouse_name').LD1.mean()


def pause_mixture(gaps):
    """Two-component log-normal mixture of the pauses (s): p_short, mu_short, sd_short, mu_long, sd_long (log10)."""
    from sklearn.mixture import GaussianMixture
    x = np.log10(np.asarray(gaps, float)); x = x[np.isfinite(x)][:, None]
    m = GaussianMixture(2, random_state=0).fit(x)
    o = np.argsort(m.means_.ravel()); mu = m.means_.ravel()[o]; sd = np.sqrt(m.covariances_.ravel()[o])
    return dict(p_short=float(m.weights_[o[0]]), mu_short=float(mu[0]), sd_short=float(sd[0]), mu_long=float(mu[1]), sd_long=float(sd[1]))


def draw_pauses(theta, n, rng):
    short = rng.random(n) < theta['p_short']
    return 10 ** np.where(short, rng.normal(theta['mu_short'], theta['sd_short'], n), rng.normal(theta['mu_long'], theta['sd_long'], n))


def tilt(target, L=None, max_iter=200):
    """Weights (sum 1) on the library movements whose weighted means of the TILT features equal target
    (dict speed / length / monotonic): w ∝ exp(F β), β from the convex dual."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    L = library()[0] if L is None else L
    F = L[[FEAT[k] for k in TILT]].to_numpy(float)
    mu, sd = F.mean(0), F.std(0)
    Z = (F - mu) / sd
    t = (np.array([target[k] for k in TILT]) - mu) / sd
    f = lambda b: logsumexp(Z @ b) - t @ b
    def g(b):
        w = np.exp(Z @ b - logsumexp(Z @ b)); return Z.T @ w - t
    b = minimize(f, np.zeros(len(TILT)), jac=g, method='BFGS', options=dict(maxiter=max_iter)).x
    w = np.exp(Z @ b - logsumexp(Z @ b))
    return w


def simulate(theta, minutes=50., seed=0, L=None, S=None, w=None):
    """Stream of pauses and real movements for THETA. Returns (movement table, t, velocity, position).
    The pause before each movement from the two-component log-normal mixture; movements drawn with tilt weights (with replacement); each
    movement's shape is played at its own duration; direction as recorded (no task, so no preferred side)."""
    rng = np.random.default_rng(seed)
    if L is None or S is None:
        L, S = library()
    w = tilt(theta, L) if w is None else w
    n_guess = int(minutes * 60 / (0.05 + np.mean(draw_pauses(theta, 2000, rng)))) + 100
    idx = rng.choice(len(L), n_guess, p=w)
    gaps = draw_pauses(theta, n_guess, rng)
    dur = L.duration.to_numpy()[idx]
    p_pref = .5 + theta.get('dir_bias', 0.)                       # preferred direction = + (which side is arbitrary)
    sdir = np.where(rng.random(n_guess) < p_pref, 1, -1)
    onset = np.cumsum(gaps + np.r_[0, dur[:-1]])
    keep = onset + dur <= minutes * 60
    idx, onset, dur, sdir = idx[keep], onset[keep], dur[keep], sdir[keep]
    flip = sdir * L.direction.to_numpy()[idx]                    # play each shape in its drawn direction
    t = np.arange(0, minutes * 60, 1 / FS)
    v = np.zeros_like(t)
    for i, o, d, fl in zip(idx, onset, dur, flip):
        a, b = int(o * FS), int((o + d) * FS)
        if b > a:
            v[a:b] = fl * np.interp(np.linspace(0, 1, b - a), np.linspace(0, 1, S.shape[1]), S[i])
    M = L.iloc[idx].reset_index(drop=True).assign(sim_onset=onset, sim_offset=onset + dur, lib_index=idx, sim_direction=sdir)
    return M, t, v, np.cumsum(v) / FS


def sim_theta(M, minutes):
    """THETA re-measured on a simulated stream (same definitions as session_theta)."""
    gaps = (M.sim_onset.to_numpy()[1:] - M.sim_offset.to_numpy()[:-1])
    span = (M.sim_offset.max() - M.sim_onset.min()) / 60
    return dict(log_rate=np.log10(len(M) / span), gap_mu=np.log10(gaps).mean(), gap_sd=np.log10(gaps).std(), **pause_mixture(gaps),
                speed=M.log_mean_speed.mean(), length=M.log_duration.mean(), monotonic=M.mono.mean(),
                p_dir=(M.sim_direction > 0).mean(), dir_bias=abs((M.sim_direction > 0).mean() - .5))


def axis_values(Th=None):
    Th = session_theta() if Th is None else Th
    L = Th[Th.group == 'learner']
    return dict(PC2=Th.PC2, speed=np.log10(L.days_to_trained), LD1=Th.LD1.dropna(), PLS1=Th.PLS1.dropna())


def axis_fits(Th=None):
    """Per THETA component: intercept, slope on the axis, residual SD, r. axis 'PC2' (all mice) / 'speed' (learners,
    log10 days to trained)."""
    Th = session_theta() if Th is None else Th
    out = {}
    for ax in AXES:
        d, x = axis_data(Th, ax)
        rows = {}
        for k in THETA:
            b1, b0 = np.polyfit(x, d[k], 1)
            res = d[k] - (b0 + b1 * x)
            rows[k] = dict(intercept=b0, slope=b1, resid_sd=res.std(), r=np.corrcoef(x, d[k])[0, 1])
        out[ax] = pd.DataFrame(rows).T
    return out


def theta_along(axis, x, Th=None, fits=None):
    f = (fits or axis_fits(Th))[axis]
    return {k: f.loc[k, 'intercept'] + f.loc[k, 'slope'] * x for k in THETA}


def theta_vary(name, q, Th=None):
    Th = session_theta() if Th is None else Th
    th = {k: Th[k].median() for k in THETA}
    th[name] = Th[name].quantile(q)
    return th


THETA5 = ['mu_long', 'speed', 'length', 'monotonic', 'dir_bias']
LAB5 = {'mu_long': 'how often: pause between bouts (log10 s; lower = more often)', 'speed': 'how fast: mean log10 speed (rad/s)',
        'length': 'how long: mean log10 duration (s)', 'monotonic': 'how monotonic: fraction without reversal',
        'dir_bias': 'direction bias: |share in + direction - 0.5|'}


def fixed_pause(Th=None):
    Th = session_theta() if Th is None else Th
    return {k: float(Th[k].median()) for k in ('p_short', 'mu_short', 'sd_short', 'sd_long')}


def theta5(th, Th=None):
    out = fixed_pause(Th)
    out.update({k: float(th[k]) for k in THETA5})
    out['log_rate'] = np.nan
    return out


def theta5_along(axis, x, Th=None, fits=None):
    full = theta_along(axis, x, Th, fits)
    return theta5({k: full[k] for k in THETA5}, Th)


def theta5_vary(name, q, Th=None):
    Th = session_theta() if Th is None else Th
    th = {k: Th[k].median() for k in THETA5}
    th[name] = Th[name].quantile(q)
    return theta5(th, Th)

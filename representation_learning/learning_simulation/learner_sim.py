"""
A learning agent on top of the movement sampler (representation_learning/movement_simulation/; this file lives in
representation_learning/learning_simulation/, example in 2_learning_example.ipynb). Sketch for discussion, NOT calibrated: learning rates are set so that learning is visible in
a few sessions.

The movements are the sampler's (movement_sampler.py): real day-1 movements drawn from the library with the mouse's tilt
weights, played at their own duration. What changes is WHEN a movement starts and in WHICH direction, and both are
learnt. The agent knows nothing of the trial structure: no trial boundaries, no quiescence rule, no response threshold.
It only has what a mouse can perceive.

Time runs in steps of dt = 1 / FS (10 ms). At each step:

    perceived features x (all the agent sees)
        x[0]      1 (constant)
        x[1:3]    stimulus on the left / on the right (0 / 1)
        x[3:]     time since the last feedback (reward or error noise), coded by Gaussian bumps in log time

    while the wheel is still, the agent may start a movement (the "go" action)
        hazard   lam = h_base(time since the last movement ended) * exp(w_go . x)
                 h_base is the hazard of the mouse's own two-component pause distribution, so with w_go = 0 the agent
                 is exactly the open-loop sampler (same pauses, same movements)
        P(start in this step) = 1 - exp(-lam dt)
    at movement onset it picks a direction (the "dir" action)
        P(+) = sigmoid(b_dir + w_dir . x)    b_dir = the mouse's day-1 direction bias (fixed); w_dir learnt
    during a movement the agent is committed (no decisions)

    critic   V(x) = v . x                (value of the perceived situation)
    TD error delta = r + gamma V(x') - V(x)    r = 1 at reward, R_ERR at error / no-go feedback, 0 otherwise
    eligibility traces (decay exp(-dt / tau_e) per step)
        z_v   <- kappa z_v + x                         critic
        z_go  <- kappa z_go + d log P(go action) / d w_go     every step while still (onset or not)
        z_dir <- kappa z_dir + d log P(direction) / d w_dir  at each movement onset
    updates  v += a_v delta z_v ;  w_go += a_go delta z_go ;  w_dir += a_dir delta z_dir

So learning is continuous: every step has a TD error, but with sparse rewards almost all of the change happens at the
feedback events (and, once the critic has learnt, at stimulus onset). Credit for an outcome goes to every recent
action in proportion to its trace, whatever the task's hidden rules made of that action.

The task (environment) is task_sim's trainingChoiceWorld rules with the measured day-1 constants, stepped in time:
quiescence (a movement restarts the still wait) -> stimulus (random side, repeat on error) -> response = wheel
RESPONSE_RAD from its position at stimulus onset (60 s -> no-go) -> feedback -> fixed delay -> next quiescence.
"""
import sys
import pathlib
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import norm
_MS = pathlib.Path(__file__).resolve().parent.parent / 'movement_simulation'
if str(_MS) not in sys.path:
    sys.path.insert(0, str(_MS))
import movement_sampler as ms            # noqa: E402
import task_sim as tsim                  # noqa: E402

FS = ms.FS
DT = 1. / FS
CENTRES = np.array([0.3, 0.7, 1.5, 3., 6., 12.])          # s since feedback, bump centres
WIDTH = 0.35                                             # log10 units
FEATURES = ['const', 'stim L', 'stim R'] + [f'{c:g} s after fb' for c in CENTRES]
K = len(FEATURES)
EPOCH = {0: 'ITI', 1: 'quiescence', 2: 'stimulus'}


@dataclass
class Params:
    a_v: float = 2e-3
    a_go: float = 2e-3
    a_dir: float = 5e-2
    tau_e: float = 1.0           # s, eligibility trace
    tau_gamma: float = 5.0       # s, discounting
    r_err: float = 0.0
    max_gain: float = 4.0        # |w_go . x| clipped (hazard gain at most e^4)


@dataclass
class Weights:
    v: np.ndarray = field(default_factory=lambda: np.zeros(K))
    w_go: np.ndarray = field(default_factory=lambda: np.zeros(K))
    w_dir: np.ndarray = field(default_factory=lambda: np.zeros(K))

    def copy(self):
        return Weights(self.v.copy(), self.w_go.copy(), self.w_dir.copy())


def features(stim, t_fb):
    x = np.empty(K)
    x[0] = 1.
    x[1] = stim == -1
    x[2] = stim == 1
    x[3:] = np.exp(-.5 * ((np.log10(max(t_fb, DT)) - np.log10(CENTRES)) / WIDTH) ** 2)
    return x


def base_hazard(theta, t_max=180.):
    """Hazard (1/s) of the two-component log-normal pause mixture on a grid of time since the last movement ended."""
    tau = np.arange(1, int(t_max * FS) + 1) * DT
    lt = np.log10(tau)
    pk = np.array([theta['p_short'], 1 - theta['p_short']])
    mu = np.array([theta['mu_short'], theta['mu_long']]); sd = np.array([theta['sd_short'], theta['sd_long']])
    z = (lt[:, None] - mu) / sd
    f = (pk * norm.pdf(z) / sd).sum(1) / (tau * np.log(10))
    S = (pk * norm.sf(z)).sum(1)
    return np.minimum(f / np.maximum(S, 1e-12), 1e3)


def run_session(theta, W, P=Params(), minutes=45., seed=0, L=None, S=None, w_lib=None, C=None, record=True):
    """One session. W is updated in place. Returns dict(trials, moves, steps (per-step log if record), weights at each
    feedback)."""
    rng = np.random.default_rng(seed)
    if L is None or S is None:
        L, S = ms.library()
    w_lib = ms.tilt(theta, L) if w_lib is None else w_lib
    C = C or tsim.task_constants()
    qs = np.asarray(C['quiescence']); thr = C['response_rad']
    post = dict(correct=C['post_correct'], error=C['post_error'], nogo=C['post_nogo'])
    h = base_hazard(theta)
    b_dir = np.log((.5 + theta['dir_bias']) / (.5 - theta['dir_bias']))
    kappa = np.exp(-DT / P.tau_e); gamma = np.exp(-DT / P.tau_gamma)
    pool = rng.choice(len(L), 20000, p=w_lib); ip = 0
    dur_all = L.duration.to_numpy(); ldir = L.direction.to_numpy()

    n = int(minutes * 60 * FS)
    if record:
        R = {k: np.zeros(n, np.float32) for k in ('pos', 'lam', 'V', 'delta', 'p_plus', 'zdir_stim', 'zgo_stim', 'r')}
        R.update(moving=np.zeros(n, bool), epoch=np.zeros(n, np.int8), stim=np.zeros(n, np.int8))
    z_v, z_go, z_dir = np.zeros(K), np.zeros(K), np.zeros(K)
    pos = 0.; vel = None; k_mv = 0; t_still = 1.; t_fb = 30.
    epoch = 1; q = rng.choice(qs); q_timer = 0.; stim = 0; side = 1; t_stim = 0.; pos0 = 0.; prev_ok = True
    trial_start = 0.
    trials, moves, wlog = [], [], []
    x = features(stim, t_fb); V = W.v @ x

    for i in range(n):
        t = i * DT
        moving = vel is not None
        # ---- agent acts (only while still)
        if not moving:
            gain = float(np.clip(W.w_go @ x, -P.max_gain, P.max_gain))
            lam = h[min(int(t_still * FS), len(h) - 1)] * np.exp(gain)
            p_go = 1. - np.exp(-lam * DT)
            if rng.random() < p_go:
                g = x * (lam * DT * np.exp(-lam * DT) / p_go) if abs(gain) < P.max_gain else 0. * x
                z_go = kappa * z_go + g
                p_plus = 1. / (1. + np.exp(-(b_dir + W.w_dir @ x)))
                a = 1 if rng.random() < p_plus else 0
                z_dir = kappa * z_dir + (a - p_plus) * x
                j = pool[ip]; ip = (ip + 1) % len(pool)
                nm = max(int(round(dur_all[j] * FS)), 1)
                sgn = (1 if a else -1) * ldir[j]
                vel = sgn * np.interp(np.linspace(0, 1, nm), np.linspace(0, 1, S.shape[1]), S[j])
                k_mv = 0
                moves.append(dict(onset=t, duration=nm * DT, direction=1 if a else -1, epoch=EPOCH[epoch], stim=stim,
                                  p_plus=p_plus, lib_index=j))
                moving = True
            else:
                z_go = kappa * z_go + (-lam * DT * x if abs(gain) < P.max_gain else 0. * x)
                z_dir = kappa * z_dir
                p_plus = np.nan
        else:
            lam = 0.; p_plus = np.nan
            z_go = kappa * z_go; z_dir = kappa * z_dir
        # ---- wheel
        if moving:
            pos += vel[k_mv] * DT; k_mv += 1
            if k_mv >= len(vel):
                vel = None; t_still = 0.
        else:
            t_still += DT
        # ---- task
        r = 0.
        if epoch == 0:
            if t >= iti_end:
                epoch = 1; q = rng.choice(qs); q_timer = 0.; trial_start = t
        elif epoch == 1:
            q_timer = 0. if moving else q_timer + DT
            if q_timer >= q:
                epoch = 2; t_stim = t; pos0 = pos
                side = side if not prev_ok else (1 if rng.random() < .5 else -1)
                stim = side
        elif epoch == 2:
            d = pos - pos0
            nogo = t - t_stim >= tsim.RESPONSE_WINDOW
            if abs(d) >= thr or nogo:
                choice = 0 if nogo else int(np.sign(d)); ok = choice == side
                r = 1. if ok else P.r_err
                trials.append(dict(start=trial_start, stimulus=t_stim, response=t, side=side, choice=choice, correct=ok,
                                   nogo=nogo, response_time=t - t_stim, wait=t_stim - trial_start))
                prev_ok = ok; stim = 0; epoch = 0; t_fb = 0.
                iti_end = t + post['nogo' if nogo else 'correct' if ok else 'error']
        t_fb += DT
        # ---- learning: TD error on the transition x -> x'
        x2 = features(stim, t_fb)
        V2 = W.v @ x2
        delta = r + gamma * V2 - V
        z_v = kappa * z_v + x
        W.v += P.a_v * delta * z_v
        W.w_go += P.a_go * delta * z_go
        W.w_dir += P.a_dir * delta * z_dir
        if r != 0. or (epoch == 0 and t_fb < DT * 1.5):
            wlog.append(dict(t=t, **{f'v[{f}]': W.v[k] for k, f in enumerate(FEATURES)},
                             **{f'w_go[{f}]': W.w_go[k] for k, f in enumerate(FEATURES)},
                             **{f'w_dir[{f}]': W.w_dir[k] for k, f in enumerate(FEATURES)}))
        if record:
            R['pos'][i] = pos; R['lam'][i] = lam; R['V'][i] = V; R['delta'][i] = delta; R['p_plus'][i] = p_plus
            R['zdir_stim'][i] = z_dir[2] - z_dir[1]; R['zgo_stim'][i] = z_go[1] + z_go[2]; R['r'][i] = r
            R['moving'][i] = moving; R['epoch'][i] = epoch; R['stim'][i] = stim
        x = x2; V = W.v @ x

    out = dict(trials=pd.DataFrame(trials), moves=pd.DataFrame(moves), weights=pd.DataFrame(wlog))
    if record:
        out['steps'] = pd.DataFrame(R).assign(t=np.arange(n) * DT)
    return out


def hazard_gain(W, stim, t_fb):
    """Learnt multiplicative change of the movement hazard, exp(w_go . x), in a perceived situation."""
    return np.exp(np.clip([W.w_go @ features(stim, t) for t in np.atleast_1d(t_fb)], -Params.max_gain, Params.max_gain))


def p_correct_dir(W, theta, stim):
    """P(a movement started now goes toward the stimulus side), stimulus on side stim (+1 / -1)."""
    b = np.log((.5 + theta['dir_bias']) / (.5 - theta['dir_bias']))
    p_plus = 1 / (1 + np.exp(-(b + W.w_dir @ features(stim, 1.))))
    return p_plus if stim == 1 else 1 - p_plus


def learn_until(theta, P=Params(), crit=0.75, window=300, max_sessions=20, minutes=45., seed=0, L=None, S=None,
                w_lib=None, C=None):
    """Train a fresh agent session by session until the running accuracy over the last `window` trials (across session
    boundaries; no-go = error) first reaches `crit`. Returns: reached, sessions to criterion (fractional: whole sessions +
    time in the last one / session length), trials, rewards and movements up to that point, and per-session totals."""
    if L is None or S is None:
        L, S = ms.library()
    w_lib = ms.tilt(theta, L) if w_lib is None else w_lib
    C = C or tsim.task_constants()
    W = Weights(); outcomes = []; n_mv = 0; per = []
    for s in range(max_sessions):
        o = run_session(theta, W, P, minutes=minutes, seed=seed * 1000 + s, L=L, S=S, w_lib=w_lib, C=C, record=False)
        tr, mv = o['trials'], o['moves']
        per.append(dict(session=s + 1, trials=len(tr), rewards=int(tr.correct.sum()), moves=len(mv),
                        accuracy=tr.correct.mean(), response_time=tr.response_time.median()))
        n0 = len(outcomes); outcomes.extend(tr.correct.astype(float).tolist())
        if len(outcomes) >= window:
            c = np.r_[0, np.cumsum(outcomes)]
            run = (c[window:] - c[:-window]) / window            # run[j] = mean of outcomes[j : j + window]
            end = np.arange(window - 1, len(outcomes))             # last trial of each window
            hit = np.flatnonzero((run >= crit) & (end >= n0))
            if len(hit):
                g = end[hit[0]]; k = g - n0                       # global / within-session trial index
                t_hit = tr.response.iloc[k]
                return dict(reached=True, sessions=s + t_hit / (minutes * 60), trials=g + 1, rewards=int(sum(outcomes[:g + 1])),
                            moves=n_mv + int((mv.onset <= t_hit).sum()), per_session=per)
        n_mv += len(mv)
    return dict(reached=False, sessions=np.nan, trials=len(outcomes), rewards=int(sum(outcomes)), moves=n_mv, per_session=per)


SWEEP_Q = [.05, .25, .5, .75, .95]


def _sweep_one(q, scale, seed, base, name='mu_long'):
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    Th = ms.session_theta()
    med = {k: Th[k].median() for k in ms.THETA5}
    med[name] = Th[name].quantile(q)
    th = ms.theta5(med, Th)
    P = Params(a_v=base.a_v * scale, a_go=base.a_go * scale, a_dir=base.a_dir * scale, tau_e=base.tau_e,
               tau_gamma=base.tau_gamma, r_err=base.r_err)
    r = learn_until(th, P, seed=seed, max_sessions=int(20 / scale))
    per = pd.DataFrame(r.pop('per_session'))
    return dict(param=name, q=q, value=th[name], mu_long=th['mu_long'], scale=scale, seed=seed, **r,
                day1_trials=per.trials.iloc[0], day1_rewards=per.rewards.iloc[0], day1_moves=per.moves.iloc[0],
                day1_accuracy=per.accuracy.iloc[0], day1_response_time=per.response_time.iloc[0])


def mu_long_sweep(qs=SWEEP_Q, scales=(1., .5), seeds=range(24), base=Params(a_dir=8e-3, a_go=5e-3), n_jobs=16,
                  overwrite=False):
    """Everything at the cohort medians except the between-bout pause mu_long (its quantiles qs); a fresh agent per seed
    trained to criterion (learn_until). scales multiply all learning rates. Cached."""
    f = ms.OUT / 'learning_mu_long_sweep.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    jobs = [(q, sc, s) for sc in scales for q in qs for s in seeds]
    D = pd.DataFrame(Parallel(n_jobs=n_jobs, verbose=5)(delayed(_sweep_one)(q, sc, s, base) for q, sc, s in jobs))
    D.to_parquet(f)
    return D


def param_sweep(name, qs=SWEEP_Q, scales=(1.,), seeds=range(24), base=Params(a_dir=8e-3, a_go=5e-3), n_jobs=16,
                overwrite=False):
    """As mu_long_sweep for any of the five sampler parameters (ms.THETA5): that one at its quantiles qs, the others at
    the cohort medians. Cached per parameter."""
    f = ms.OUT / f'learning_{name}_sweep.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    from joblib import Parallel, delayed
    jobs = [(q, sc, s) for sc in scales for q in qs for s in seeds]
    D = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(_sweep_one)(q, sc, s, base, name) for q, sc, s in jobs))
    D.to_parquet(f)
    return D

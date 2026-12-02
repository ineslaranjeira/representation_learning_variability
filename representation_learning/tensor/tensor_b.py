"""
Movement tensor, option B: contexts the mouse can perceive from session 1 (representation_learning/tensor/).

Per training session, the time line (from the first feedback to the end of the last trial) is cut into BIN_S bins.
Each bin gets
    a STATE    0 = still (no IBL wheel movement covers it), 1..14 = the movement type covering it (K = 15 model,
               cluster 12 merged into 9, `TYPES`); bins inside an encoder-artefact movement are dropped
    a CONTEXT  stimulus on screen (stimOn -> stimOff; it stays ~1 s after a reward, ~2 s after an error; missing
               stimOff = intervals_1 - 0.5 s, exact by protocol) or not
               x time since the last feedback (TSF_EDGES) x outcome of that feedback (reward / error)
Contexts use only what the mouse can perceive whether or not it has learned the task: the stimulus, the feedback
and its outcome, and elapsed time. No experimenter-defined epochs (trial start, quiescence, response window).

Tensor: sessions (every session of every mouse, stacked) x contexts x states; entry = share of the context's time
spent in the state (each session x context sums to 1). Entries whose context has < MIN_CONTEXT_S seconds in a session
are masked.

Fit: masked non-negative CP (multiplicative updates, `ncp_masked`), checked on synthetic data in the notebook.

    python tensor_b.py      # build + cache the per-session occupancies (data/training/wheel_segmentation/tensor_B/)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'wheel_segmentation'))      # movement labels, cohort, caches
import wheel_segmentation as wseg      # noqa: E402

OUT = wseg.OUT_DIR / 'tensor_B'
BIN_S = 0.05
TSF_EDGES = (0, 1, 2, 4, np.inf)                 # seconds since the last feedback (coarse version, 3_ / 3b_)
TSF_NAMES = ['0-1 s', '1-2 s', '2-4 s', '>4 s']
# fine version (3c_): 0.25 s to 4 s, 0.5 s to 8 s, then one open bin
TSF_EDGES_FINE = tuple(np.round(np.concatenate([np.arange(0, 4, .25), np.arange(4, 8, .5), [8, np.inf]]), 2))


def tsf_names(edges):
    return [f'{a:g}-{b:g} s' if np.isfinite(b) else f'>{a:g} s' for a, b in zip(edges[:-1], edges[1:])]


def contexts(edges=TSF_EDGES):
    """Context labels in index order: outcome (reward, error) x screen (stim, blank) x time since feedback."""
    return [f'{s}|{t}|{o}' for o in ('reward', 'error') for s in ('stim', 'blank') for t in tsf_names(edges)]
MERGE = {12: 9}
TYPES = [c for c in range(15) if c not in MERGE]
STATES = ['still'] + [f'type {c}' for c in TYPES]
STATES_SIDED = ['still'] + [f'type {c} {d}' for c in TYPES for d in ('CW', 'CCW')]
MIN_CONTEXT_S = 10.0
CONTEXTS = None   # set below (needs contexts())


def session_occupancy(mouse, eid, edges=TSF_EDGES, sided=False):
    """-> seconds per (context, state): array (contexts, states). sided=True: states = still + type x direction (29),
    screen = left stimulus / right stimulus / blank (0 % contrast counts as blank: nothing visible)."""
    lab = pd.read_parquet(wseg.LABEL_DIR / f'labels_{eid}_{mouse}.pqt')
    tr = pd.read_parquet(wseg.ws._dm_path(mouse, eid) / f'trials_{eid}_{mouse}')
    fb = tr.feedback_times.to_numpy(float)
    out = tr.feedbackType.to_numpy(float)
    ok = np.isfinite(fb) & np.isfinite(out)
    fb, out = fb[ok], out[ok]
    order = np.argsort(fb); fb, out = fb[order], out[order]
    if len(fb) < 2:
        return None
    t = np.arange(fb[0], np.nanmax(tr.intervals_1), BIN_S) + BIN_S / 2
    # state
    on, off = lab.onset.to_numpy(), lab.offset.to_numpy()
    o2 = np.argsort(on)
    on, off = on[o2], off[o2]
    typ = lab.c15.replace(MERGE).to_numpy()[o2]
    art = lab.artefact.to_numpy()[o2]
    j = np.searchsorted(on, t, side='right') - 1
    inside = (j >= 0) & (t < off[np.clip(j, 0, None)])
    state = np.zeros(len(t), int)
    tix = {c: i + 1 for i, c in enumerate(TYPES)}
    jj = j[inside]
    state[inside] = [tix.get(c, -1) for c in typ[jj]]
    if sided:                                  # still 0; type i (1..14) x direction -> 1 + 2 (i - 1) + CCW
        ccw = (lab.direction.to_numpy()[o2][jj] > 0).astype(int)
        st = state[inside]
        state[inside] = np.where(st > 0, 1 + 2 * (st - 1) + ccw, st)
    drop = np.zeros(len(t), bool)
    drop[inside] = art[jj] | (typ[jj] < 0)
    # context
    i = np.searchsorted(fb, t, side='right') - 1
    tsf = np.digitize(t - fb[i], np.asarray(edges[1:-1], float))
    nt = len(edges) - 1
    stim_on = wseg.wmc.stim_times(tr).to_numpy(float)
    # stimOff (stimulus leaves the screen) is missing or mostly NaN in 105 / 1923 sessions (mostly mrsicflogel and
    # angelakilab extractions). The trial ends exactly 0.5 s after it (intervals_1 - stimOff = 0.500 s, no spread,
    # wherever both exist), so stimOff = intervals_1 - 0.5 s; feedback + 1 s / + 2 s only if intervals_1 is missing too
    fallback = tr.intervals_1.to_numpy(float) - 0.5
    fallback = np.where(np.isfinite(fallback), fallback,
                        tr.feedback_times.to_numpy(float) + np.where(tr.feedbackType.to_numpy(float) > 0, 1.0, 2.0))
    stim_off = tr['stimOff_times'].to_numpy(float) if 'stimOff_times' in tr else np.full(len(tr), np.nan)
    stim_off = np.where(np.isfinite(stim_off), stim_off, fallback)
    so = np.argsort(stim_on)
    stim_on, stim_off = stim_on[so], stim_off[so]
    cl = tr.contrastLeft.fillna(0).to_numpy(float)[so]; cr = tr.contrastRight.fillna(0).to_numpy(float)[so]
    side = np.where(cl > 0, 0, np.where(cr > 0, 1, 2))          # 0 left, 1 right, 2 nothing visible (0 %)
    k = np.searchsorted(stim_on, t, side='right') - 1
    vis = (k >= 0) & (t < np.where(np.isfinite(stim_off), stim_off, -np.inf)[np.clip(k, 0, None)])
    if sided:
        screen = np.where(vis, side[np.clip(k, 0, None)], 2)
        ctx = np.where(out[i] > 0, 0, 1) * 3 * nt + screen * nt + tsf
        M = np.zeros((6 * nt, len(STATES_SIDED)))
    else:
        ctx = np.where(out[i] > 0, 0, 1) * 2 * nt + np.where(vis, 0, 1) * nt + tsf
        M = np.zeros((4 * nt, len(STATES)))
    keep = ~drop & (state >= 0)
    np.add.at(M, (ctx[keep], state[keep]), BIN_S)
    return M


def build(c=None, n_jobs=12, overwrite=False, edges=TSF_EDGES, tag='', sided=False):
    """Per-session occupancy seconds, cached: occupancy<tag>.npy (sessions, contexts, states) + sessions<tag>.pqt."""
    f_x, f_s = OUT / f'occupancy{tag}.npy', OUT / f'sessions{tag}.pqt'
    if f_x.exists() and f_s.exists() and not overwrite:
        return np.load(f_x), pd.read_parquet(f_s)
    from joblib import Parallel, delayed
    c = wseg.cohort() if c is None else c
    res = Parallel(n_jobs=n_jobs)(delayed(session_occupancy)(m, e, edges, sided) for m, e in zip(c.mouse, c.eid))
    keep = [r is not None for r in res]
    X = np.stack([r for r in res if r is not None])
    S = c[keep].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(f_x, X)
    S.to_parquet(f_s)
    return X, S


def shares(X, min_s=MIN_CONTEXT_S):
    """Seconds -> (share tensor, mask): share of each context's time per state; contexts with < min_s s masked."""
    tot = X.sum(2, keepdims=True)
    T = np.divide(X, tot, out=np.zeros_like(X), where=tot > 0)
    W = np.broadcast_to(tot >= min_s, X.shape).astype(float)
    return T, W


# ------------------------------------------------------------------------------------------------
# Masked non-negative CP
# ------------------------------------------------------------------------------------------------
def _khatri_rao(B, C):
    return (B[:, None, :] * C[None, :, :]).reshape(-1, B.shape[1])


def reconstruct(F):
    A, B, C = F
    return np.einsum('ir,jr,kr->ijk', A, B, C)


def ncp_masked(X, W, rank, n_iter=500, tol=1e-6, seed=0, init=None):
    """Non-negative CP of a 3-way tensor X with weights / mask W (1 = observed, 0 = missing), by weighted
    multiplicative updates (Lee & Seung, with the mask). Returns factors [A, B, C] normalised so that B and C have
    unit-norm columns (scale in A), and the per-iteration loss sum(W * (X - Xhat)^2) / sum(W * X^2)."""
    rng = np.random.default_rng(seed)
    I, J, K = X.shape
    F = init or [rng.random((n, rank)) + .1 for n in (I, J, K)]
    WX = W * X
    eps = 1e-12
    norm = (WX * X).sum()
    loss = []
    for it in range(n_iter):
        for m in range(3):
            A, B, C = F
            Xh = reconstruct(F)
            WXh = W * Xh
            if m == 0:
                num = np.einsum('ijk,jr,kr->ir', WX, B, C); den = np.einsum('ijk,jr,kr->ir', WXh, B, C)
            elif m == 1:
                num = np.einsum('ijk,ir,kr->jr', WX, A, C); den = np.einsum('ijk,ir,kr->jr', WXh, A, C)
            else:
                num = np.einsum('ijk,ir,jr->kr', WX, A, B); den = np.einsum('ijk,ir,jr->kr', WXh, A, B)
            F[m] = F[m] * num / (den + eps)
        loss.append(float((W * (X - reconstruct(F)) ** 2).sum() / norm))
        if it > 10 and abs(loss[-2] - loss[-1]) < tol * loss[-1]:
            break
    A, B, C = F
    nb, nc = np.linalg.norm(B, axis=0) + eps, np.linalg.norm(C, axis=0) + eps
    F = [A * nb * nc, B / nb, C / nc]
    o = np.argsort(-np.linalg.norm(F[0], axis=0))
    return [f[:, o] for f in F], np.array(loss)


def similarity(F1, F2):
    """Williams et al. 2018-style factor match score: mean over components (best matching, Hungarian) of the
    product of cosine similarities across the three modes (1 = identical up to permutation and scale)."""
    from scipy.optimize import linear_sum_assignment
    r = F1[0].shape[1]
    S = np.ones((r, r))
    for a, b in zip(F1, F2):
        an = a / (np.linalg.norm(a, axis=0) + 1e-12)
        bn = b / (np.linalg.norm(b, axis=0) + 1e-12)
        S *= an.T @ bn
    i, j = linear_sum_assignment(-S)
    return float(S[i, j].mean())


if __name__ == '__main__':
    X, S = build(overwrite='--overwrite' in sys.argv)
    T, W = shares(X)
    print(f'{X.shape[0]} sessions x {X.shape[1]} contexts x {X.shape[2]} states; '
          f'{(W[:, :, 0] == 0).mean():.1%} of session x context entries masked (< {MIN_CONTEXT_S} s)')
    print(pd.DataFrame({'median s / session': np.median(X.sum(2), 0), 'masked': (W[:, :, 0] == 0).mean(0)},
                       index=CONTEXTS).round(2).to_string())


def scale_states(T, W, q=99):
    """Option 1 (as Bedbrook et al. 2025 scale syllable usage): divide each state by its q-th percentile over all
    observed session x context entries, so every state spans a comparable range and stillness (60-80 % of the time)
    no longer dominates the squared error. Returns the scaled tensor and the per-state scale (to convert back)."""
    obs = W[:, :, 0] > 0
    scale = np.array([np.percentile(T[:, :, s][obs], q) for s in range(T.shape[2])])
    scale = np.where(scale > 0, scale, 1.0)
    return T / scale[None, None, :], scale


CONTEXTS = contexts(TSF_EDGES)


def weights(X, min_s=0.5):
    """Duration weights instead of a hard cutoff: each session x context cell weighs its seconds (normalised to mean 1
    over cells with time); cells with < min_s seconds get 0 (their share is undefined or pure noise)."""
    tot = X.sum(2)
    w = np.where(tot >= min_s, tot, 0.0)
    w = w / w[w > 0].mean()
    return np.broadcast_to(w[:, :, None], X.shape).copy()


def scale_states_mean(T, W):
    """Rescale each state by its duration-weighted mean share (less sensitive to noisy extremes than a percentile)."""
    w = W[:, :, 0]
    scale = np.array([(T[:, :, s] * w).sum() / w.sum() for s in range(T.shape[2])])
    scale = np.where(scale > 0, scale, 1.0)
    return T / scale[None, None, :], scale


def contexts_sided(edges=TSF_EDGES):
    """Context labels of the sided tensor, in index order: outcome x screen (left, right, blank) x time since feedback."""
    return [f'{s}|{t}|{o}' for o in ('reward', 'error') for s in ('stim left', 'stim right', 'blank') for t in tsf_names(edges)]

"""
Pan dataset: per-mouse dopamine features from the first training session(s) (2_day1_features.ipynb).

    event_kernels(eid, subject)   encoding model in the paper's style (pan_day0): 16 raised cosines over 1 s (50 bins)
                       per event, Bayesian ridge, fitted on the event windows only (the ITI is left out, as the paper
                       truncates to behavioural events). Events: stimulus onset (go cue) contra / ipsi (all contrasts),
                       first movement by choice side contra / ipsi (window starts 0.2 s before the movement), feedback
                       reward / error. Summary per kernel: L2 norm and signed mean over the window
    spontaneous_coupling(eid, subject, kind)   dopamine around wheel-movement onsets that are not part of the task:
                       movements detected by the BWM pipeline (da_behaviour.movements, fixed 8-count detector), starting
                       >= 1 s after feedback and before the next trial start (ITI), after >= 0.5 s without movement.
                       Response = mean z 0-0.5 s minus mean z -0.5-0 s, per region, MINUS the same measure at
                       pseudo-onsets (each movement's delay since its feedback re-applied to a random other trial's
                       feedback, kept if it falls in that trial's ITI): the slow decay of the reward / error response
                       through the ITI would otherwise look like a movement response. kind='day0B': the pre-exposure
                       session with a free wheel and no reward; movements outside every grating period (1 s before stimulus onset to 2 s after feedback, grating_free)
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import panvazquez as pv          # noqa: E402
import pan_day0 as p0            # noqa: E402

REG = ['DMS', 'DLS', 'NAcc']
PRE_ACT = 10                     # bins (0.2 s) of the movement kernel before the movement


def _events(tr, subject, region, split_feedback=False):
    cs = pv.contra_side(subject, region)
    cL, cR = tr.contrastLeft.fillna(0).to_numpy(), tr.contrastRight.fillna(0).to_numpy()
    con = (cL > 0) if cs == 'left' else (cR > 0)
    ch = tr.choice.to_numpy()                       # +1 reports LEFT, -1 RIGHT
    choice_contra = (ch == 1) if cs == 'left' else (ch == -1)
    ok = tr.feedbackType.to_numpy() > 0
    st, fm, fb = tr.goCue_times.to_numpy(), tr.firstMovement_times.to_numpy(), tr.feedback_times.to_numpy()
    ev = {'stim_contra': (st[con], 0), 'stim_ipsi': (st[~con], 0),
          'act_contra': (fm[choice_contra & (ch != 0)], PRE_ACT), 'act_ipsi': (fm[~choice_contra & (ch != 0)], PRE_ACT)}
    if split_feedback:                               # feedback kernels by the side of the choice relative to the fibre
        go = ch != 0
        ev.update({'reward_contra': (fb[ok & choice_contra & go], 0), 'reward_ipsi': (fb[ok & ~choice_contra & go], 0),
                   'error_contra': (fb[~ok & choice_contra & go], 0), 'error_ipsi': (fb[~ok & ~choice_contra & go], 0)})
    else:
        ev.update({'reward': (fb[ok], 0), 'error': (fb[~ok], 0)})
    return ev


def event_kernels(eid, subject, split_feedback=False):
    from sklearn.linear_model import BayesianRidge
    sig = p0.signal_paper(eid, day0=False)
    tr = pd.read_parquet(pv.DATA / 'alf' / eid / '_ibl_trials.table.pqt')
    t = sig.times.to_numpy(); n = len(t)
    B = p0.cosine_basis()
    out = {}
    for reg in REG:
        ev = _events(tr, subject, reg, split_feedback)
        cols, rows = [], []
        for name, (times, pre) in ev.items():
            times = times[np.isfinite(times)]
            idx = np.searchsorted(t, times) - pre
            idx = idx[(idx >= 0) & (idx < n)]
            F = np.zeros((n, p0.WINDOW))
            for lag in range(p0.WINDOW):
                i = idx + lag
                F[i[i < n], lag] = 1.
            cols.append(F @ B)
            rows.append(np.concatenate([np.arange(i, min(i + p0.WINDOW, n)) for i in idx]) if len(idx) else np.array([], int))
        X = np.hstack(cols); rows = np.unique(np.concatenate(rows))
        y = sig[reg].to_numpy()
        m = BayesianRidge().fit(X[rows], y[rows])
        K = m.coef_.reshape(len(ev), p0.NFUNC) @ B.T
        out[reg] = {name: dict(norm=float(np.linalg.norm(K[k])), mean=float(K[k].mean()), kernel=K[k]) for k, name in enumerate(ev)}
        out[reg]['r2'] = float(m.score(X[rows], y[rows]))
    return out


def grating_free(onsets, tr, before=1., after=2.):
    """True for onsets outside every period in which a grating can be on screen in pre-exposure session B, where the
    free wheel moves the grating: from 1 s before stimulus onset to 2 s after feedback (the grating stays up through
    the feedback period); trials without feedback count until stimulus + 60 s."""
    st = tr.stimOn_times.fillna(tr.goCue_times).to_numpy() if 'stimOn_times' in tr else tr.goCue_times.to_numpy()
    st = np.where(np.isfinite(st) & (np.abs(st - tr.goCue_times.to_numpy()) < .5), st, tr.goCue_times.to_numpy())
    fb = tr.feedback_times.to_numpy()
    end = np.where(np.isfinite(fb), fb, st + 60.) + after
    a, b = st - before, end
    keep = np.isfinite(a)
    a, b = a[keep], b[keep]
    on = np.asarray(onsets)
    inside = ((on[:, None] >= a[None]) & (on[:, None] <= b[None])).any(axis=1)
    return ~inside


def spontaneous_coupling(eid, subject, kind='iti', still=.5, after_fb=1.):
    import da_behaviour as db
    a = pv.DATA / 'alf' / eid
    tr = pd.read_parquet(a / '_ibl_trials.table.pqt')
    w = dict(timestamps=np.load(a / '_ibl_wheel.timestamps.npy'), position=np.load(a / '_ibl_wheel.position.npy'))
    M = db.movements(eid, subject, wheel=w, trials=tr)
    if not len(M):
        return None
    M = M[~M.artefact].sort_values('onset').reset_index(drop=True)
    gap_before = M.onset.to_numpy() - np.r_[-np.inf, M.offset.to_numpy()[:-1]]
    on = M.onset.to_numpy()
    if kind == 'iti':
        fb, nxt = tr.feedback_times.to_numpy(), np.r_[tr.intervals_0.to_numpy()[1:], np.inf]
        k = np.searchsorted(fb, on) - 1
        ok = (k >= 0) & (gap_before >= still)
        ok[ok] &= (on[ok] >= fb[k[ok]] + after_fb) & (on[ok] < nxt[k[ok]])
    else:                                            # day-0 B: free wheel, no reward
        ok = (gap_before >= still) & grating_free(on, tr)       # no grating on screen (the wheel moves it in B)
    pseudo = np.array([])
    if kind == 'iti':
        rng = np.random.default_rng(0)
        delay = on[ok] - fb[k[ok]]
        cand = []
        for dl in np.repeat(delay, 5):
            j = rng.integers(0, len(fb))
            x = fb[j] + dl
            if np.isfinite(x) and x < nxt[j]:
                cand.append(x)
        pseudo = np.array(cand)
    sig = p0.signal_paper(eid, day0=(kind != 'iti'))
    res = dict(eid=eid, subject=subject, kind=kind, n_moves=int(ok.sum()),
               moves_per_min=len(M) / ((M.offset.max() - M.onset.min()) / 60))
    for reg in REG:
        g, P = pv.peri_event(sig, reg, on[ok], pre=.5, post=1.)
        P = np.clip(P, -10, 10)
        r = np.nanmean(P[:, (g >= 0) & (g <= .5)], 1) - np.nanmean(P[:, (g >= -.5) & (g < 0)], 1)
        tr_real = np.nanmean(P - np.nanmean(P[:, (g >= -.5) & (g < 0)], 1)[:, None], 0)
        if len(pseudo):
            _, Q = pv.peri_event(sig, reg, pseudo, pre=.5, post=1.); Q = np.clip(Q, -10, 10)
            rq = np.nanmean(Q[:, (g >= 0) & (g <= .5)], 1) - np.nanmean(Q[:, (g >= -.5) & (g < 0)], 1)
            res[f'{reg}_raw'] = float(np.nanmean(r)); res[f'{reg}_pseudo'] = float(np.nanmean(rq))
            r_m = float(np.nanmean(r) - np.nanmean(rq))
            tr_real = tr_real - np.nanmean(Q - np.nanmean(Q[:, (g >= -.5) & (g < 0)], 1)[:, None], 0)
        else:
            r_m = float(np.nanmean(r))
        res[f'{reg}_coupling'] = r_m; res[f'{reg}_trace'] = tr_real
    return res

"""Cohort tables from the dynamic GLM-HMM fits of all learning-cohort mice (run_fits.py --stage all; settings run_fits.CHOSEN).

Because state labels can change meaning between sessions, states are described per session in a label-free way:
'hi' = the state with the larger stimulus weight in that session, 'lo' = the other one (K = 2 only).
"""
import numpy as np
import pandas as pd

import dglmhmm_adapter as da
import run_fits as rf
import plots as pl

CACHE = da.OUT / 'cohort_sessions_K2_cv.pqt'
W_NAMES = ['bias', 'stim', 'prev_choice', 'prev_correct']


def _settings():
    c = dict(rf.CHOSEN); c.pop('K')
    return c


def mouse_sessions(mouse):
    """One row per fitted session: day (training day), per-state weights / occupancy / P(stay) / behaviour (hi, lo),
    session accuracy and median RT, and whether the state labels swapped relative to the previous session."""
    r, T = da.fit_mouse(mouse, K=2, **_settings())
    W, P = r['dynamic_W'], r['dynamic_P']
    sw = np.r_[False, pl.label_swaps(W)]
    T = T.assign(correct=(T.choice == T.correctSide).astype(float),
                 easy=(T[['contrastLeft', 'contrastRight']].max(1) >= .5),
                 hard=(T[['contrastLeft', 'contrastRight']].max(1) <= .125))
    rows = []
    for s, g in T.groupby('sess_idx'):
        hi = int(np.argmax(W[s, :, 1])); order = {'hi': hi, 'lo': 1 - hi}
        row = dict(mouse=mouse, sess_idx=s, day=int(g.session.iloc[0]), n_trials=len(g), swap=bool(sw[s]),
                   acc_easy=g.correct[g.easy].mean(), rt_median=g.RT.median())
        post = g[['p_state0', 'p_state1']].to_numpy()
        z = post.argmax(1)
        row['switches_per100'] = 100 * np.mean(z[1:] != z[:-1]) if len(z) > 1 else np.nan   # empirical, from the posterior
        for lab, k in order.items():
            for d, n in enumerate(W_NAMES):
                row[f'{n}_{lab}'] = W[s, k, d]
            row[f'occ_{lab}'] = post[:, k].mean()
            row[f'stay_{lab}'] = P[s, k, k]
            m = post[:, k] > .5
            row[f'n_{lab}'] = int(m.sum())
            row[f'acc_easy_{lab}'] = g.correct[m & g.easy.to_numpy()].mean() if (m & g.easy.to_numpy()).sum() >= 10 else np.nan
            row[f'rt_{lab}'] = g.RT[m].median() if m.sum() >= 10 else np.nan
            row[f'pright_{lab}'] = g.choice[m].mean() if m.sum() >= 10 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def cohort_sessions(overwrite=False):
    """All mice with a fit (speed_groups().dropna()), with speed group and milestone days (c25, trained) attached."""
    if CACHE.exists() and not overwrite:
        S = pd.read_parquet(CACHE)
    else:
        mice = [str(m) for m in da.ms.speed_groups().dropna().index]
        S = pd.concat([mouse_sessions(m) for m in mice if (da.OUT / f'{m}_K2{rf.CHOSEN["tag"]}.npz').exists()], ignore_index=True)
        S.to_parquet(CACHE)
    sg = da.ms.speed_groups(); M = da.ms.learning_overview_milestones().milestone_days()
    S['speed'] = S.mouse.map(sg)
    S['c25'] = S.mouse.map(M.c25); S['trained'] = S.mouse.map(M.trained)
    S['day_from_c25'] = S.day - S.c25
    S['session_n'] = S.groupby('mouse').cumcount() + 1               # 1 = first fitted session
    S['stim_gap'] = S.stim_hi - S.stim_lo
    S['bias_gap'] = (S.bias_hi - S.bias_lo).abs()
    ok = (S.rt_lo > .05) & (S.rt_hi > .05)
    S['rt_ratio'] = (S.rt_lo / S.rt_hi).where(ok)                     # > 1: low-stimulus state slower
    S['acc_gap'] = S.acc_easy_hi - S.acc_easy_lo
    S['stay_min'] = S[['stay_hi', 'stay_lo']].min(1)
    S['model_switch_per100'] = 100 * (S.occ_hi * (1 - S.stay_hi) + S.occ_lo * (1 - S.stay_lo))   # implied by the transition matrix
    big = S.filter(regex='^(bias|stim|prev_choice|prev_correct)_(hi|lo)$').abs().max(1) > 15
    S['collapsed'] = S.mouse.map(big.groupby(S.mouse).mean() > .5)   # one state took absurd, constant weights: effectively K = 1
    return S

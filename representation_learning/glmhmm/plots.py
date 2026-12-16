"""Plot helpers for the dynamic GLM-HMM fits (dglmhmm_adapter.fit_mouse results). Notebooks call these per mouse."""
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REG = ['bias', 'stimulus', 'previous choice', 'previous correct side']
SCOL = ['#0d0887', '#cc4778', '#f0a020']


def tanh_c(c):
    return np.tanh(5 * c) / np.tanh(5)


def label_swaps(W):
    """W: sessions x K x D. For each consecutive pair of sessions, True if another assignment of states matches the previous
    session's weights better than keeping the labels (sum of Euclidean distances over states)."""
    S, K, _ = W.shape
    out = []
    for s in range(1, S):
        cost = {p: sum(np.linalg.norm(W[s, p[k]] - W[s - 1, k]) for k in range(K)) for p in itertools.permutations(range(K))}
        out.append(min(cost, key=cost.get) != tuple(range(K)))
    return np.array(out)


def marks(a, c25, trained):
    if np.isfinite(c25): a.axvline(c25, color='k', lw=.8)
    if np.isfinite(trained): a.axvline(trained, color='k', ls='--', lw=.8)


def overview(r, T, title, c25=np.nan, trained=np.nan, save=None):
    """Row 1: weights of each state per session (4 regressors). Row 2: fraction of trials per state, easy accuracy, median RT."""
    K = int(r['K']); W = r['dynamic_W']; x = np.arange(1, W.shape[0] + 1)
    fig = plt.figure(figsize=(16, 6.2)); gsp = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    for d in range(4):
        a = fig.add_subplot(gsp[0, d])
        for k in range(K): a.plot(x, W[:, k, d], '-o', ms=2.5, color=SCOL[k], label=f'state {k + 1}')
        a.axhline(0, color='0.75', lw=.6); marks(a, c25, trained); a.set_title(REG[d], fontsize=10)
        sw = label_swaps(W)
        for s in np.flatnonzero(sw): a.axvspan(s + 1.5 - .5, s + 1.5 + .5, color='#fde0dd', zorder=0)
    a.legend(frameon=False, fontsize=8)
    T = T.copy(); T['state'] = T[[f'p_state{k}' for k in range(K)]].to_numpy().argmax(1)
    occ = T.groupby('sess_idx').state.value_counts(normalize=True).unstack().reindex(columns=range(K)).fillna(0)
    a = fig.add_subplot(gsp[1, :2]); a.stackplot(occ.index + 1, occ.T.to_numpy(), colors=SCOL[:K], lw=0)
    a.set_ylabel('fraction of trials'); a.set_xlabel('session'); marks(a, c25, trained); a.set_xlim(.5, len(occ) + .5)
    easy = T[(T.contrastLeft >= .5) | (T.contrastRight >= .5)]
    acc = easy.groupby('sess_idx').apply(lambda d: (d.choice == d.correctSide).mean(), include_groups=False)
    a = fig.add_subplot(gsp[1, 2:]); a.plot(acc.index + 1, acc, 'k-o', ms=3); a.set_ylim(0, 1); a.set_ylabel('easy accuracy'); a.set_xlabel('session')
    b = a.twinx(); rt = T.groupby('sess_idx').RT.median(); b.plot(rt.index + 1, rt, '--', color='#c49c6b'); b.set_yscale('log'); b.set_ylabel('median RT (s)', color='#a0784a')
    marks(a, c25, trained)
    fig.suptitle(title + '   (pink bands: sessions whose best label assignment differs from the previous session)', fontsize=11)
    plt.tight_layout()
    if save: save()
    plt.show()


def first_sessions(r, T, sessions, title, save=None):
    """Per session: state posterior over trials, psychometric (posterior-weighted dots + state GLM), chronometric curves."""
    K = int(r['K'])
    sc = np.round(T.contrastRight - T.contrastLeft, 4)
    sd = np.std(tanh_c(T.contrastRight) - tanh_c(T.contrastLeft))
    cc = np.linspace(-1, 1, 101); xc = (tanh_c(np.clip(cc, 0, None)) - tanh_c(np.clip(-cc, 0, None))) / sd
    lrt = np.log10(T.RT.where(T.RT > 0))
    sessions = [s for s in sessions if s <= r['dynamic_W'].shape[0]]
    fig, axs = plt.subplots(3, len(sessions), figsize=(2.7 * len(sessions), 8), sharey='row', squeeze=False)
    for j, s_ in enumerate(sessions):
        m = (T.sess_idx == s_ - 1).to_numpy(); Ts = T[m]
        axs[0, j].stackplot(np.arange(1, m.sum() + 1), Ts[[f'p_state{k}' for k in range(K)]].to_numpy().T, colors=SCOL[:K], lw=0)
        axs[0, j].set_xlim(1, m.sum()); axs[0, j].set_ylim(0, 1); axs[0, j].set_xlabel('trial'); axs[0, j].set_title(f'session {s_} (n = {m.sum()})', fontsize=9.5)
        for k in range(K):
            w = r['dynamic_W'][s_ - 1, k]
            g = pd.DataFrame({'c': sc[m], 'y': Ts.choice, 'p': Ts[f'p_state{k}'], 'lrt': lrt[m]})
            G = g.groupby('c')
            pr = G.apply(lambda d: np.average(d.y, weights=d.p) if d.p.sum() > 0 else np.nan, include_groups=False)
            rt = G.apply(lambda d: np.average(d.lrt[np.isfinite(d.lrt)], weights=d.p[np.isfinite(d.lrt)]) if d.p[np.isfinite(d.lrt)].sum() > 0 else np.nan, include_groups=False)
            axs[1, j].plot(cc, 1 / (1 + np.exp(-(w[0] + w[1] * xc))), color=SCOL[k], lw=1.6)
            axs[1, j].scatter(pr.index, pr, s=8 + 2 * G.p.sum(), color=SCOL[k], alpha=.8, edgecolor='w', lw=.5, label=f'{k + 1}: {Ts[f"p_state{k}"].mean():.0%}')
            axs[2, j].plot(rt.index, 10 ** rt, '-o', color=SCOL[k], ms=3.5, lw=1.4)
        axs[1, j].axhline(.5, color='0.8', lw=.6); axs[1, j].legend(frameon=False, fontsize=7, loc='upper left')
        axs[2, j].set_yscale('log')
        for a in axs[1:, j]: a.axvline(0, color='0.8', lw=.6); a.set_xlabel('signed contrast')
    axs[0, 0].set_ylabel('P(state)'); axs[1, 0].set_ylabel('P(choose right)'); axs[1, 0].set_ylim(-.02, 1.02); axs[2, 0].set_ylabel('RT (s)')
    fig.suptitle(title, fontsize=11); plt.tight_layout()
    if save: save()
    plt.show()

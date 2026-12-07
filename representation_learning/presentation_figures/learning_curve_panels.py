"""
Presentation versions of the learning-curve panels of learning_overview/1_cohort_and_learning_curves.ipynb.

Same data, groups and averaging as that notebook (cohort.py + learning_curves.day_table()); only the styling is
made for slides (larger fonts, short labels, one-row legend). Figures are made in the notebooks of the
sub-folders (one per occasion); this module only holds the shared pieces.

    load()                M (mice, with speed_group), D (mouse x training date, with speed_group)
    curve_by_day(ax, ...) mean across mice per training day, 95 % CI band
    curve_warped(ax, ...) time-warped: per mouse mean within each bin, then mean across mice, 95 % CI
    first_session_bins()  the six metrics within the FIRST training session, per mouse x block of trials
    curve_in_session(ax, ...) those blocks: mean across mice, 95 % CI band
    METRICS               the six default panels, with slide labels
"""
import sys
import pathlib
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import t as _t

HERE = pathlib.Path(__file__).resolve().parent
for _p in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview', HERE.parent / 'timings',
           HERE.parent / 'perseveration_and_bias' / 'luck'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import cohort as co               # noqa: E402
import learning_curves as lc      # noqa: E402

QS = ['Q1', 'Q2', 'Q3', 'Q4']
GROUPS = QS + ['nonlearner']
# same colours as learning_overview/1: plasma, yellow-orange = fastest .. indigo = slowest; non-learners grey
COL = {q: mpl.colormaps['plasma'](v) for q, v in zip(QS, (.82, .6, .38, .12))}
COL['nonlearner'] = '#6e6e6e'

# metric -> (panel title, y label). RT and elongation length are averaged on log10 (geometric mean across mice).
METRICS = {
    'perf_easy':     ('Performance on easy trials', 'fraction correct (contrast ≥ 50 %)'),
    'n_trials':      ('Trials per session', 'trials'),
    'rt_median':     ('Reaction time', 'median RT (s)'),
    'choice_bias':   ('Choice bias', '|P(choose R) − P(R correct)|'),
    'frac_extended': ('Elongated trials', 'fraction of trials (> 0.2 s)'),
    'elong_ext':     ('Elongation length', 'median of elongated trials (s)'),
}
LOGVARS = ('rt_median', 'elong_ext')
LOG_TICKS = {'rt_median': (0.2, 0.3, 0.5, 1, 2, 3, 5, 10), 'elong_ext': (0.5, 0.8, 1, 1.2, 1.5, 2, 3, 5)}

SLIDE_RC = {'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.size': 14,
            'axes.titlesize': 15, 'axes.titleweight': 'bold', 'axes.labelsize': 13, 'xtick.labelsize': 12,
            'ytick.labelsize': 12, 'legend.fontsize': 13, 'axes.spines.top': False, 'axes.spines.right': False,
            'axes.linewidth': 1.0, 'lines.linewidth': 2.2, 'svg.fonttype': 'none'}


def load():
    """Mice and day table with speed groups, exactly as learning_overview/1 (cell 1): quartiles of days to trained
    among the learners (Q1 = fastest) + non-learners; mice with an incomplete learning curve (not naive at the first
    recorded session) left out."""
    M = co.mouse_table()
    D = lc.day_table()
    L = M[(M.group == 'learner') & ~M.flag_incomplete_curve]
    M['speed_group'] = pd.qcut(L.days_to_trained.rank(method='first'), 4, labels=QS).astype(str).reindex(M.index)
    M.loc[(M.group == 'nonlearner') & ~M.flag_incomplete_curve, 'speed_group'] = 'nonlearner'
    D['speed_group'] = D.subject.map(M.speed_group)
    return M, D


def group_labels(M):
    """Short legend labels with the days-to-trained range and n per group."""
    rng = M[M.speed_group.isin(QS)].groupby('speed_group').days_to_trained.agg(['min', 'max']).astype(int)
    name = {'Q1': 'Q1 fastest', 'Q2': 'Q2', 'Q3': 'Q3', 'Q4': 'Q4 slowest'}
    lab = {q: f'{name[q]} ({rng.loc[q, "min"]}–{rng.loc[q, "max"]} d, n = {(M.speed_group == q).sum()})' for q in QS}
    lab['nonlearner'] = f'non-learners (≥ 40 d, n = {(M.speed_group == "nonlearner").sum()})'
    return lab


def ci95(v):
    """Half-width of the t-based 95 % CI of the mean across mice."""
    v = v.dropna()
    n = len(v)
    return _t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan


def _summary(per_mouse, key, y, logy):
    s = per_mouse.groupby(key)[y].agg(['mean', ci95, 'count'])
    s.columns = ['mean', 'ci', 'count']
    lo, hi = s['mean'] - s['ci'], s['mean'] + s['ci']
    if logy:
        s['mean'], lo, hi = 10 ** s['mean'], 10 ** lo, 10 ** hi
    return s.assign(lo=lo, hi=hi)


def _finish(ax, y, labels=None):
    title, ylab = (labels or METRICS)[y]
    ax.set_title(title, loc='left')
    ax.set_ylabel(ylab)
    if y in LOGVARS:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(LOG_TICKS[y]))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.grid(axis='y', color='0.9', lw=.8)
    ax.set_axisbelow(True)


def curve_by_day(ax, D, y, groups=GROUPS, x='day', xlim=(1, 60), min_mice=10, labels=None):
    """Mean across mice per training day (line) and 95 % CI (band); days with < min_mice mice of a group not drawn."""
    logy = y in LOGVARS
    for g in groups:
        d = D[(D.speed_group == g) & D[x].between(*xlim)].dropna(subset=[y])
        if logy:
            d = d.assign(**{y: np.log10(d[y])})
        s = _summary(d, x, y, logy)
        s = s[s['count'] >= min_mice]
        ax.fill_between(s.index, s.lo, s.hi, color=COL[g], alpha=.25, lw=0)
        ax.plot(s.index, s['mean'], color=COL[g])
    ax.set_xlabel('training day' if x == 'day' else 'days relative to trained day')
    ax.set_xlim(*xlim)
    _finish(ax, y, labels)


def curve_warped(ax, D, y, groups=GROUPS, n_bins=5, min_mice=10, labels=None):
    """Time-warped curve. Each mouse's training runs 0 (day 1) -> 1 (trained day; non-learners: last training day);
    the axis is cut into n_bins equal bins, each mouse's daily values are AVERAGED within a bin (one number per mouse
    per bin), then mean (dots + line) and 95 % CI across mice (shaded band, as in curve_by_day)."""
    logy = y in LOGVARS
    d = D.assign(bin=lc.warp_bins(D, n_bins)).dropna(subset=['bin', y])
    if logy:
        d = d.assign(**{y: np.log10(d[y])})
    per_mouse = d.groupby(['speed_group', 'subject', 'bin'])[y].mean().reset_index()
    for g in groups:
        s = _summary(per_mouse[per_mouse.speed_group == g], 'bin', y, logy)
        s = s[s['count'] >= min_mice]
        xx = s.index + 1
        ax.fill_between(xx, s.lo, s.hi, color=COL[g], alpha=.2, lw=0)
        ax.plot(xx, s['mean'], color=COL[g], marker='o', ms=6)
    ax.set_xticks(range(1, n_bins + 1))
    ax.set_xticklabels([f'T{i}' for i in range(1, n_bins + 1)])
    ax.set_xlim(.5, n_bins + .5)
    ax.set_xlabel('stage of training (time-warped)')
    _finish(ax, y, labels)


# within-session versions of METRICS: 'n_trials' becomes the share of mice still working at that point
SESSION_METRICS = dict(METRICS, n_trials=('Mice still in the session', 'fraction of mice'))


def first_session_bins(M, block=50, max_trial=600):
    """The six metrics within each mouse's FIRST training session, in blocks of `block` trials (trial 1-50, 51-100,
    ...). Trial-level data from the existing day-1 caches (timings/first_session_timings.trials: RT, elongation;
    perseveration_and_bias/luck/first_session.first_trials: stimulus side, choice), checked to be row-aligned.
    Per mouse x block:
        perf_easy      fraction correct on contrast >= 50 % trials
        rt_median      median RT (first movement - stimulus onset)
        choice_bias    |P(chose right) - P(stimulus right)| on non-zero-contrast trials with a choice
        frac_extended  fraction of trials elongated > 0.2 s;   elong_ext  median elongation of those trials
                       (the session's first trial is left out of both: it is elongated in every session, every day,
                       see timings/3_first_session_wheel_and_performance)
        n_trials       1 while the mouse is still working in that block (so its mean = share of mice still in)
    Blocks with fewer than block/2 trials (the mouse stopped inside it) are dropped for every metric but n_trials."""
    import first_session_timings as ft
    import first_session as fs
    A, B = ft.trials(), fs.first_trials()
    A, B = A[A.day == 1], B[B.day == 1]
    T = A.merge(B[['subject', 'trial', 'side', 'chose']], on=['subject', 'trial'], validate='1:1')
    first = T.groupby('subject').session.transform('first')
    T = T[T.session == first].copy()                                  # first session only (5 mice had 2 on day 1)
    T['trial'] = T.groupby('subject').cumcount()
    T = T[T.trial < max_trial]
    T['block'] = T.trial // block
    T['easy_correct'] = T.correct.where(T.contrast >= .5).astype(float)
    nz = (T.contrast > 0) & (T.chose != 0)
    T['chose_right'] = (T.chose == 1).astype(float).where(nz)
    T['stim_right'] = (T.side == 1).astype(float).where(nz)
    el = T.elong.where(T.trial > 0)
    T['extended'] = (el > lc.EXT_S).astype(float).where(el.notna())
    T['elong_ext'] = el.where(el > lc.EXT_S)
    g = T.groupby(['subject', 'block'])
    S = pd.DataFrame(dict(n=g.size(), perf_easy=g.easy_correct.mean(), rt_median=g.rt.median(),
                          choice_bias=(g.chose_right.mean() - g.stim_right.mean()).abs(),
                          frac_extended=g.extended.mean(), elong_ext=g.elong_ext.median())).reset_index()
    S.loc[S.n < block / 2, ['perf_easy', 'rt_median', 'choice_bias', 'frac_extended', 'elong_ext']] = np.nan
    # still in the session: 1 for every block the mouse reached, 0 for the blocks after it stopped
    last = S.groupby('subject').block.max()
    full = pd.MultiIndex.from_product([last.index, range(int(np.ceil(max_trial / block)))], names=['subject', 'block'])
    S = S.set_index(['subject', 'block']).reindex(full).reset_index()
    S['n_trials'] = (S.block <= S.subject.map(last)).astype(float)
    S['speed_group'] = S.subject.map(M.speed_group)
    S['x'] = (S.block + .5) * block                                   # block centre, in trials
    return S.dropna(subset=['speed_group'])


def curve_in_session(ax, S, y, groups=GROUPS, min_mice=10):
    """Mean across mice per block of the first session (dots + line), 95 % CI band; a block is drawn while >= min_mice
    mice of the group contribute (for 'mice still in the session': while >= min_mice are still in)."""
    logy = y in LOGVARS
    for g in groups:
        d = S[S.speed_group == g].dropna(subset=[y])
        if logy:
            d = d.assign(**{y: np.log10(d[y])})
        s = _summary(d, 'x', y, logy)
        n_in = S[S.speed_group == g].groupby('x').n_trials.sum()
        s = s[(s['count'] >= min_mice) & (n_in.reindex(s.index) >= min_mice)] if y != 'n_trials' else s
        ax.fill_between(s.index, s.lo, s.hi, color=COL[g], alpha=.2, lw=0)
        ax.plot(s.index, s['mean'], color=COL[g], marker='o', ms=4)
    ax.set_xlabel('trial in the first session')
    ax.set_xlim(0, S.x.max() + S.x.min())
    _finish(ax, y, SESSION_METRICS)


def six_panel(D, M, kind='day', metrics=tuple(METRICS), groups=GROUPS, suptitle=None, **kw):
    """2 x 3 slide figure (16:9) of `metrics`; legend in one row below. kind = 'day' (from day 1), 'warped' (D = the
    day table) or 'session' (D = first_session_bins())."""
    fn = {'day': curve_by_day, 'warped': curve_warped, 'session': curve_in_session}[kind]
    with mpl.rc_context(SLIDE_RC):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8.2))
        for ax, y in zip(axs.ravel(), metrics):
            fn(ax, D, y, groups, **kw)
        lab = group_labels(M)
        h = [mpl.lines.Line2D([], [], color=COL[g], lw=4, label=lab[g]) for g in groups]
        if suptitle:
            fig.suptitle(suptitle, x=.01, ha='left', fontsize=17, fontweight='bold')
        fig.tight_layout(rect=(0, .05, 1, 1))
        fig.legend(handles=h, loc='lower center', ncol=len(groups), frameon=False, bbox_to_anchor=(.5, -.005), fontsize=12,
                   columnspacing=1.2, handlelength=1.5)
    return fig


def save(fig, folder, name):
    """PNG (300 dpi) + SVG (editable text) into folder/figures/."""
    out = pathlib.Path(folder) / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(SLIDE_RC):
        for ext in ('png', 'svg'):
            fig.savefig(out / f'{name}.{ext}')
    return out / f'{name}.png'

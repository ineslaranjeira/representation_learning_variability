"""
PASSIVE-EPOCH NEURAL METRICS vs LDA 1 -- the task pipeline, pointed at passive data
=================================================================================
Firing rate, Fano factor and noise correlation (r_SC) computed from the passive files that
fetch_passive.py writes, with the SAME arithmetic, gates, windows and test as the task
analysis in ../lda1_neural_metrics.py. Everything that defines a number is imported from
that module rather than copied: window_ff, rsc_curve, smooth_time, ff_curve_region, the
rate-floor and presence-ratio gates, age_effect_test and the FDR families. The only new code
is how the passive data become a neurons x trials x time array:

    'gabor'  Gabor task replay. One "trial" per Gabor, aligned on its onset, condition =
             side x contrast (removed before variance, as in the task). Gabors whose
             preceding passive event (Gabor offset, tone, noise, valve) is closer than
             cfg['MIN_DT_PREV'] are dropped, so the pre window is not someone else's
             response.
    'spont'  spontaneous epoch. Pseudo-events every cfg['SPONT_SPACING'] s (3 s ~ the
             minimum stimOn-to-stimOn interval of the task), each cut into the SAME
             -0.5..1.0 s, 90-bin frame as a task trial. Only the PRE window (-0.2, 0) is a
             metric here -- it is the like-for-like counterpart of the task baseline. The
             post window and the post - pre "change" are computed too, but as a NULL check:
             with no event they should be ~0 and flat in LDA 1. There is one condition, so
             condition removal is a no-op. cfg['SPONT_OFFSETS'] lays several shifted grids
             (e.g. (0, 1, 2) s) and averages the estimates across them -- more data with no
             two windows of the same grid closer than SPONT_SPACING.

Deliberately NOT here (same choices as the task reproduction path): onset latencies,
mean-matching, detrending.

    import passive_metrics as pm
    cfg = pm.passive_config(task_cfg)          # task cfg + passive knobs
    tab = pm.compute_tables('gabor', cfg)      # or 'spont'
    pm.save_tables(tab, 'gabor', cfg)
    res = pm.run_cells(nm.apply_cohort(tab, cfg, 'common'), cfg, pm.CELLS['gabor'])
"""
import os
import re
import sys
import warnings
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent           # .../neural/passive
NEURAL = ROOT.parent
PAPER = NEURAL.parent
if str(NEURAL) not in sys.path:
    sys.path.insert(0, str(NEURAL))
import lda1_neural_metrics as nm                 # noqa: E402

PASSIVE_DIR = PAPER / 'data' / 'passive_firing_rates'
CACHE = ROOT / 'tables'
FS = 60.0
PRE, POST = 0.5, 1.0
N_BINS = int((PRE + POST) * FS)
TSEC = np.linspace(-PRE, POST, N_BINS)           # identical to the task files' t_ labels

# which cells of nm.GRID each kind tests. Gabor: everything except the onsets (not computed).
# Spontaneous: the baseline only -- the other columns have no stimulus behind them.
CELLS = {
    'gabor': [(m, t) for m in nm.METRIC_ROWS
              for t in ('Baseline', 'Post-stimulus', 'Response magnitude')],
    'spont': [(m, 'Baseline') for m in nm.METRIC_ROWS],
    'spont_null': [(m, t) for m in nm.METRIC_ROWS for t in ('Post-stimulus', 'Response magnitude')],
}


def passive_config(cfg=None):
    """The task cfg (pass the one the task notebook uses, so the gates match) plus the
    passive-only knobs."""
    cfg = dict(cfg or nm.default_config())
    cfg.setdefault('PASSIVE_DIR', PASSIVE_DIR)
    cfg.setdefault('MIN_DT_PREV', 0.5)           # s, clean time before each Gabor
    cfg.setdefault('SPONT_SPACING', 3.0)         # s between pseudo-events
    cfg.setdefault('SPONT_OFFSETS', (0.0,))      # s, shifted grids averaged together
    return cfg


# =============================================================================
# PASSIVE DATA -> neurons x trials x time (Hz), the task layout
# =============================================================================

def _status_ok(cfg):
    st = Path(cfg['PASSIVE_DIR']) / 'status.csv'
    if not st.exists():
        return None
    s = pd.read_csv(st).drop_duplicates('pid', keep='last')
    return set(s.loc[s['status'] == 'ok', 'pid'])


def iter_gabor(cfg, max_files=None):
    d = Path(cfg['PASSIVE_DIR'])
    files = sorted(d.glob('gabor_*.pqt'))[:max_files]
    tcols = [f't_{t:.3f}' for t in TSEC]
    for f in files:
        g = pd.read_parquet(f)
        g = g[g['dt_prev_event'] >= cfg['MIN_DT_PREV']]
        if not len(g):
            continue
        g = g.assign(nuid=g['pid'].astype(str) + '__' + g['neuron_id'].astype(str))
        neurons = sorted(g['nuid'].unique()); nidx = {n: k for k, n in enumerate(neurons)}
        trials = sorted(g['trial_id'].unique()); tix = {t: k for k, t in enumerate(trials)}
        A = np.full((len(neurons), len(trials), N_BINS), np.nan)
        A[g['nuid'].map(nidx).values, g['trial_id'].map(tix).values, :] = g[tcols].values
        meta = g.drop_duplicates('trial_id').set_index('trial_id').reindex(trials)
        yield dict(file=f.name, session=g['session'].iloc[0], pid=g['pid'].iloc[0],
                   nuid=np.array(neurons, dtype=object),
                   area=g.groupby('nuid')['area'].first().reindex(neurons).values,
                   A=A, cond=meta['condition'].values.astype(object),
                   n_events_total=int(pd.read_parquet(f, columns=['trial_id'])['trial_id'].nunique()))


def iter_spont(cfg, offset=0.0, max_files=None):
    d = Path(cfg['PASSIVE_DIR'])
    files = sorted(d.glob('spont_*.npz'))[:max_files]
    n_pre, n_post = int(round(PRE * FS)), N_BINS - int(round(PRE * FS))
    step = int(round(cfg['SPONT_SPACING'] * FS))
    for f in files:
        z = np.load(f, allow_pickle=True)
        C = z['counts']
        pid, session = str(z['pid']), str(z['session'])
        first = n_pre + int(round(offset * FS))
        ev = np.arange(first, C.shape[1] - n_post + 1, step)
        if not len(ev):
            continue
        idx = ev[:, None] + np.arange(-n_pre, n_post)[None, :]          # events x 90
        A = C[:, idx].astype(float) * FS                                 # neurons x events x 90, Hz
        yield dict(file=f.name, session=session, pid=pid,
                   nuid=np.array([f'{pid}__{n}' for n in z['neuron_id']], dtype=object),
                   area=np.asarray(z['area'], dtype=object),
                   A=A, cond=np.array(['spont'] * len(ev), dtype=object),
                   n_events_total=len(ev))


# =============================================================================
# THE METRICS -- compute_tables' region loop, minus the onsets
# =============================================================================

def _masks(cfg):
    tsec = TSEC
    m = dict(
        pre=(tsec >= cfg['PRE_WINDOW'][0]) & (tsec < cfg['PRE_WINDOW'][1]),
        post=(tsec >= cfg['POST_WINDOW'][0]) & (tsec < cfg['POST_WINDOW'][1]),
        rsc_pre=(tsec >= cfg['RSC_PRE_WINDOW'][0]) & (tsec < cfg['RSC_PRE_WINDOW'][1]),
        rsc_post=(tsec >= cfg['RSC_POST_WINDOW'][0]) & (tsec < cfg['RSC_POST_WINDOW'][1]))
    if cfg.get('RSC_COMPLETE_WINDOW') is None:
        m['rsc_need'] = np.ones(len(tsec), bool)
    else:
        lo, hi = cfg['RSC_COMPLETE_WINDOW']
        m['rsc_need'] = (tsec >= lo - 1e-9) & (tsec <= hi + 1e-9)
    return m


def _gates(cfg, m, binwidth):
    pre_dur, post_dur = m['pre'].sum() * binwidth, m['post'].sum() * binwidth
    if cfg.get('UNIFORM_FR_FLOOR', False):
        return cfg['MIN_FR_HZ'] * pre_dur, cfg['MIN_FR_HZ'] * post_dur, cfg['MIN_FR_HZ']
    return cfg['MIN_WINDOW_COUNT'], cfg['MIN_WINDOW_COUNT'], cfg.get('MIN_FR_HZ_RSC')


def _qc_maps(cfg, verbose):
    pr_map = sess_fr_map = None
    if cfg.get('MIN_PRESENCE_RATIO') is not None or cfg.get('FR_FLOOR_SOURCE') == 'session':
        qc = nm.load_unit_qc(verbose=verbose)
        if cfg.get('MIN_PRESENCE_RATIO') is not None:
            pr_map = dict(zip(qc['nuid'], qc['presence_ratio']))
        if cfg.get('FR_FLOOR_SOURCE') == 'session':
            # the sorter's whole-recording rate -- task AND passive, so the same neurons pass
            # in both, which is what makes a task-vs-passive comparison per neuron clean
            sess_fr_map = dict(zip(qc['nuid'], qc['firing_rate']))
    return pr_map, sess_fr_map


def metrics_one(item, cfg, m, pr_map=None, sess_fr_map=None):
    """One file's neurons x trials x time -> rows of the fr / ff / rsc / curves tables.
    Mirrors nm.compute_tables region by region; see the comments there for the why of
    every gate."""
    binwidth = float(np.median(np.diff(TSEC)))
    ff_pre_gate, ff_post_gate, floor_hz = _gates(cfg, m, binwidth)
    A, cond_all, session = item['A'], item['cond'], item['session']
    counts = A * binwidth
    area = pd.Series(item['area'])
    keep_area = ~area.isin(cfg['DROP']).values
    neurons = item['nuid']
    valid_idx = np.arange(A.shape[1])            # no CORRECT_ONLY in passive
    trial_ok = np.ones(A.shape[1], bool)
    min_n_rsc = cfg.get('MIN_NEURONS_RSC') or cfg['MIN_NEURONS']
    out = dict(fr=[], ff=[], rsc=[], curves=[])
    stats = dict(n_drop_nvalid=0)

    for region in pd.unique(area[keep_area]):
        if region is None or (isinstance(region, float) and np.isnan(region)):
            continue
        ni = np.where((area.values == region) & keep_area)[0]
        if pr_map is not None:
            _pr = np.nan_to_num(np.array([pr_map.get(n, np.nan) for n in neurons[ni]], float), nan=-1.0)
            ni = ni[_pr >= cfg['MIN_PRESENCE_RATIO']]
        if floor_hz is not None and len(ni):
            if sess_fr_map is not None:
                _sr = np.nan_to_num(np.array([sess_fr_map.get(n, np.nan) for n in neurons[ni]], float),
                                    nan=-1.0)
                ni = ni[_sr >= floor_hz]
            else:
                _rp = np.nanmean(np.nanmean(A[ni][:, :, m['pre']], axis=2), axis=1)
                _rq = np.nanmean(np.nanmean(A[ni][:, :, m['post']], axis=2), axis=1)
                ni = ni[nm._rate_floor_mask(_rp, _rq, floor_hz, cfg.get('FR_FLOOR_REQUIRE', 'both'))]
        if len(ni) < cfg['MIN_NEURONS']:
            continue
        nu_names = neurons[ni]

        # ---- noise correlation (session x region)
        Asub = A[ni]
        complete = ~np.isnan(Asub[:, :, m['rsc_need']]).any(axis=(0, 2))
        comp_idx = np.where(complete & trial_ok)[0]
        if len(ni) >= min_n_rsc and len(comp_idx) >= cfg['MIN_TRIALS_RSC']:
            Aw = nm.smooth_time(Asub[:, comp_idx, :], cfg['WIN_BINS'], cfg['SMOOTH_MODE'])
            curve, nvalid = nm.rsc_curve(Aw, cond_all[comp_idx], cfg)
            tested = m['rsc_pre'] | m['rsc_post']
            nvalid_min = int(np.nanmin(nvalid[tested]))
            if not (cfg.get('REQUIRE_RSC_NVALID', True) and nvalid_min < min_n_rsc):
                out['rsc'].append(dict(session=session, region=region, beryl=region,
                                       n_neurons=len(ni), n_trials=len(comp_idx),
                                       nvalid_min=nvalid_min,
                                       r_sc_pre=np.nanmean(curve[m['rsc_pre']]),
                                       r_sc_post=np.nanmean(curve[m['rsc_post']])))
                out['curves'].append(dict(metric='rsc', session=session, region=region, beryl=region,
                                          n_neurons=len(ni), n_trials=len(comp_idx), curve=curve))
            else:
                stats['n_drop_nvalid'] += 1

        if len(valid_idx) < cfg['MIN_TRIALS']:
            continue

        # ---- descriptive time courses
        out['curves'].append(dict(metric='fr', session=session, region=region, beryl=region,
                                  n_neurons=len(ni), n_trials=len(valid_idx),
                                  curve=np.nanmean(np.nanmean(A[ni], axis=1), axis=0)))
        out['curves'].append(dict(metric='ff', session=session, region=region, beryl=region,
                                  n_neurons=len(ni), n_trials=len(valid_idx),
                                  curve=nm.ff_curve_region(
                                      nm.smooth_time(counts[ni], cfg['WIN_BINS'], cfg['SMOOTH_MODE'])
                                      * cfg['WIN_BINS'], cond_all, cfg)))

        # ---- firing rate (per neuron)
        fr_pre = np.nanmean(np.nanmean(A[ni][:, :, m['pre']], axis=2), axis=1)
        fr_post = np.nanmean(np.nanmean(A[ni][:, :, m['post']], axis=2), axis=1)
        if sess_fr_map is not None:
            keep = np.isfinite(fr_pre) & np.isfinite(fr_post)
        else:
            keep = nm._rate_floor_mask(fr_pre, fr_post, cfg['MIN_FR_HZ'],
                                       cfg.get('FR_FLOOR_REQUIRE', 'both'))
        for nu, a, b in zip(nu_names[keep], fr_pre[keep], fr_post[keep]):
            out['fr'].append(dict(session=session, region=region, beryl=region, nuid=nu,
                                  n_trials=len(valid_idx), fr_pre=a, fr_post=b, fr_evoked=b - a))

        # ---- Fano factor (per neuron)
        c_pre = np.nansum(counts[ni][:, :, m['pre']], axis=2)
        c_post = np.nansum(counts[ni][:, :, m['post']], axis=2)
        ff_pre = nm.window_ff(c_pre, cond_all, cfg, ff_pre_gate)
        ff_post = nm.window_ff(c_post, cond_all, cfg, ff_post_gate)
        keep = np.isfinite(ff_pre) & np.isfinite(ff_post)
        for nu, a, b in zip(nu_names[keep], ff_pre[keep], ff_post[keep]):
            out['ff'].append(dict(session=session, region=region, beryl=region, nuid=nu,
                                  n_trials=len(valid_idx), ff_pre=a, ff_post=b, ff_quench=b - a))
    return out, stats


def _finish(tbl, cfg, kind, verbose):
    """Derived columns + LDA / mouse / cohort columns, as nm.compute_tables adds them."""
    lda1_map, bin_map = nm.load_lda(cfg, verbose=False)
    _, _, mouse_by_session = nm.load_trial_meta(cfg, verbose=False)
    for k, cols in (('fr', ('fr_pre', 'fr_post')), ('ff', ('ff_pre', 'ff_post'))):
        if len(tbl[k]):
            for c in cols:
                tbl[k]['log_' + c] = np.log(tbl[k][c].clip(lower=1e-6))
    if len(tbl['rsc']):
        tbl['rsc']['r_sc_quench'] = tbl['rsc']['r_sc_post'] - tbl['rsc']['r_sc_pre']
    for k in ('fr', 'ff', 'rsc', 'curves', 'sessions'):
        t = tbl[k]
        if len(t):
            t['lda_1'] = t['session'].map(lda1_map)
            t['bin'] = t['session'].map(bin_map)
            t['mouse_name'] = t['session'].map(mouse_by_session)
            # there is no goCue in passive; the task's trial_id check does not apply.
            # apply_cohort reads this column, so it is set rather than left missing.
            t['gocue_ok'] = True
            tbl[k] = t[t['lda_1'].notna()].reset_index(drop=True)
    tbl['time'] = pd.DataFrame(dict(tsec=TSEC))
    if verbose:
        print(f"[{kind}] firing rate {len(tbl['fr'])} neurons / {tbl['fr']['session'].nunique()} sessions"
              f" | Fano factor {len(tbl['ff'])} / {tbl['ff']['session'].nunique()}"
              f" | r_SC {len(tbl['rsc'])} sess-reg / {tbl['rsc']['session'].nunique()}")
    return tbl


def _one_pass(items, cfg, m, pr_map, sess_fr_map, verbose):
    rows = dict(fr=[], ff=[], rsc=[], curves=[])
    sess = []
    n_drop = 0
    for i, it in enumerate(items):
        try:
            o, s = metrics_one(it, cfg, m, pr_map, sess_fr_map)
        except Exception as e:
            print(f"Error {it['file']}: {type(e).__name__}: {e}")
            continue
        for k in rows:
            rows[k].extend(o[k])
        n_drop += s['n_drop_nvalid']
        sess.append(dict(session=it['session'], pid=it['pid'], file=it['file'],
                         n_trials_valid=it['A'].shape[1], n_events_total=it['n_events_total']))
        if verbose and (i + 1) % 100 == 0:
            print(f'  {i + 1} files...')
    out = {k: pd.DataFrame(v) for k, v in rows.items()}
    out['sessions'] = pd.DataFrame(sess)
    if verbose and n_drop:
        print(f'  r_SC: dropped {n_drop} session-regions on the nvalid gate')
    return out


def compute_tables(kind, cfg=None, verbose=True, max_files=None):
    """'gabor' or 'spont' -> {'fr','ff','rsc','curves','sessions','time'} in the task tables'
    schema, so nm.apply_cohort / nm.bin_curves / run_cells work on them unchanged."""
    cfg = passive_config(cfg)
    m = _masks(cfg)
    pr_map, sess_fr_map = _qc_maps(cfg, verbose)
    if kind == 'gabor':
        tbl = _one_pass(iter_gabor(cfg, max_files), cfg, m, pr_map, sess_fr_map, verbose)
    elif kind == 'spont':
        parts = []
        for off in cfg['SPONT_OFFSETS']:
            if verbose:
                print(f'  spontaneous grid offset {off:g} s, spacing {cfg["SPONT_SPACING"]:g} s')
            p = _one_pass(iter_spont(cfg, off, max_files), cfg, m, pr_map, sess_fr_map, verbose)
            for k in p:
                if len(p[k]):
                    p[k]['grid_offset'] = off
            parts.append(p)
        tbl = _average_grids(parts) if len(parts) > 1 else parts[0]
    else:
        raise ValueError("kind must be 'gabor' or 'spont'")
    return _finish(tbl, cfg, kind, verbose)


def _average_grids(parts):
    """Average each estimate over the shifted spontaneous grids. Per neuron for FR/FF, per
    session x region for r_SC; n_trials is SUMMED (it is the windows that went in)."""
    out = {}
    keys = dict(fr=['session', 'region', 'beryl', 'nuid'], ff=['session', 'region', 'beryl', 'nuid'],
                rsc=['session', 'region', 'beryl'])
    for k, key in keys.items():
        t = pd.concat([p[k] for p in parts if len(p[k])], ignore_index=True)
        num = [c for c in t.columns if c not in key + ['grid_offset']]
        agg = {c: ('sum' if c == 'n_trials' else 'mean') for c in num}
        g = t.groupby(key, as_index=False).agg(agg)
        g['n_grids'] = t.groupby(key).size().values
        out[k] = g
    # curves: an array per row -- keep the first grid's (they are descriptive only)
    out['curves'] = parts[0]['curves']
    out['sessions'] = parts[0]['sessions']
    return out


# =============================================================================
# TESTS -- nm.age_effect_test on a chosen set of nm.GRID cells, FDR as nm.run_tests
# =============================================================================

def run_cells(tables, cfg, cells, predictor='lda_1', verbose=True, label=None):
    from statsmodels.stats.multitest import multipletests
    rows = []
    for metric, test in cells:
        spec = nm.GRID[(metric, test)]
        if spec is None:
            continue
        tbl, y_col, disp, ylabel, region_col, covars = spec
        df = tables[tbl]
        if y_col not in df.columns or df[y_col].notna().sum() == 0:
            print(f'  skipping {metric} / {test}: no {y_col}')
            continue
        r = nm.age_effect_test(df, y_col, predictor=predictor, region_col=region_col,
                               extra_covars=covars, n_perm=cfg['N_PERM'], seed=cfg['SEED'])
        r.update(metric=metric, test=test, table=tbl, y_col=y_col, display_col=disp,
                 ylabel=ylabel, region_col=region_col, predictor=predictor,
                 covars=' + '.join(covars), unit='session-region' if tbl == 'rsc' else 'neuron',
                 data=label)
        rows.append(r)
    res = pd.DataFrame(rows)
    if not len(res):
        return res
    _, res['q_fdr_all'], _, _ = multipletests(res['p_perm'], alpha=cfg['ALPHA'], method=cfg['FDR_METHOD'])
    res['q_fdr_metric'] = np.nan
    for _, g in res.groupby('metric'):
        res.loc[g.index, 'q_fdr_metric'] = multipletests(g['p_perm'], alpha=cfg['ALPHA'],
                                                         method=cfg['FDR_METHOD'])[1]
    fam = cfg['FDR_FAMILY']
    res['family'] = fam
    res['q_fdr'] = res[f'q_fdr_{fam}']
    res['q_holm_all'] = multipletests(res['p_perm'], alpha=cfg['ALPHA'], method='holm')[1]
    res['q_holm_metric'] = np.nan
    for _, g in res.groupby('metric'):
        res.loc[g.index, 'q_holm_metric'] = multipletests(g['p_perm'], alpha=cfg['ALPHA'],
                                                          method='holm')[1]
    res['q_holm'] = res[f'q_holm_{fam}']
    res['n_family'] = (res.groupby('metric')['metric'].transform('size') if fam == 'metric'
                       else len(res))
    res['fdr_sig'] = res['q_fdr'] < cfg['ALPHA']
    res['significant'] = res['p_perm'] < cfg['ALPHA']
    res['evidence'] = res['bf10'].map(nm.bf_label)
    return res


# =============================================================================
# TASK vs PASSIVE, per neuron / per session-region
# =============================================================================

def pair_with_task(passive, task, table, cols):
    """Join a passive table to the task table on the unit both were computed at (neuron
    for fr/ff, session x region for rsc). Columns come back as <col>_task / <col>_passive
    plus <col>_diff = task - passive. The LD1 / region / mouse columns are the task's."""
    key = ['session', 'region', 'nuid'] if table in ('fr', 'ff') else ['session', 'region']
    keep_t = key + list(cols) + [c for c in ('lda_1', 'lda_2', 'lda_3', 'bin', 'mouse_name', 'beryl',
                                             'n_trials', 'n_neurons') if c in task[table].columns]
    t = task[table][[c for c in keep_t if c in task[table].columns]]
    p = passive[table][key + list(cols) + ['n_trials']].rename(columns={'n_trials': 'n_trials_passive'})
    j = t.merge(p, on=key, suffixes=('_task', '_passive'))
    for c in cols:
        j[c + '_diff'] = j[c + '_task'] - j[c + '_passive']
    return j


# =============================================================================
# CACHE -- like nm.save_tables / load_tables, in neural/passive/tables/
# =============================================================================

def cache_tag(kind, cfg):
    cfg = passive_config(cfg)
    stem = f"passive_{kind}__" + nm.cache_tag(cfg)
    if kind == 'gabor':
        stem += f"_dt{int(round(cfg['MIN_DT_PREV'] * 1000))}ms"
    else:
        offs = '-'.join(f'{o:g}' for o in cfg['SPONT_OFFSETS'])
        stem += f"_sp{cfg['SPONT_SPACING']:g}s_off{offs}"
    return stem


def save_tables(tables, kind, cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    stem = f"{cache_tag(kind, cfg)}_{_date.today().strftime(nm.DATE_FMT)}"
    for k, v in tables.items():
        v.to_parquet(CACHE / f'{stem}___{k}.pqt', index=False)
    print(f'wrote {stem}___*.pqt')


def load_tables(kind, cfg, verbose=True):
    want = cache_tag(kind, cfg)
    date_re = re.compile(r'^\d{2}-\d{2}-\d{4}$')
    cands = [p for p in CACHE.glob(f'{want}_*___ff.pqt')
             if date_re.match(p.name.split('___')[0][len(want) + 1:])]
    if not cands:
        raise FileNotFoundError(f"no cached '{want}' tables -- set RECOMPUTE = True")
    stem = max(cands, key=lambda p: p.stat().st_mtime).name.split('___')[0]
    out = {p.name.split('___')[1][:-4]: pd.read_parquet(p) for p in CACHE.glob(f'{stem}___*.pqt')}
    if verbose:
        print(f"loaded '{stem}': " + ', '.join(f'{k} ({len(v)})' for k, v in out.items()))
    return out

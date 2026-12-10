"""
PASSIVE-EPOCH SPIKE FILES, one pass per probe
=============================================
For every probe of the LDA sessions, load the same spike sorting the task files were built
from (`neural_spike_files_v2`: good units, revision 2025-05-26, clusters assigned to the
EXACT atlas_id they were recorded at, named `<acronym>_neuron_<cluster_id>_spike_count`,
area = Beryl parent), and cut out two passive epochs:

    gabor_<pid>.pqt    Gabor task-replay PSTHs, same layout as data/firing_rates/firing_rate_<pid>:
                       one row per neuron x Gabor, columns t_-0.500 ... t_1.000 (the SAME 90
                       column labels), values in Hz (count x 60), condition = '<Left|Right>_<contrast>'.
                       Extra columns: position, contrast, dt_prev_event, prev_event (time since,
                       and type of, the closest preceding passive event onset/offset), so the
                       pre-window contamination filter can be chosen at analysis time.
    spont_<pid>.npz    spontaneous epoch, uint8 spike counts per neuron on a uniform 1/60 s grid
                       (neurons x bins) + neuron_id / area / bin_start. Spaced pseudo-trials
                       (e.g. 200 ms every 3 s) are cut from this at analysis time.

Binning: there is no video/states grid in passive, so bins are uniform 1/60 s. Gabor bins are
centred on event - 0.5 + k/60 (k = 0..89), mirroring align_bins' rounding to the nearest bin
in firing_rate_computation.

ROBUSTNESS
    * one output pair per probe, written to a temp name and renamed -> a crash never leaves a
      half-written file, and a rerun skips every probe whose outputs exist
    * every probe's outcome is appended to status.csv (ok / no_passive / error + message);
      'no_passive' and 'no_spikes' are permanent and skipped on rerun, errors are retried
    * downloaded spike-sorting files for the probe are DELETED in a `finally` block, whether
      the probe succeeded or not (disk is near full; ~400 probes would not fit)

    python fetch_passive.py              # all probes
    python fetch_passive.py --max 2      # timing test
"""
import argparse
import csv
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent            # .../neural/passive
NEURAL = ROOT.parent
PAPER = NEURAL.parent
OUT = PAPER / 'data' / 'passive_firing_rates'
STATUS = OUT / 'status.csv'
FR_DIR = PAPER / 'data' / 'firing_rates'

REVISION = '2025-05-26'
FS = 60.0
PRE, POST = 0.5, 1.0
N_BINS = int((PRE + POST) * FS)                    # 90, as in firing_rate_computation
TIME_AXIS = np.linspace(-PRE, POST, N_BINS)        # same labels as the task files
TIME_COLS = [f't_{t:.3f}' for t in TIME_AXIS]
PERMANENT = {'ok', 'no_passive', 'no_spikes'}


def retry(fn, *a, tries=6, wait=12, **k):
    """Alyx rate-limits (429) and nags about the ONE version (426); both succeed on retry."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except Exception as ex:
            msg = str(ex)
            if i == tries - 1 or not any(s in msg for s in ('429', '426', 'throttled', 'Timeout',
                                                            'Connection', '502', '503', '504')):
                raise
            time.sleep(wait)


def probe_list():
    """Probes of the LDA sessions: union of (a) pids with a task firing-rate file -- exactly the
    neurons of the main analyses -- and (b) BWM probes of sessions in the current LDA file."""
    sys.path.insert(0, str(NEURAL))
    import lda1_neural_metrics as nm
    import brainwidemap
    lda, _ = nm.load_lda(nm.default_config(), verbose=False)
    bwm = brainwidemap.bwm_query()
    from_lda = set(bwm.loc[bwm['eid'].isin(set(lda)), 'pid'])
    from_fr = {f.replace('firing_rate_', '') for f in os.listdir(FR_DIR) if f.startswith('firing_rate_')}
    pids = sorted(from_lda | from_fr)
    eid_of = dict(zip(bwm['pid'], bwm['eid']))
    print(f'{len(from_lda)} probes from LDA x BWM, {len(from_fr)} with task FR files, '
          f'{len(pids)} in the union')
    return pids, eid_of


def read_status():
    if not STATUS.exists():
        return {}
    st = pd.read_csv(STATUS)
    return dict(zip(st['pid'], st['status']))       # last entry per pid wins


def write_status(pid, eid, status, msg='', seconds=np.nan):
    new = not STATUS.exists()
    with open(STATUS, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['pid', 'eid', 'status', 'message', 'seconds', 'when'])
        w.writerow([pid, eid, status, str(msg).replace('\n', ' ')[:300], f'{seconds:.1f}',
                    datetime.now().isoformat(timespec='seconds')])


def neuron_table(spikes, clusters, channels, ssl, regions):
    """Per-cluster name + Beryl area, exactly as neural_spike_files_v2 / firing_rate_computation."""
    df = pd.DataFrame(ssl.merge_clusters(spikes, clusters, channels))
    present = np.unique(spikes['clusters'])
    rows = []
    for cid in present.astype(np.int64):
        aid = df['atlas_id'].iloc[int(cid)]
        if not np.isfinite(aid):
            continue
        acr = regions.id2acronym(aid)[0]
        beryl = regions.id2acronym(regions.remap(regions.acronym2id(acr), source_map='Allen',
                                                 target_map='Beryl'))[0]
        rows.append((int(cid), f'{acr}_neuron_{int(cid)}_spike_count', beryl))
    return pd.DataFrame(rows, columns=['cluster_id', 'neuron_id', 'area'])


def gabor_events(one, eid):
    g = retry(one.load_dataset, eid, '_ibl_passiveGabor.table.csv')
    s = retry(one.load_dataset, eid, '_ibl_passiveStims.table.csv')
    g = g.loc[:, ~g.columns.str.startswith('Unnamed')].reset_index(drop=True)
    # every passive event edge, labelled, to measure how clean each Gabor's pre-window is
    ev = [('gabor_on', g['start']), ('gabor_off', g['stop'])]
    for c in ['valveOn', 'valveOff', 'toneOn', 'toneOff', 'noiseOn', 'noiseOff']:
        if c in s:
            ev.append((c, s[c]))
    et = np.concatenate([np.asarray(v, float) for _, v in ev])
    el = np.concatenate([[n] * len(v) for n, v in ev])
    ok = np.isfinite(et)
    et, el = et[ok], el[ok]
    order = np.argsort(et)
    et, el = et[order], el[order]
    dt, prev = [], []
    for t in g['start'].values:
        m = et < t - 1e-6
        dt.append(t - et[m][-1] if m.any() else np.inf)
        prev.append(el[m][-1] if m.any() else 'none')
    g['dt_prev_event'] = dt
    g['prev_event'] = prev
    # position -35 deg = left hemifield (contrastLeft in the task)
    g['side'] = np.where(g['position'] < 0, 'Left', 'Right')
    g['condition'] = g['side'] + '_' + g['contrast'].astype(float).astype(str)
    return g


def gabor_psth(st, sc, neurons, g, pid, eid):
    onsets = g['start'].values
    # centred bin edges: bin k is centred on onset - PRE + k/FS
    rel = -PRE + (np.arange(N_BINS + 1) - 0.5) / FS
    edges = onsets[:, None] + rel[None, :]           # gabors x (N_BINS+1)
    lo, hi = edges[:, 0].min(), edges[:, -1].max()
    m = (st >= lo) & (st < hi)
    st, sc = st[m], sc[m]
    blocks = []
    meta = g[['condition', 'position', 'contrast', 'dt_prev_event', 'prev_event']].reset_index(drop=True)
    for cid, nid, area in neurons.itertuples(index=False):
        t = st[sc == cid]
        counts = np.empty((len(onsets), N_BINS), np.float32)
        for i in range(len(onsets)):
            counts[i] = np.histogram(t, bins=edges[i])[0]
        b = pd.DataFrame(counts * FS, columns=TIME_COLS)
        b.insert(0, 'n_bins', N_BINS)
        for c in meta.columns[::-1]:
            b.insert(0, c, meta[c].values)
        b.insert(0, 'event_time', onsets)
        b.insert(0, 'trial_id', np.arange(len(onsets)))
        b.insert(0, 'area', area)
        b.insert(0, 'neuron_id', nid)
        b.insert(0, 'session', eid)
        b.insert(0, 'pid', pid)
        blocks.append(b)
    return pd.concat(blocks, ignore_index=True)


def spont_counts(st, sc, neurons, t0, t1):
    edges = t0 + np.arange(int(np.floor((t1 - t0) * FS)) + 1) / FS
    m = (st >= edges[0]) & (st < edges[-1])
    st, sc = st[m], sc[m]
    C = np.zeros((len(neurons), len(edges) - 1), np.uint8)
    for i, cid in enumerate(neurons['cluster_id'].values):
        c = np.histogram(st[sc == cid], bins=edges)[0]
        if c.max() > 255:
            raise ValueError(f'cluster {cid}: {c.max()} spikes in one 1/60 s bin')
        C[i] = c
    return C, edges[:-1]


def atomic_write(obj_writer, final_path):
    tmp = final_path.with_name(final_path.name + '.tmp')
    obj_writer(tmp)
    os.replace(tmp, final_path)


def delete_downloads(ssl):
    """Remove every spike-sorting file the loader downloaded for this probe, then prune the
    collection folders if they ended up empty."""
    n = 0
    dirs = set()
    for files in (getattr(ssl, 'files', None) or {}).values():
        for f in files or []:
            p = Path(f)
            if p.exists():
                dirs.add(p.parent)
                p.unlink()
                n += 1
    for d in sorted(dirs, key=lambda x: -len(x.parts)):
        for dd in [d, *d.parents]:
            try:
                dd.rmdir()                            # only succeeds if empty
            except OSError:
                break
    return n


def process(pid, eid, one, regions):
    from brainbox.io.one import SpikeSortingLoader
    try:
        pp = retry(one.load_dataset, eid, '_ibl_passivePeriods.intervalsTable.csv')
        pp = pp.set_index(pp.columns[0])
        has_spont = 'spontaneousActivity' in pp and np.isfinite(pp['spontaneousActivity']).all()
    except Exception as ex:
        if 'not found' not in str(ex).lower():
            raise
        has_spont = False                        # no period table -> no spontaneous epoch
    try:
        g = gabor_events(one, eid)
    except Exception as ex:
        if 'not found' not in str(ex).lower():
            raise
        g = None
    if not has_spont and g is None:
        return 'no_passive', 'no passive periods / gabor table'

    ssl = SpikeSortingLoader(one=one, pid=pid)
    try:
        spikes, clusters, channels = retry(ssl.load_spike_sorting, good_units=True, revision=REVISION)
        if not spikes:
            return 'no_spikes', 'no spike sorting collection'
        neurons = neuron_table(spikes, clusters, channels, ssl, regions)
        st, sc = np.asarray(spikes['times']), np.asarray(spikes['clusters']).astype(np.int64)
        msg = [f'collection {ssl.collection}']
        if g is not None:
            df = gabor_psth(st, sc, neurons, g, pid, eid)
            atomic_write(lambda p: df.to_parquet(p, compression='zstd'), OUT / f'gabor_{pid}.pqt')
            msg.append(f'{len(g)} gabors')
        if has_spont:
            t0, t1 = pp.loc['start', 'spontaneousActivity'], pp.loc['stop', 'spontaneousActivity']
            C, bstart = spont_counts(st, sc, neurons, t0, t1)
            atomic_write(lambda p: np.savez_compressed(
                open(p, 'wb'), counts=C, bin_start=bstart, neuron_id=neurons['neuron_id'].values,
                area=neurons['area'].values, pid=pid, session=eid, fs=FS),
                OUT / f'spont_{pid}.npz')
            msg.append(f'{(t1 - t0):.0f}s spont')
        msg.append(f'{len(neurons)} neurons')
        return 'ok', ', '.join(msg)
    finally:
        n = delete_downloads(ssl)
        print(f'    deleted {n} downloaded spike-sorting files')


def main(max_n=None):
    from one.api import ONE
    from iblatlas.atlas import BrainRegions
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob('*.tmp'):
        f.unlink()                                    # leftovers of an interrupted write
    one = ONE()
    regions = BrainRegions()
    pids, eid_of = probe_list()
    done = read_status()
    todo = [p for p in pids if done.get(p) not in PERMANENT]
    print(f'{len(pids) - len(todo)} already done/permanently skipped, {len(todo)} to go')
    if max_n:
        todo = todo[:max_n]
    for i, pid in enumerate(todo):
        eid = eid_of.get(pid)
        if eid is None:
            eid = str(retry(one.pid2eid, pid)[0])
        t = time.time()
        print(f'[{i + 1}/{len(todo)}] {pid}  ({eid})', flush=True)
        try:
            status, msg = process(pid, eid, one, regions)
        except Exception as ex:
            status, msg = 'error', f'{type(ex).__name__}: {ex}'
            traceback.print_exc()
        dt = time.time() - t
        write_status(pid, eid, status, msg, dt)
        print(f'    {status}: {msg}  [{dt:.0f}s]', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--max', type=int, default=None)
    main(ap.parse_args().max)

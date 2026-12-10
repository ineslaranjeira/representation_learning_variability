"""
Wheel movements for the BWM learning cohort, streamed session by session (representation_learning/wheel_segmentation/; cohort definition: learning_cohort/cohort.py).

Per training session (session_ok, mouse in a descriptive group, not-naive mice excluded; learners up to and including
their trained date, non-learners their first 40 training dates, promoted near-learners all training sessions):
    1. wheel + trials from Alyx -> 200 Hz design matrix and trials file   (wheel_design_matrices.process, into the
       same training_wheel_200Hz folder the 102-mouse cohort uses)
    2. fixed-threshold movement intervals + movement shapes                (wheel_segmentation.cache_one)
    3. labels with the existing K = 15 model                               (wheel_segmentation.label_session; skipped
                                                                            with --no-labels: the model is refitted first)
    4. per-movement mean speed and per-session epoch times                 -> OUT/wheel/{mean_speed<SUFFIX>,epoch_times}/
    5. for sessions that were NOT already on disk: delete the design matrix (~7 MB) and the raw wheel files ONE
       downloaded (~7 MB); the trials file, intervals, shapes and labels stay (~1.4 MB per session).

Sessions of the original 102-mouse cohort are already processed and are skipped unless something is missing.
Progress: OUT/wheel/log<SUFFIX>.pqt (one row per session, appended per batch).

    python wheel_stream.py [--n-jobs 12] [--limit N] [--no-labels]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')
import sys
import time
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RL = HERE.parent
for _d in (RL / 'learning_cohort', HERE):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                       # noqa: E402
import wheel_segmentation as wseg         # noqa: E402

W = co.OUT / 'wheel'
K = 15
MS = W / f'mean_speed{wseg.SUFFIX}'        # per-movement mean speed of this detector version (epoch_times are shared)
LOG = W / f'log{wseg.SUFFIX}.pqt'


def sessions():
    """(mouse, eid, date, lab, group) of every training session to process."""
    M = pd.read_parquet(co.OUT / 'mouse_table.pqt')
    Q = pd.read_parquet(co.OUT / 'session_table.pqt')
    use = M[M.use_descriptive & ~M.flag_not_naive]
    Q = Q[Q.subject.isin(use.index) & Q.session_ok].copy()
    Q['date_n'] = Q.groupby('subject').date.rank(method='dense')
    grp = Q.subject.map(use.group)
    keep = np.where(grp == 'learner', Q.date <= Q.subject.map(use.trained_date),
                    np.where(grp == 'nonlearner', Q.date_n <= 40, True))
    s = Q[keep][['subject', 'eid', 'date', 'lab']].rename(columns={'subject': 'mouse'})
    return s.assign(group=s.mouse.map(use.group)).sort_values(['mouse', 'date']).reset_index(drop=True)


LABELS = True


def _done(mouse, eid):
    return ((not LABELS or (wseg.LABEL_DIR / f'labels_{eid}_{mouse}.pqt').exists()) and wseg.has_shapes(mouse, eid)
            and (MS / f'{eid}.pqt').exists() and (W / 'epoch_times' / f'{eid}.pqt').exists())


def _raw_wheel_files(eid):
    from one.api import ONE
    try:
        p = ONE(mode='remote').eid2path(eid)
    except Exception:
        return []
    return list((p / 'alf').glob('**/_ibl_wheel.*')) if p is not None else []


MAX_SPAN_H = 3.0          # sessions whose wheel recording spans longer are skipped (1 kHz interpolation would need GBs)
MEM_LIMIT_GB = 5.0        # per-worker address-space limit: a runaway session raises MemoryError instead of killing the run


def _limit_memory():
    import resource
    lim = int(MEM_LIMIT_GB * 1024 ** 3)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except (ValueError, OSError):
        pass


def _wheel_span_h(eid):
    from one.api import ONE
    t = ONE(mode='remote').load_dataset(eid, '_ibl_wheel.timestamps.npy', collection='alf')
    return (np.nanmax(t) - np.nanmin(t)) / 3600 if len(t) else np.nan


def process_one(mouse, eid, models, labels=True):
    import warnings
    warnings.filterwarnings('ignore')
    _limit_memory()
    import wheel_design_matrices as wdm
    t0 = time.time()
    row = dict(mouse=mouse, eid=eid)
    global LABELS
    LABELS = labels
    if _done(mouse, eid):
        return dict(row, status='cached', seconds=0.)
    dm_file = wseg.ws.DM_TRAINING / f'design_matrix_{eid}_{mouse}'
    had_dm = wseg.ws._dm_path(mouse, eid) is not None and \
        any((d / f'design_matrix_{eid}_{mouse}').exists() for d in (wseg.ws.DM_TRAINING, wseg.ws.DM_STAGES))
    raw_before = set(_raw_wheel_files(eid))
    try:
        if not wseg.has_shapes(mouse, eid):
            if not had_dm:
                span = _wheel_span_h(eid)
                if not np.isfinite(span) or span > MAX_SPAN_H:
                    return dict(row, status=f'skipped: wheel span {span:.1f} h', seconds=time.time() - t0)
                wdm.OUT_DIR = wseg.ws.DM_TRAINING            # set inside the worker (joblib re-imports modules)
                r = wdm.process(mouse, eid)
                if r['status'] not in ('ok', 'exists'):
                    return dict(row, status=r['status'][:200], seconds=time.time() - t0)
            r = wseg.cache_one(mouse, eid)
            if not r.startswith(('ok', 'cached')):
                return dict(row, status=f'shapes: {r}'[:200], seconds=time.time() - t0)
        if labels:
            r = wseg.label_session(mouse, eid, models)
            if not r.startswith(('ok', 'cached')):
                return dict(row, status=f'labels: {r}'[:200], seconds=time.time() - t0)
        ms = wseg._mean_speed_one(mouse, eid)
        MS.mkdir(parents=True, exist_ok=True)
        (ms if ms is not None else pd.DataFrame(columns=['eid', 'movement', 'mean_speed'])).to_parquet(
            MS / f'{eid}.pqt')
        et = wseg._epoch_times_one(mouse, eid)
        (W / 'epoch_times').mkdir(parents=True, exist_ok=True)
        pd.DataFrame([et] if et else []).to_parquet(W / 'epoch_times' / f'{eid}.pqt')
        status = 'ok'
    except BaseException as e:                       # incl. MemoryError from the address-space limit
        status = f'error: {type(e).__name__}: {e}'[:200]
    finally:
        if not had_dm and dm_file.exists():
            dm_file.unlink()
        for f in set(_raw_wheel_files(eid)) - raw_before:
            try:
                f.unlink()
            except OSError:
                pass
    return dict(row, status=status, seconds=time.time() - t0)


def run(n_jobs=12, limit=None, labels=True, log_every=50):
    """Process every session not yet done. Workers take the next session as soon as they are free (no batch barrier);
    results are appended to the log every `log_every` sessions."""
    global LABELS
    LABELS = labels
    from joblib import Parallel, delayed
    S = sessions()
    todo = S[[not _done(m, e) for m, e in zip(S.mouse, S.eid)]]
    if limit:
        todo = todo.iloc[:limit]
    print(f'{len(S)} sessions in the cohort, {len(todo)} to process', flush=True)
    models = {K: wseg.load_model(K)} if labels else {}
    W.mkdir(parents=True, exist_ok=True)
    logf = LOG
    t, buf, n = time.time(), [], 0
    gen = Parallel(n_jobs=n_jobs, return_as='generator_unordered')(
        delayed(process_one)(m, e, models, labels) for m, e in zip(todo.mouse, todo.eid))
    for r in gen:
        buf.append(r); n += 1
        if len(buf) >= log_every or n == len(todo):
            log = pd.DataFrame(buf).assign(time=pd.Timestamp.now())
            if logf.exists():
                log = pd.concat([pd.read_parquet(logf), log], ignore_index=True)
            log.to_parquet(logf)
            el = (time.time() - t) / 60
            print(f'{n}/{len(todo)}  {el:.0f} min  ({n / max(el, 1e-9):.1f} / min)  last {len(buf)}: '
                  f'{pd.Series([x["status"][:20] for x in buf]).value_counts().to_dict()}', flush=True)
            buf = []
    return pd.read_parquet(logf) if logf.exists() else None


def load_mean_speeds():
    return pd.concat([pd.read_parquet(f) for f in MS.glob('*.pqt')], ignore_index=True)


def load_epoch_times():
    return pd.concat([pd.read_parquet(f) for f in (W / 'epoch_times').glob('*.pqt')], ignore_index=True)


if __name__ == '__main__':
    a = sys.argv
    nj = int(a[a.index('--n-jobs') + 1]) if '--n-jobs' in a else 12
    lim = int(a[a.index('--limit') + 1]) if '--limit' in a else None
    run(nj, lim, labels='--no-labels' not in a)

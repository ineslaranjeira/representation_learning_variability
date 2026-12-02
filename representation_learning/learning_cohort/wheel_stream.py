"""
Wheel movements for the BWM learning cohort, streamed session by session (representation_learning/learning_cohort/).

Per training session (session_ok, mouse in a descriptive group: learner / nonlearner / promoted_near):
    1. wheel + trials from Alyx -> 200 Hz design matrix and trials file   (wheel_design_matrices.process, into the
       same training_wheel_200Hz folder the 102-mouse cohort uses)
    2. fixed-threshold movement intervals + movement shapes                (wheel_segmentation.cache_one)
    3. labels with the existing K = 15 model                               (wheel_segmentation.label_session)
    4. per-movement mean speed and per-session epoch times                 -> OUT/wheel/{mean_speed,epoch_times}/
    5. for sessions that were NOT already on disk: delete the design matrix (~7 MB) and the raw wheel files ONE
       downloaded (~7 MB); the trials file, intervals, shapes and labels stay (~1.4 MB per session).

Sessions of the original 102-mouse cohort are already processed and are skipped unless something is missing.
Progress: OUT/wheel/log.pqt (one row per session, appended per batch).

    python wheel_stream.py [--n-jobs 8] [--limit N]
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
for _d in (RL / 'wheel_segmentation', RL):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                       # noqa: E402
import wheel_segmentation as wseg         # noqa: E402

W = co.OUT / 'wheel'
K = 15


def sessions():
    """(mouse, eid, date, lab, group) of every training session to process."""
    M = pd.read_parquet(co.OUT / 'mouse_table.pqt')
    Q = pd.read_parquet(co.OUT / 'session_table.pqt')
    use = M.index[M.use_descriptive]
    s = Q[Q.subject.isin(use) & Q.session_ok][['subject', 'eid', 'date', 'lab']].rename(columns={'subject': 'mouse'})
    return s.merge(M[['group']], left_on='mouse', right_index=True).sort_values(['mouse', 'date']).reset_index(drop=True)


def _done(mouse, eid):
    return ((wseg.LABEL_DIR / f'labels_{eid}_{mouse}.pqt').exists() and (W / 'mean_speed' / f'{eid}.pqt').exists()
            and (W / 'epoch_times' / f'{eid}.pqt').exists())


def _raw_wheel_files(eid):
    from one.api import ONE
    try:
        p = ONE(mode='remote').eid2path(eid)
    except Exception:
        return []
    return list((p / 'alf').glob('**/_ibl_wheel.*')) if p is not None else []


def process_one(mouse, eid, models):
    import warnings
    warnings.filterwarnings('ignore')
    import wheel_design_matrices as wdm
    t0 = time.time()
    row = dict(mouse=mouse, eid=eid)
    if _done(mouse, eid):
        return dict(row, status='cached', seconds=0.)
    dm_file = wseg.ws.DM_TRAINING / f'design_matrix_{eid}_{mouse}'
    had_dm = wseg.ws._dm_path(mouse, eid) is not None and \
        any((d / f'design_matrix_{eid}_{mouse}').exists() for d in (wseg.ws.DM_TRAINING, wseg.ws.DM_STAGES))
    raw_before = set(_raw_wheel_files(eid))
    try:
        if not wseg.has_shapes(mouse, eid):
            if not had_dm:
                wdm.OUT_DIR = wseg.ws.DM_TRAINING            # set inside the worker (joblib re-imports modules)
                r = wdm.process(mouse, eid)
                if r['status'] not in ('ok', 'exists'):
                    return dict(row, status=r['status'][:200], seconds=time.time() - t0)
            r = wseg.cache_one(mouse, eid)
            if not r.startswith(('ok', 'cached')):
                return dict(row, status=f'shapes: {r}'[:200], seconds=time.time() - t0)
        r = wseg.label_session(mouse, eid, models)
        if not r.startswith(('ok', 'cached')):
            return dict(row, status=f'labels: {r}'[:200], seconds=time.time() - t0)
        ms = wseg._mean_speed_one(mouse, eid)
        (W / 'mean_speed').mkdir(parents=True, exist_ok=True)
        (ms if ms is not None else pd.DataFrame(columns=['eid', 'movement', 'mean_speed'])).to_parquet(
            W / 'mean_speed' / f'{eid}.pqt')
        et = wseg._epoch_times_one(mouse, eid)
        (W / 'epoch_times').mkdir(parents=True, exist_ok=True)
        pd.DataFrame([et] if et else []).to_parquet(W / 'epoch_times' / f'{eid}.pqt')
        status = 'ok'
    except Exception as e:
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


def run(n_jobs=8, limit=None, batch=96):
    from joblib import Parallel, delayed
    S = sessions()
    todo = S[[not _done(m, e) for m, e in zip(S.mouse, S.eid)]]
    if limit:
        todo = todo.iloc[:limit]
    print(f'{len(S)} sessions in the cohort, {len(todo)} to process', flush=True)
    models = {K: wseg.load_model(K)}
    W.mkdir(parents=True, exist_ok=True)
    logf = W / 'log.pqt'
    t = time.time()
    for i in range(0, len(todo), batch):
        b = todo.iloc[i:i + batch]
        res = Parallel(n_jobs=n_jobs)(delayed(process_one)(m, e, models) for m, e in zip(b.mouse, b.eid))
        log = pd.DataFrame(res).assign(time=pd.Timestamp.now())
        if logf.exists():
            log = pd.concat([pd.read_parquet(logf), log], ignore_index=True)
        log.to_parquet(logf)
        n = i + len(b)
        print(f'{n}/{len(todo)}  {(time.time() - t) / 60:.0f} min  last batch: '
              f'{pd.Series([r["status"][:20] for r in res]).value_counts().to_dict()}', flush=True)
    return pd.read_parquet(logf) if logf.exists() else None


def load_mean_speeds():
    return pd.concat([pd.read_parquet(f) for f in (W / 'mean_speed').glob('*.pqt')], ignore_index=True)


def load_epoch_times():
    return pd.concat([pd.read_parquet(f) for f in (W / 'epoch_times').glob('*.pqt')], ignore_index=True)


if __name__ == '__main__':
    a = sys.argv
    nj = int(a[a.index('--n-jobs') + 1]) if '--n-jobs' in a else 8
    lim = int(a[a.index('--limit') + 1]) if '--limit' in a else None
    run(nj, lim)

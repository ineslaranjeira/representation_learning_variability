"""
Encoder resolution of the training sessions, from the RAW ALF wheel position (not the interpolated 200 Hz design
matrix). Every position change of a quadrature encoder is a whole number of counts; the count size tells the decoding:
X1 = 2*pi/1024 rad, X2 = 2*pi/2048, X4 = 2*pi/4096. Per session: all non-zero position steps in units of an X4 count;
X1 data have every step a multiple of 4, X2 a multiple of 2, X4 anything.

Sample (stratified): for every mouse of the 401-mouse wheel cohort its first training session and one random later
one, plus every session of the 102-mouse cohort whose stored Alyx intervals were cut with X4 thresholds or match
neither (alyx_interval_check.csv), up to 120 of each. Wheel files downloaded only for this check are deleted again.

Positive control (--x4-reference): the same measurement on 12 random brain-wide-map ephys sessions (FPGA, extracted at
X4): there every step is exactly 1 X4 unit, so an X4 training session would be unmistakable.

    python encoder_resolution_check.py [--n-jobs 4]   -> data/training/learning_cohort/wheel/encoder_check.pqt
    python encoder_resolution_check.py --x4-reference -> data/training/learning_cohort/wheel/encoder_check_x4_reference.pqt

Result 2026-12-06 (978 sessions, 401 mice): no training session has a single 1-unit step (no X4); 920 are pure X1;
58 (Dec 2018 - Jun 2020; 45 Mainen, 9 Zador, 4 Witten) are X1 with 0.01-5 % half-count (2-unit) steps. The 12 ephys
references: 100 % 1-unit steps.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('TQDM_DISABLE', '1')
import sys, pathlib, time, argparse
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview', HERE):
    sys.path.insert(0, str(_d))
import cohort as co, wheel_cohort as wc, wheel_segmentation as wseg
OUT = co.OUT / 'wheel' / 'encoder_check.pqt'
X4 = 2 * np.pi / 4096


def sample(seed=0):
    rng = np.random.default_rng(seed)
    c = wc.cohort().sort_values(['mouse', 'order'])
    rows = []
    for m, g in c.groupby('mouse'):
        rows.append({**g.iloc[0].to_dict(), 'why': 'first'})
        if len(g) > 1:
            rows.append({**g.iloc[rng.integers(1, len(g))].to_dict(), 'why': 'random later'})
    S = pd.DataFrame(rows)[['mouse', 'eid', 'date', 'order', 'stage', 'lab', 'why']]
    A = pd.read_csv(wseg.OUT_DIR / 'alyx_interval_check.csv')       # 102-mouse cohort (wheel_segmentation default dir)
    for cls in ('X4', 'neither'):
        a = A[A.cls == cls]
        a = a.sample(min(120, len(a)), random_state=seed)
        S = pd.concat([S, a.assign(why=f'alyx {cls}-cut', lab=a.mouse.map(c.groupby('mouse').lab.first()))[
            ['mouse', 'eid', 'd', 'order', 'stage', 'lab', 'why']].rename(columns={'d': 'date'})])
    S = S.drop_duplicates('eid')
    A2 = A.set_index('eid').cls
    S['alyx_cls'] = S.eid.map(A2)
    return S.reset_index(drop=True)


def one_session(r):
    import warnings; warnings.filterwarnings('ignore')
    from one.api import ONE
    one = ONE(base_url='https://alyx.internationalbrainlab.org')
    row = dict(eid=r['eid'])
    try:
        p = one.eid2path(r['eid'])
        before = set((p / 'alf').glob('**/_ibl_wheel.*')) if p is not None and (p / 'alf').exists() else set()
        pos = np.asarray(one.load_dataset(r['eid'], '_ibl_wheel.position.npy', collection='alf'), float)
        after = set((p / 'alf').glob('**/_ibl_wheel.*')) if p is not None and (p / 'alf').exists() else set()
        for f in after - before:
            try: f.unlink()
            except OSError: pass
        d = np.diff(pos[np.isfinite(pos)]); d = d[np.abs(d) > 1e-9]
        q = np.abs(d) / X4
        whole = np.abs(q - np.round(q)) < .05
        qi = np.round(q[whole]).astype(int)
        row.update(n_steps=len(d), frac_whole_x4=whole.mean() if len(d) else np.nan,
                   frac_mult4=(qi % 4 == 0).mean() if len(qi) else np.nan,
                   frac_mult2=(qi % 2 == 0).mean() if len(qi) else np.nan,
                   min_step_x4=q.min() if len(q) else np.nan, status='ok')
    except Exception as e:
        row['status'] = f'error: {type(e).__name__}: {e}'[:200]
    return row


def x4_reference(n=12, seed=0):
    """Positive control: brain-wide-map ephys sessions (X4)."""
    from one.api import ONE
    one = ONE(base_url='https://alyx.internationalbrainlab.org')
    eids = [str(x) for x in one.search(projects='brainwide', task_protocol='ephys', datasets='_ibl_wheel.position.npy')]
    rows = []
    for eid in np.random.default_rng(seed).choice(eids, n, replace=False):
        r = one_session({'eid': eid})
        info = one.alyx.rest('sessions', 'read', id=eid)
        rows.append(dict(r, subject=info['subject'], date=info['start_time'][:10], lab=info['lab']))
    out = pd.DataFrame(rows)
    out.to_parquet(OUT.with_name('encoder_check_x4_reference.pqt'))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n-jobs', type=int, default=4)
    ap.add_argument('--x4-reference', action='store_true'); a = ap.parse_args()
    if a.x4_reference:
        print(x4_reference()[['subject', 'date', 'lab', 'frac_mult4', 'min_step_x4']].to_string()); sys.exit()
    from joblib import Parallel, delayed
    S = sample()
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=['eid'])
    todo = S[~S.eid.isin(done.eid)]
    print(f'{len(S)} sessions in the sample, {len(todo)} to do', flush=True)
    for i in range(0, len(todo), 40):
        t0 = time.time()
        res = Parallel(n_jobs=a.n_jobs)(delayed(one_session)(r) for r in todo.iloc[i:i + 40].to_dict('records'))
        done = pd.concat([done, pd.DataFrame(res)], ignore_index=True)
        done.to_parquet(OUT)
        print(f'{min(i + 40, len(todo))}/{len(todo)} ({time.time() - t0:.0f} s)', flush=True)
    R = S.merge(done, on='eid')
    R.to_parquet(OUT.with_name('encoder_check_annotated.pqt'))
    ok = R[R.status == 'ok']
    ok = ok.assign(enc=np.where(ok.frac_mult4 > .99, 'X1', np.where(ok.frac_mult2 > .99, 'X2', 'X4')))
    print(ok.groupby('why').enc.value_counts().unstack(fill_value=0).to_string())
    print(ok.groupby('lab').enc.value_counts().unstack(fill_value=0).to_string())
    print('errors:', (R.status != 'ok').sum())

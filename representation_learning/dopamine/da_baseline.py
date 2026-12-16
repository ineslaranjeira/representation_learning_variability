"""
Pre-stimulus dopamine, movement and performance, training days 1-5, in the Bougrova and Pan datasets, with the same
per-trial table as the arousal neuromodulators (arousal_nm/nm_arousal.trial_table) (6_baseline_bougrova_pan.ipynb).

    Store(name)        a per-eid file store with the loaders nm_arousal needs (trials, wheel, photometry, signal)
                       'bougrova': files downloaded to dopamine_cohort/alf (fetch_bougrova); 470 + 415 + valid, so the
                                   'slow' signal is isosbestic-corrected as for the arousal neuromodulators
                       'pan':      the Pan download (panvazquez.DATA/alf); 'include' flags good samples. The released
                                   signal is treated as 470 only (dopamine notes: no usable isosbestic), so both
                                   signals are 470 ΔF/F: 'fast' 60 s window, 'slow' 300 s window, not 415-corrected
    fetch_bougrova()   trials (all training sessions) + wheel + photometry (days 1-5) of the 2025-26 Bougrova mice
    sessions(name)     nm_arousal trial tables + propensity for days 1-5, cached in OUT / baseline_<name>_*.pqt
    speed(name)        per mouse: days to the learning milestone (Bougrova: 25 % contrast, as the other Mainen mice;
                       Pan: 75 % easy, as the Pan notebooks — Pan training has no contrast staging) + standard flag
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE, HERE / 'pan', HERE.parent / 'arousal_nm'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import nm_data as nd            # noqa: E402
import nm_arousal as na         # noqa: E402
import da_behaviour as db       # noqa: E402
import panvazquez as pv         # noqa: E402

OUT = db.OUT
ALF_B = OUT / 'alf'


class Store:
    def __init__(self, name):
        self.name = name
        self.alf = ALF_B if name == 'bougrova' else pv.DATA / 'alf'

    def trials(self, eid):
        return pd.read_parquet(self.alf / eid / '_ibl_trials.table.pqt')

    def wheel(self, eid):
        a = self.alf / eid
        return dict(timestamps=np.load(a / '_ibl_wheel.timestamps.npy'), position=np.load(a / '_ibl_wheel.position.npy'))

    def photometry(self, eid):
        a = self.alf / eid
        return pd.read_parquet(a / 'photometry.signal.pqt'), pd.read_parquet(a / 'photometryROI.locations.pqt')

    def signal(self, eid, method='paper', window_s=60.):
        if self.name == 'pan':
            method = 'paper'
        sig, roi = self.photometry(eid)
        return nd.signal(eid, method=method, window_s=window_s, loaded=(sig, roi, self.trials(eid)))


def fetch_bougrova():
    s = db.sessions()
    s = s[s.cohort == '2025-26']
    F = nd.file_records(subjects=sorted(s.subject.unique()), f=OUT / 'bougrova_files.pqt')
    print('trials', nd.fetch(s.eid, ['_ibl_trials.table.pqt'], records=F, alf=ALF_B))
    print('wheel + photometry days 1-5', nd.fetch(s[s.day <= 5].eid, nd.NAMES[1:], records=F, alf=ALF_B))


def _sessions_table(name):
    if name == 'bougrova':
        s = db.sessions()
        s = s[(s.cohort == '2025-26') & (s.day <= 5)].rename(columns={'subject': 'subject'})
        return s[['eid', 'subject', 'day']]
    s = pv.sessions()
    s = s[(s.group == 'paper') & (s.training_day <= 5)]
    return s.rename(columns={'training_day': 'day'})[['eid', 'subject', 'day']]


def sessions(name, overwrite=False, n_jobs=8):
    fs = [nd.OUT.parent / 'dopamine_cohort' / f'baseline_{name}_{n}.pqt' for n in ('trials', 'propensity', 'errors')]
    if all(f.exists() for f in fs[:2]) and not overwrite:
        return tuple(pd.read_parquet(f) for f in fs)
    from joblib import Parallel, delayed
    st = Store(name)
    S = _sessions_table(name)
    S = S[[all((st.alf / e / n).exists() for n in ('photometry.signal.pqt', '_ibl_wheel.position.npy', '_ibl_trials.table.pqt'))
           for e in S.eid]]
    res = Parallel(n_jobs=n_jobs)(delayed(na._one)(r, st) for r in S.itertuples())
    T = pd.concat([a for a, _, _ in res if a is not None], ignore_index=True)
    P = pd.DataFrame([b for _, b, _ in res if b is not None])
    E = pd.DataFrame([c for _, _, c in res if c is not None] or [dict(eid=None, error=None)])
    for f, x in zip(fs, (T, P, E)):
        x.to_parquet(f)
    return T, P, E


def speed(name):
    if name == 'bougrova':
        M = db.milestones()
        M = M[M.cohort == '2025-26']
        return pd.DataFrame(dict(days=M.days_to_c25, reached=M.c25.notna(), censored=M.stopped, standard=True,
                                 target=M.target))
    D = pv.day_table()
    d75 = D[(D.perf_easy >= .75) & (D.n_trials >= 100)].groupby('subject').day.min()
    subs = pv.sessions().query("group == 'paper'").subject.unique()
    return pd.DataFrame(dict(days=(d75 - 1).reindex(subs), reached=d75.reindex(subs).notna(), censored=False,
                             standard=True), index=subs)

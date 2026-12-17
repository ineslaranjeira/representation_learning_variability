"""
Task settings as covariates of training: stimulus gain, reward size, rig software (analysis in
5_gain_reward_rig.ipynb). One row per training session, from the session's `_iblrig_taskSettings.raw.json`.

What the rig does (iblrig source, checked 2026-12-15):
    gain        wheel -> stimulus, azimuth degrees per mm of wheel. With ADAPTIVE_GAIN (on in every training protocol
                seen so far) a session starts at AG_INIT_VALUE = 8 and drops to 4 (AG_MIN_VALUE / STIM_GAIN) once the
                PREVIOUS session had >= 200 trials.
                  iblrig <= 7 (adaptive.init_stim_gain): decided from the previous session alone, so a later session
                  with < 200 trials sends the gain back to 8. The applied value is saved as STIM_GAIN.
                  iblrig 8 (choiceworld.get_subject_training_info): > 200 responded trials in the previous session ->
                  STIM_GAIN (4); otherwise the previous ADAPTIVE_GAIN_VALUE is kept, so once at 4 it stays 4. The
                  applied value is saved as ADAPTIVE_GAIN_VALUE; STIM_GAIN is the target (4), not the applied value.
                The response threshold is fixed in visual degrees (stimulus from +-35 deg to the centre), so in wheel
                units it scales with 1 / gain: ~0.14 rad at gain 8, ~0.28 rad at gain 4 (wheel radius 31 mm). Halving
                the gain doubles the wheel turn needed to respond.
    reward      ADAPTIVE_REWARD: starts at 3 uL; after a session with >= 200 trials, 0.1 uL less, down to 1.5 uL;
                0.1 uL more when the previous session's water was below weight / 25 mL. Applied value saved as
                REWARD_AMOUNT (<= 7) / ADAPTIVE_REWARD_AMOUNT_UL (8). The trials table's rewardVolume is the delivered
                volume and is the better measure where it exists.

    fetch(eids)            downloads the settings files without Alyx REST queries (ONE local cache -> flatiron URLs,
                           so no rate limit); sessions missing from the cache (newer than it) go through ONE remote.
                           Files kept in OUT/task_settings/<eid>.json
    parse(eid)             the fields used here + `gain` (applied) and `reward_ul` (applied)
    settings_table(eids)   parse() for many sessions. Cached per call name
"""
import sys
import json
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent / 'learning_cohort', HERE.parent / 'learning_overview'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import cohort as co                     # noqa: E402

OUT = co.OUT.parent / 'metadata_covariates'
SET_DIR = OUT / 'task_settings'
FIELDS = ['PYBPOD_PROTOCOL', 'PYBPOD_BOARD', 'IBLRIG_VERSION', 'IBLRIG_VERSION_TAG', 'STIM_GAIN', 'ADAPTIVE_GAIN',
          'ADAPTIVE_GAIN_VALUE', 'AG_INIT_VALUE', 'AG_MIN_VALUE', 'REWARD_AMOUNT', 'REWARD_AMOUNT_UL', 'ADAPTIVE_REWARD',
          'ADAPTIVE_REWARD_AMOUNT_UL', 'REWARD_TYPE', 'QUIESCENT_PERIOD', 'ITI_CORRECT', 'ITI_ERROR',
          'FEEDBACK_CORRECT_DELAY_SECS', 'FEEDBACK_ERROR_DELAY_SECS', 'RESPONSE_WINDOW', 'STIM_SIGMA', 'STIM_FREQ',
          'SUBJECT_WEIGHT', 'NTRIALS']


def _one_local():
    from one.api import ONE
    return ONE(base_url='https://alyx.internationalbrainlab.org', mode='local', silent=True)


def fetch(eids, n_threads=16, remote=True):
    """Download the settings json of each eid into SET_DIR/<eid>.json (skips those already there). Returns the eids
    that could not be fetched."""
    SET_DIR.mkdir(parents=True, exist_ok=True)
    eids = [str(e) for e in eids if not (SET_DIR / f'{e}.json').exists()]
    if not eids:
        return []
    one = _one_local()
    D = one._cache['datasets']
    m = D[D.rel_path.str.endswith('_iblrig_taskSettings.raw.json')]
    m = m[m.index.get_level_values(0).astype(str).isin(eids)]
    m = m[~m.index.get_level_values(0).duplicated(keep='first')]     # one file per session (first collection)
    from concurrent.futures import ThreadPoolExecutor
    from one.webclient import http_download_file
    par = one.alyx._par
    tmp = SET_DIR / '_tmp'; tmp.mkdir(exist_ok=True)

    def get(k):
        eid = m.index[k][0]
        url = one.record2url(m.iloc[[k]])[0]
        for attempt in range(3):                                      # flatiron connections time out now and then
            try:
                f = http_download_file(url, target_dir=tmp, username=par.HTTP_DATA_SERVER_LOGIN,
                                       password=par.HTTP_DATA_SERVER_PWD, silent=True, clobber=True)
                pathlib.Path(f).rename(SET_DIR / f'{eid}.json')
                return True
            except Exception:
                import time
                time.sleep(5 * (attempt + 1))
        return False

    with ThreadPoolExecutor(n_threads) as pool:
        list(pool.map(get, range(len(m))))
    missing = [e for e in eids if not (SET_DIR / f'{e}.json').exists()]
    if missing and remote:                                            # newer than the local cache: remote, slow
        from one.api import ONE
        rem = ONE(base_url='https://alyx.internationalbrainlab.org', silent=True)
        for e in missing:
            for col in ('raw_behavior_data', 'raw_task_data_00'):
                try:
                    d = rem.load_dataset(e, '_iblrig_taskSettings.raw.json', collection=col)
                    json.dump(d, open(SET_DIR / f'{e}.json', 'w'))
                    break
                except Exception:
                    continue
    return [e for e in eids if not (SET_DIR / f'{e}.json').exists()]


def _version(d):
    v = d.get('IBLRIG_VERSION') or d.get('IBLRIG_VERSION_TAG') or ''
    try:
        return int(str(v).split('.')[0])
    except ValueError:
        return np.nan


def parse(eid):
    f = SET_DIR / f'{eid}.json'
    if not f.exists():
        return dict(eid=str(eid))
    d = json.load(open(f))
    row = {k.lower(): d.get(k) for k in FIELDS}
    major = _version(d)
    row.update(eid=str(eid), rig_major=major,
               rig_version=str(d.get('IBLRIG_VERSION') or d.get('IBLRIG_VERSION_TAG') or ''))
    if major >= 8:
        row['gain'] = d.get('ADAPTIVE_GAIN_VALUE') if d.get('ADAPTIVE_GAIN') and d.get('ADAPTIVE_GAIN_VALUE') else d.get('STIM_GAIN')
        row['reward_ul'] = d.get('ADAPTIVE_REWARD_AMOUNT_UL') or d.get('REWARD_AMOUNT_UL')
    else:
        row['gain'] = d.get('STIM_GAIN')
        row['reward_ul'] = d.get('REWARD_AMOUNT')
    for k in ('stim_gain', 'adaptive_gain_value', 'gain', 'reward_ul', 'reward_amount', 'reward_amount_ul', 'subject_weight',
              'quiescent_period', 'ag_init_value', 'ag_min_value'):
        row[k] = pd.to_numeric(row.get(k), errors='coerce')
    for k in ('adaptive_gain', 'adaptive_reward'):
        row[k] = None if row.get(k) is None else bool(row[k])
    return row


def settings_table(eids, name, overwrite=False):
    f = OUT / f'task_settings_{name}.pqt'
    if f.exists() and not overwrite:
        return pd.read_parquet(f)
    T = pd.DataFrame([parse(e) for e in eids])
    for c in T.columns:
        if T[c].dtype == object:
            T[c] = T[c].astype(str)
    T.to_parquet(f)
    return T

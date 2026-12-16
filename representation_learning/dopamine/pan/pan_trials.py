"""
Pan dataset: trial-by-trial dopamine and the next-trial update, training days 1-5 (3_trial_level.ipynb).

    trial_table(eid, subject, day)   one row per trial: stimulus side / contrast, choice, correct, reaction time
                       (firstMovement - goCue) and response time (response - goCue); per region the feedback response
                       (mean z 0.1-0.6 s after feedback minus mean z -0.3-0 s before it) and the stimulus response
                       (0.1-0.5 s after the go cue minus -0.3-0 s); the next trial's stimulus and choice;
                       repeat = next choice == this choice; next_same = signed contrast of the next stimulus towards the
                       side chosen now (+ = same side, - = other side)
    session_z(df)      z-scores the dopamine and log reaction-time columns within session, so coefficients are
                       within-session (trial-to-trial) effects
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import panvazquez as pv          # noqa: E402
import pan_day0 as p0            # noqa: E402

REG = ['DMS', 'DLS', 'NAcc']


def _window(sig, reg, times, a, b, base=(-.3, 0.)):
    g, P = pv.peri_event(sig, reg, times, pre=.5, post=1.)
    P = np.clip(P, -10, 10)
    return np.nanmean(P[:, (g >= a) & (g <= b)], 1) - np.nanmean(P[:, (g >= base[0]) & (g < base[1])], 1)


def trial_table(eid, subject, day):
    tr = pd.read_parquet(pv.DATA / 'alf' / eid / '_ibl_trials.table.pqt')
    sig = p0.signal_paper(eid, day0=False)
    cL, cR = tr.contrastLeft.fillna(0).to_numpy(), tr.contrastRight.fillna(0).to_numpy()
    side = np.where(cL > 0, 1, np.where(cR > 0, -1, 0))          # IBL convention: +1 left stimulus (choice +1 reports left)
    T = pd.DataFrame(dict(subject=subject, day=day, eid=eid, trial=np.arange(len(tr)), side=side, contrast=cL + cR,
                          choice=tr.choice.to_numpy(), correct=tr.feedbackType.to_numpy() > 0,
                          rt=tr.firstMovement_times.to_numpy() - tr.goCue_times.to_numpy(),
                          resp=tr.response_times.to_numpy() - tr.goCue_times.to_numpy()))
    for reg in REG:
        T[f'{reg}_fb'] = _window(sig, reg, tr.feedback_times.to_numpy(), .1, .6)
        T[f'{reg}_stim'] = _window(sig, reg, tr.goCue_times.to_numpy(), .1, .5)
    T['next_choice'] = T.choice.shift(-1); T['next_side'] = T.side.shift(-1); T['next_contrast'] = T.contrast.shift(-1)
    T['repeat'] = (T.next_choice == T.choice).astype(float)
    T['next_same'] = np.where(T.next_side == T.choice, T.next_contrast, -T.next_contrast)   # towards the side chosen now
    keep = (T.choice != 0) & (T.next_choice != 0) & T.next_choice.notna() & (T.rt > 0) & (T.rt < 60)
    return T[keep].reset_index(drop=True)


def session_z(T):
    T = T.copy()
    T['log_rt'] = np.log(T.rt)
    cols = [c for c in T.columns if c.endswith('_fb') or c.endswith('_stim')] + ['log_rt']
    for c in cols:
        g = T.groupby(['eid', 'correct'])[c] if c.endswith('_fb') else T.groupby('eid')[c]
        T[f'z_{c}'] = (T[c] - g.transform('mean')) / g.transform('std')
    return T

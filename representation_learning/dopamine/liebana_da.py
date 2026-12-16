"""
Lak-lab dataset (Liebana et al. 2025): early dopamine responses vs learning speed, and the reward-vs-error restart
proxy (7_liebana_reward_da.ipynb).

Photometry: figshare 28877912 data.zip ->
long_term_learning_dataset_preprocessed_photometry_zscore_akam_corrected_with_timewarped_stimulusOnset_outcome_-0.5_1_all.csv
(the authors' preprocessing: isosbestic-corrected, z-scored), saved as photometry_stim_outcome.pqt with the stimulus-
and outcome-aligned columns (-0.5 to 1 s, 100 samples each) and the trial / region columns. One row per trial x fibre.
Regions: DLS, aDMS, pDMS (standard-protocol DAP mice), NAc and VTA (mostly shaped ALK / MMM mice); 'maybe' = the
authors' flag (yes for ~2.5 % of rows; kept, checked separately).

    trials()      photometry rows joined to the behaviour table (liebana.load): mouse, day, area, hemisphere, stimulus
                  side, contra (stimulus on the side opposite the fibre), correct, first attempt; per row: reward / error
                  response = mean 0.1-0.6 s after the outcome minus -0.3-0 s; stimulus response = mean 0.1-0.4 s after
                  the stimulus minus -0.3-0 s (z)
    restart_proxy(B)   per mouse x day: the next trial's still-wait elongation (stimulus onset - trial start - planned
                  wait: the wheel moved during the wait) after a rewarded vs an unrewarded trial. The release has no
                  continuous wheel, so this stands in for the BWM restart effect (movement sooner after reward), at the
                  next trial's wait rather than 0.6-2.5 s after the outcome
"""
import pathlib
import numpy as np
import pandas as pd
import liebana as lb

F = lb.DATA / 'photometry_stim_outcome.pqt'


def _cols(X, prefix):
    c = [k for k in X if k.startswith(prefix)]
    return c, np.array([float(k[len(prefix):]) for k in c])


def trials():
    X = pd.read_parquet(F)
    X['trialNumber'] = pd.to_numeric(X.trialNumber).astype(int)
    B = lb.load()
    X = X.merge(B[['expRef', 'trialNumber', 'mouse', 'day', 'protocol', 'contrastLeft', 'contrastRight', 'correct',
                   'first_att', 'nogo', 'rt']], on=['expRef', 'trialNumber'], how='inner')
    X['hemi'] = X.region.str.split().str[0].str.lower()
    X['area'] = X.region.str.split().str[1]
    X['stim_side'] = np.where(X.contrastLeft.fillna(0) > 0, 'left', np.where(X.contrastRight.fillna(0) > 0, 'right', 'none'))
    X['contra'] = np.where(X.stim_side == 'none', np.nan, (X.stim_side != X.hemi).astype(float))
    X['c'] = X.contrastLeft.fillna(0) + X.contrastRight.fillna(0)
    fo, to = _cols(X, 'fOutcome'); fs, ts = _cols(X, 'fStimulusOnset')
    O, S = X[fo].to_numpy(float), X[fs].to_numpy(float)
    X['out_resp'] = O[:, (to >= .1) & (to <= .6)].mean(1) - O[:, (to >= -.3) & (to < 0)].mean(1)
    X['stim_resp'] = S[:, (ts >= .1) & (ts <= .4)].mean(1) - S[:, (ts >= -.3) & (ts < 0)].mean(1)
    X['pre_stim'] = S[:, (ts >= -.5) & (ts < 0)].mean(1)
    X.attrs['t_out'], X.attrs['t_stim'] = to, ts
    return X


def restart_proxy(B=None):
    B = lb.load() if B is None else B
    B = B.sort_values(['session', 'trialNumber']).copy()
    B['next_elong'] = B.groupby('session').elong.shift(-1)
    B = B[~B.nogo & B.next_elong.notna()]
    g = B.groupby(['mouse', 'day', 'correct'])
    R = pd.DataFrame(dict(frac=g.next_elong.apply(lambda x: (x > .2).mean()), mean=g.next_elong.mean(), n=g.size())).unstack('correct')
    out = pd.DataFrame(dict(frac_after_reward=R[('frac', True)], frac_after_error=R[('frac', False)],
                            elong_after_reward=R[('mean', True)], elong_after_error=R[('mean', False)],
                            n_reward=R[('n', True)], n_error=R[('n', False)])).reset_index()
    eps = .01
    out['proxy'] = np.log((out.frac_after_reward + eps) / (out.frac_after_error + eps))   # > 0: moves during the wait more after reward
    return out

"""
Behaviour of the Lak-lab long-term learning dataset (Liebana et al. 2025, Cell; figshare 28877912, data.zip ->
long_term_learning_dataset_preprocessed_behaviour_all.csv), for 3_liebana_behaviour.ipynb.

Task (from the data): Rigbox steering-wheel 2AFC (Burgess et al. 2017). Pre-stimulus still wait (preStimWaitValues,
0.2-0.8 s), stimulus, go cue, wheel response; incorrect trials repeated (repeatNumber > 1); 3 uL sucrose (lowered to
2-2.5 in some sessions); ~35 min / ~275 trials per session.
    standardGrating2AFC   contrasts 0, 0.25, 0.5 from session 1 (no adaptive contrast schedule)   DAP mice
    shapedGrating2AFC     shaped start, then hardC (adds 0.125 and 1)                              ALK / MMM mice (+ DAP039)
No continuous wheel in the release (only peri-stimulus, time-warped traces), so movement propensity comes from the
trial table: trials / min, movement onset after the stimulus, elongation of the still wait, no-go.

    load()               trial table, one row per trial, + mouse, day (date rank), c (|contrast|), first_att (first attempt,
                         not a repeat), rt (choiceStartTime - stimulusOnsetTime), elong (stimulus - trial start -
                         planned wait), correct
    day_table(B)         per mouse x day: n_trials, n_rewards, minutes, acc_easy (first attempts at the highest standard
                         contrast 0.5), rt_median, frac_fast (rt < 1 s), elong_median, frac_elong (> 0.2 s), frac_nogo
    learning_days(D)     per mouse: first day at >= thr correct on 0.5 first attempts (>= 100 trials) for thr in
                         70 / 75 / 80 %, and first day the 3-day running mean reaches 75 %; last day; censored flags
    harrell_c(x, t, event)   concordance of a predictor with time-to-criterion when some mice never reach it
                         (censored at their last day); 0.5 = none, > 0.5 = higher x -> later criterion
"""
import pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parents[2] / 'paper-individuality' / 'data' / 'external' / 'liebana2025'
EASY = 0.5


def load():
    B = pd.read_csv(DATA / 'long_term_learning_dataset_preprocessed_behaviour_all.csv', low_memory=False)
    B['mouse'] = B.expRef.str.split('_').str[-1]
    B['date'] = pd.to_datetime(B.expRef.str[:10])
    B['session'] = B.expRef
    B['day'] = B.groupby('mouse').date.rank(method='dense').astype(int)
    B['c'] = (B.contrastLeft.fillna(0) + B.contrastRight.fillna(0)).round(4)
    B['first_att'] = B.repeatNumber == 1
    B['correct'] = B.feedback.eq('Rewarded')
    B['nogo'] = B.choice.eq('NoGo')
    B['rt'] = B.choiceStartTime - B.stimulusOnsetTime
    B['elong'] = B.stimulusOnsetTime - B.trialStartTime - B.preStimWaitValues
    B['protocol'] = np.where(B.mouse.str.startswith('DAP') & (B.mouse != 'DAP039'), 'standard', 'shaped')
    return B


def day_table(B):
    rows = []
    for (m, d), g in B.groupby(['mouse', 'day']):
        go = ~g.nogo
        e = g[g.first_att & go & (g.c >= EASY - 1e-6) & (g.c <= EASY + 1e-6)]
        mins = 0.
        for _, s in g.groupby('session'):
            mins += (s.trialStartTime.max() - s.trialStartTime.min()) / 60
        rt = g.rt[go & (g.rt > 0) & (g.rt < 60)]
        el = g.elong[g.trialNumber > 1].dropna()
        rows.append(dict(mouse=m, day=d, protocol=g.protocol.iloc[0], session_num=g.sessionNum.min(),
                         phase=g.trainingPhase.mode().iloc[0] if g.trainingPhase.notna().any() else None,
                         n_trials=len(g), n_rewards=int(g.correct.sum()), minutes=mins, acc_easy=e.correct.mean(),
                         n_easy=len(e), rt_median=rt.median(), frac_fast=(rt < 1).mean() if len(rt) else np.nan,
                         elong_median=el.median() if len(el) else np.nan,
                         frac_elong=(el > .2).mean() if len(el) else np.nan, frac_nogo=g.nogo.mean()))
    D = pd.DataFrame(rows)
    D['trials_per_min'] = D.n_trials / D.minutes
    D['rewards_per_min'] = D.n_rewards / D.minutes
    D['duration'] = D.minutes * 60
    return D


def learning_days(D, min_trials=100):
    out = {}
    for m, g in D.sort_values('day').groupby('mouse'):
        ok = g.n_trials >= min_trials
        row = dict(last_day=g.day.max(), protocol=g.protocol.iloc[0], first_session_num=g.session_num.min())
        for thr in (.70, .75, .80):
            hit = g[ok & (g.acc_easy >= thr)].day
            row[f'd{int(thr * 100)}'] = hit.min() if len(hit) else np.nan
        run = g.acc_easy.rolling(3, min_periods=3).mean()
        hit = g.day[run >= .75]
        row['d75_run3'] = hit.min() if len(hit) else np.nan
        out[m] = row
    L = pd.DataFrame(out).T
    for c in ('last_day', 'd70', 'd75', 'd80', 'd75_run3', 'first_session_num'):
        L[c] = pd.to_numeric(L[c])
    return L


def harrell_c(x, t, event):
    """Concordance between x and time-to-criterion t with right censoring (event False = never reached by t).
    Comparable pairs: i reached the criterion before j's time. Concordant if x_i < x_j (lower x -> earlier), i.e.
    C > 0.5 means higher x goes with LATER criterion. Ties in x count 0.5."""
    x, t, e = map(np.asarray, (x, t, event))
    ok = np.isfinite(x) & np.isfinite(t)
    x, t, e = x[ok], t[ok], e[ok].astype(bool)
    num = den = 0.
    for i in range(len(t)):
        if not e[i]:
            continue
        j = t > t[i]
        den += j.sum()
        num += (x[i] < x[j]).sum() + .5 * (x[i] == x[j]).sum()
    return num / den if den else np.nan


def harrell_c_perm(x, t, event, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    c0 = harrell_c(x, t, event)
    x = np.asarray(x)
    null = np.array([harrell_c(rng.permutation(x), t, event) for _ in range(n)])
    return c0, (np.abs(null - .5) >= abs(c0 - .5)).mean()

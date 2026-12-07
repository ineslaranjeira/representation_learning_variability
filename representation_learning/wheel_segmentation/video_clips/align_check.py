"""
Session-wide check of the camera clock against the wheel, to keep only well-aligned videos for the clips
(representation_learning/wheel_segmentation/video_clips/).

For N_CHUNKS chunks of CHUNK_S seconds spread over the session (10 %-90 %), the lag maximising the correlation of
whole-frame motion energy with |wheel speed| (lags +-MAX_LAG s, 10 ms steps). Well aligned = the lag is the same in
every chunk (spread <= 50 ms; a constant offset is corrected in the clip) and the correlation is clearly there
(median r >= .30). Broken camera clocks show up as lags that wander between chunks and r ~ 0.

    python align_check.py [mouse ...]    -> prints one line per mouse, appends to align_check.csv
"""
import sys
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
import clips as cl                              # noqa: E402

N_CHUNKS, CHUNK_S, MAX_LAG, TOP = 8, 40., 3., 100
R_MIN, SPREAD_MAX = .30, .05


def _pixel_me(d, i0, n):
    """(frames-1, pixels) motion energy on an 80 x 64 grid, z-scored per pixel, and its camera times."""
    F = cl._frames(d['video'], i0, n, scale=.0625)
    me = np.abs(np.diff(F, axis=0)).reshape(len(F) - 1, -1)
    me = (me - me.mean(0)) / (me.std(0) + 1e-6)
    return me, d['ct'][i0 + 1:i0 + len(F)]


def chunk_lags(d):
    """Per chunk, the lag (s) maximising the correlation of motion energy in a wheel-related region with |wheel
    speed|. The region (top TOP pixels by correlation with wheel speed) is chosen on the OTHER chunks (leave one
    chunk out), so a chunk's lag is not fitted to its own noise; whole-frame motion energy is too diluted by
    grooming / body movement."""
    ct = d['ct']; vi = cl.video_info(d['video'])
    n = min(vi['n'], len(ct)); fps = 1 / np.median(np.diff(ct))
    tt = np.arange(d['wt'][0], d['wt'][-1], .001)
    sp = np.abs(np.gradient(np.interp(tt, d['wt'], d['wp']), tt)); sp = np.convolve(sp, np.ones(20) / 20, 'same')
    lags = np.arange(-MAX_LAG, MAX_LAG + 1e-6, .01)
    ch = [_pixel_me(d, int(f * n), int(CHUNK_S * fps)) for f in np.linspace(.1, .9, N_CHUNKS)]
    ch = [c for c in ch if len(c[1]) > 100]
    # per chunk and lag: pixel x speed correlation (pixels already z-scored)
    R = []
    for me, t in ch:
        S = np.stack([np.interp(t - L, tt, sp) for L in lags], 1)
        S = (S - S.mean(0)) / (S.std(0) + 1e-9)
        R.append(me.T @ S / len(t))                     # pixels x lags
    out = []
    for c, (me, t) in enumerate(ch):
        Ro = np.mean([R[j] for j in range(len(ch)) if j != c], 0)
        top = np.argsort(Ro, 0)[-TOP:]                   # per lag: best pixels on the other chunks
        k_o = int(np.argmax(np.take_along_axis(Ro, top, 0).mean(0)))
        roi = me[:, top[:, k_o]].mean(1)
        S = np.stack([np.interp(t - L, tt, sp) for L in lags], 1)
        r = np.array([np.corrcoef(roi, S[:, j])[0, 1] for j in range(len(lags))])
        k = int(np.nanargmax(r))
        out.append((t[0], lags[k], r[k], lags[k_o]))
    return pd.DataFrame(out, columns=['t', 'lag', 'r', 'lag_roi']), dict(n_frames=vi['n'], n_times=len(ct))


def assess(mouse, d=None):
    d = d or cl.load(mouse)
    C, info = chunk_lags(d)
    good = C[C.r >= R_MIN]
    spread = (good.lag.max() - good.lag.min()) if len(good) else np.nan
    ok = bool(len(good) >= .75 * len(C) and spread <= SPREAD_MAX and C.r.median() >= R_MIN
              and abs(good.lag.median()) < MAX_LAG - .1)          # lag at the search edge = offset unknown
    return dict(mouse=mouse, **info, frames_match=info['n_frames'] == info['n_times'],
                median_r=round(C.r.median(), 2), lag_ms=round(good.lag.median() * 1000) if len(good) else np.nan,
                lag_spread_ms=round(spread * 1000) if len(good) else np.nan, n_good_chunks=len(good),
                chunks=' '.join(f'{l * 1000:+.0f}/{r:.2f}' for l, r in zip(C.lag, C.r)), aligned=ok)


if __name__ == '__main__':
    import wheel_cohort as wc
    wc.use()
    f = HERE / 'align_check.csv'
    for m in sys.argv[1:] or list(cl.SESSIONS):
        try:
            res = assess(m)
        except Exception as e:
            res = dict(mouse=m, aligned=False, chunks=f'{type(e).__name__}: {e}')
        print(res, flush=True)
        pd.DataFrame([res]).to_csv(f, mode='a', header=not f.exists(), index=False)

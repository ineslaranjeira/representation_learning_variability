"""
Video clips of example mice at the two ends of the wheel "vigor" axis (session-1 PC2, 4_session_wheel_pca):
the left-camera video (full frame) above the wheel position unfolding in time, each wheel movement coloured by its
movement type (K = 15, wheel_cohort.TYPE_NAMES; colours = wheel_cohort.TYPE_COLORS: lightness = mean
speed, teal = smooth / amber = jittery (direction reversals)).

    check(mouse)         video / camera-time / wheel alignment: frame count vs camera times, and the cross-
                         correlation of video motion energy (whole frame) with wheel speed in three 60-s chunks;
                         returns the lag (s, + = video late) and the peak correlation per chunk
    pick_window(mouse)   the 20-s window from the middle of the session (trials 50-250) whose movement-type mix is
                         closest to the whole session's (total-variation distance), with >= 8 labelled movements,
                         both a reward and an error, and local accuracy (20 trials) within .10 of the session's
    render(mouse, ...)   only for videos that pass align_check.py (constant camera offset, corrected); MP4 (H.264, 30 fps, real time) + GIF (15 fps, real time) into figures/video_clips/

Same playback speed for every clip: output frames are sampled at fixed steps of real time (1 / 30 s), the video frame
shown is the one nearest in camera time. Session data come from the ONE cache (fetch.py).

    python clips.py check [mouse ...] | render [mouse ...]
"""
import sys
import pathlib
import subprocess
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
WS = HERE.parent
for _d in (WS, WS.parent / 'learning_cohort'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
from fetch import SESSIONS                     # noqa: E402

OUT = WS / 'figures' / 'video_clips'
WIN_S = 20.0
FPS_MP4, FPS_GIF = 30, 15
SPEED = 1.0                                    # playback speed (1 = real time), same for every clip
INFO = {}                                      # mouse -> dict(PC2, speed group, days) filled by _meta()


def _one():
    from one.api import ONE
    return ONE(base_url='https://alyx.internationalbrainlab.org')


def load(mouse, one=None):
    """-> dict(video path, camera times, wheel t / pos, trials DataFrame, labels DataFrame)."""
    one = one or _one()
    eid = SESSIONS[mouse]
    vid = one.load_dataset(eid, '_iblrig_leftCamera.raw.mp4', collection='raw_video_data', download_only=True)
    ct = one.load_dataset(eid, '_ibl_leftCamera.times.npy', collection='alf')
    w = one.load_object(eid, 'wheel', collection='alf')
    tr = one.load_object(eid, 'trials', collection='alf').to_df()
    import wheel_cohort as wc
    lab = pd.read_parquet(wc.LABEL_DIR / f'labels_{eid}_{mouse}.pqt')
    return dict(eid=eid, video=pathlib.Path(vid), ct=np.asarray(ct, float), wt=np.asarray(w['timestamps'], float),
                wp=np.asarray(w['position'], float), trials=tr, labels=lab)


def _frames(path, i0, n, scale=.25):
    """n grey frames from frame i0, downscaled (for motion energy)."""
    import cv2
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    out = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        out.append(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32))
    cap.release()
    return np.array(out)


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    info = dict(n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=cap.get(cv2.CAP_PROP_FPS),
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def check(mouse, d=None, chunk_s=60.):
    """Alignment of camera times to the wheel: per chunk (start / middle / end of the session), the lag maximising
    the correlation of frame-to-frame motion energy with |wheel speed| (both on the camera-time grid)."""
    d = d or load(mouse)
    vi = video_info(d['video'])
    ct = d['ct']
    res = dict(mouse=mouse, n_frames=vi['n'], n_times=len(ct), fps=round(vi['fps'], 2), size=f"{vi['w']}x{vi['h']}")
    fps = 1 / np.median(np.diff(ct))
    nch = int(chunk_s * fps)
    n = min(vi['n'], len(ct))
    for name, i0 in (('start', int(.1 * n)), ('middle', int(.5 * n)), ('end', int(.85 * n))):
        F = _frames(d['video'], i0, nch)
        if len(F) < 10:
            res[name] = 'no frames'; continue
        me = np.abs(np.diff(F, axis=0)).mean((1, 2))
        t = ct[i0 + 1:i0 + len(F)]
        tt = np.arange(d['wt'][0], d['wt'][-1], .001)
        pos = np.interp(tt, d['wt'], d['wp'])
        sp = np.abs(np.gradient(pos, tt))
        sp = np.convolve(sp, np.ones(20) / 20, 'same')
        lags = np.arange(-1.0, 1.0001, 1 / fps / 2)
        r = [np.corrcoef(me, np.interp(t - L, tt, sp))[0, 1] for L in lags]
        k = int(np.nanargmax(r))
        res[name] = f'lag {lags[k] * 1000:+.0f} ms, r {r[k]:.2f} (r at 0: {r[len(lags) // 2]:.2f})'
    return res


def local_lag(d, t0, half=45.):
    """Camera-clock offset around [t0 - half, t0 + WIN_S + half]: lag (s) maximising the correlation of whole-frame
    motion energy with |wheel speed|; lag < 0 = the video shows a movement before the encoder records it (camera
    times early). The clip uses camera times - lag. On DY_007 the wheel region alone gives the same lag (-170 to
    -200 ms), so it is a clock offset, not the body moving before the wheel."""
    ct = d['ct']; fps = 1 / np.median(np.diff(ct))
    i0 = int(np.searchsorted(ct, t0 - half)); n = int((WIN_S + 2 * half) * fps)
    F = _frames(d['video'], i0, n)
    me = np.abs(np.diff(F, axis=0)).mean((1, 2)); t = ct[i0 + 1:i0 + len(F)]
    tt = np.arange(t0 - half - 2, t0 + WIN_S + half + 2, .001)
    sp = np.abs(np.gradient(np.interp(tt, d['wt'], d['wp']), tt)); sp = np.convolve(sp, np.ones(20) / 20, 'same')
    lags = np.arange(-1., 1.0001, .01)
    r = np.array([np.corrcoef(me, np.interp(t - L, tt, sp))[0, 1] for L in lags])
    k = int(np.nanargmax(r))
    return float(lags[k]), float(r[k]), float(r[100])


def pick_window(mouse, d, k=15, acc_tol=.10):
    """20-s window in trials 50-250 whose movement-type mix is closest to the whole session's (total-variation
    distance), among windows that are also representative in performance: >= 8 labelled movements, at least one
    reward and one error, and accuracy over the 20 surrounding trials within acc_tol of the session's.
    -> (t0, TV distance, n movements, local accuracy, session accuracy)."""
    lab = d['labels']
    lab = lab[~lab.artefact & (lab.trial >= 0)]
    sess = lab[f'c{k}'].value_counts(normalize=True).reindex(range(k), fill_value=0).to_numpy()
    tr = d['trials']
    ok = (tr.feedbackType > 0).to_numpy(float); acc = ok.mean()
    loc = pd.Series(ok).rolling(20, center=True, min_periods=10).mean().to_numpy()
    fb = tr.feedback_times.to_numpy()
    t_lo, t_hi = tr.intervals_0.iloc[min(50, len(tr) - 1)], tr.intervals_0.iloc[min(250, len(tr) - 1)]
    t_hi = min(t_hi, d['ct'][-1] - WIN_S - 1)
    best = None
    for t0 in np.arange(t_lo, t_hi, 2.0):
        inw = (fb >= t0) & (fb <= t0 + WIN_S)
        if not (ok[inw] == 1).any() or not (ok[inw] == 0).any():
            continue
        la = np.nanmean(loc[inw])
        if abs(la - acc) > acc_tol:
            continue
        w = lab[(lab.onset >= t0) & (lab.offset <= t0 + WIN_S)]
        if len(w) < 8:
            continue
        p = w[f'c{k}'].value_counts(normalize=True).reindex(range(k), fill_value=0).to_numpy()
        tv = .5 * np.abs(p - sess).sum()
        if best is None or tv < best[1]:
            best = (t0, tv, len(w), round(la, 2), round(acc, 2))
    return best


def _meta():
    if INFO:
        return INFO
    S = pd.read_csv(HERE / 'session1_pc2.csv') if (HERE / 'session1_pc2.csv').exists() else None
    if S is not None:
        for r in S.itertuples():
            INFO[r.subject] = dict(PC2=r.PC2, q=r.speed_group, days=r.days_to_trained)
    return INFO


def render(mouse, d=None, t0=None, lag=None, k=15, speed=SPEED):
    """Clip of WIN_S seconds from t0 (session time). lag (s): measured video delay, subtracted from camera times."""
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import wheel_cohort as wc
    d = d or load(mouse)
    if t0 is None:
        t0 = pick_window(mouse, d, k)[0]
    if lag is None:                              # session-wide offset from align_check.py; refuse unaligned videos
        A = pd.read_csv(HERE / 'align_check.csv').drop_duplicates('mouse', keep='last').set_index('mouse')
        if mouse not in A.index or not A.loc[mouse, 'aligned']:
            raise ValueError(f'{mouse}: camera clock not verified (run align_check.py)')
        lag = A.loc[mouse, 'lag_ms'] / 1000
        print(f'{mouse}: window {t0:.1f}-{t0 + WIN_S:.1f} s, camera offset {lag * 1000:+.0f} ms (session-wide, r {A.loc[mouse, "median_r"]:.2f})')
    t1 = t0 + WIN_S
    ct = d['ct'] - lag
    tcol = wc.TYPE_COLORS
    # wheel in the window, relative to its start
    m = (d['wt'] >= t0 - .5) & (d['wt'] <= t1 + .5)
    wt, wp = d['wt'][m], d['wp'][m]
    tt = np.arange(t0, t1, .005); pp = np.interp(tt, wt, wp); pp -= pp[0]
    lab = d['labels']; lab = lab[~lab.artefact & (lab.offset > t0) & (lab.onset < t1)]
    col = np.full(len(tt), -1)
    for r in lab.itertuples():
        col[(tt >= r.onset) & (tt <= r.offset)] = getattr(r, f'c{k}')
    tr = d['trials']; tr = tr[(tr.intervals_1 > t0) & (tr.intervals_0 < t1)]
    stim = tr.stimOn_times.fillna(tr.goCue_times).to_numpy(); fb = tr.feedback_times.to_numpy(); ok = (tr.feedbackType > 0).to_numpy()
    meta = _meta().get(mouse, {})
    vi = video_info(d['video'])
    # figure: video on top (full frame), wheel below, legend on the right
    W = 10.4; vh = W * .66 * vi['h'] / vi['w']
    fig = plt.figure(figsize=(W, vh + 2.6), dpi=100, facecolor='white')
    axv = fig.add_axes([0, 2.6 / (vh + 2.6), .66, vh / (vh + 2.6)]); axv.axis('off')
    axw = fig.add_axes([.075, .3 * 2.6 / (vh + 2.6), .58, .52 * 2.6 / (vh + 2.6)])
    axl = fig.add_axes([.67, .02, .32, .96]); axl.axis('off')
    rpc = pd.read_csv(HERE / 'type_pc2_corr.csv').set_index('type').r_PC2
    rnorm = plt.Normalize(-.7, .7); rcmap = plt.get_cmap('RdBu_r')
    sw, tx = [], []
    for i, c in enumerate(range(k)):
        y = .93 - (i + 1) / (k + 4)
        sw.append(axl.add_patch(plt.Rectangle((0, y), .08, .8 / (k + 4), facecolor=tcol[c], alpha=.15, transform=axl.transAxes, lw=0)))
        tx.append(axl.text(.11, y + .4 / (k + 4), f'{c}: {wc.TYPE_NAMES[c]}', fontsize=8, va='center', alpha=.3, transform=axl.transAxes))
        axl.add_patch(plt.Rectangle((.875, y), .12, .8 / (k + 4), facecolor=rcmap(rnorm(rpc[c])), transform=axl.transAxes, lw=0))
        axl.text(.935, y + .4 / (k + 4), f'{rpc[c]:+.2f}', fontsize=7, ha='center', va='center', transform=axl.transAxes,
                 color='w' if abs(rpc[c]) > .45 else 'k')
    axl.text(0, .995, 'movement type\npale slow → dark fast\nteal smooth · amber jittery', fontsize=8.5, va='top', transform=axl.transAxes, weight='bold')
    axl.text(.935, .995, 'r with\nvigor\n(PC2)', fontsize=7.5, ha='center', va='top', transform=axl.transAxes)
    axl.text(0, 2.6 / (k + 4), f"{mouse}\nsession 1 vigor score (PC2) {meta.get('PC2', np.nan):+.1f}\n"
             f"learning speed: {meta.get('q', '?')}, {meta.get('days', np.nan):.0f} days to trained\n"
             f"{'real time' if speed == 1 else 'slowed down'} ({speed:g}× real speed)\nlegend lights up when a type is used;\noutlined = movement in progress", fontsize=9, va='top', transform=axl.transAxes)
    # wheel axes: full trace faint, drawn part coloured
    side = np.where(tr.contrastLeft.notna(), 'left', 'right'); con = tr.contrastLeft.fillna(tr.contrastRight).to_numpy()
    ev_txt = []                                  # (from, to, text, colour) shown over the video
    for s_, f_, o_, sd_, c_ in zip(stim, fb, ok, side, con):
        if np.isfinite(s_) and np.isfinite(f_) and f_ >= t0 and s_ <= t1:
            axw.axvspan(max(s_, t0) - t0, min(f_, t1) - t0, color='0.93', lw=0, zorder=0)
            if t0 <= s_ <= t1:
                axw.axvline(s_ - t0, color='k', lw=1, ls='--')
                axw.text(s_ - t0, 1.13, f"stim {sd_[0].upper()} {c_ * 100:.0f}%", transform=axw.get_xaxis_transform(), fontsize=8, ha='center', va='bottom')
            ev_txt.append((s_, f_, f'stimulus: {sd_}, {c_ * 100:.0f}% contrast', 'k'))
        if np.isfinite(f_) and t0 <= f_ <= t1:
            cc = '#1f6fbf' if o_ else '#c0392b'
            axw.axvline(f_ - t0, color=cc, lw=1.5)
            axw.text(f_ - t0, 1.01, 'reward' if o_ else 'error', transform=axw.get_xaxis_transform(), fontsize=8, ha='center', va='bottom', color=cc, weight='bold')
            ev_txt.append((f_, f_ + .8, 'reward' if o_ else 'error', cc))
    axw.set_xlim(0, WIN_S); pad = .1 * (np.ptp(pp) + 1e-3); axw.set_ylim(pp.min() - pad, pp.max() + pad)
    axw.set_xlabel('time (s)    grey band = stimulus on screen (dashed = onset);  grey trace = not a movement', fontsize=9.5)
    axw.set_ylabel('wheel position (rad)', fontsize=10); axw.spines[['top', 'right']].set_visible(False)
    seg = np.stack([np.c_[tt[:-1] - t0, pp[:-1]], np.c_[tt[1:] - t0, pp[1:]]], 1)
    lc_ = LineCollection([], linewidths=3); axw.add_collection(lc_)
    play = axw.axvline(0, color='k', lw=1)
    img = axv.imshow(np.zeros((vi['h'], vi['w'], 3), np.uint8), aspect='auto')
    ov = axv.text(.02, .97, '', transform=axv.transAxes, fontsize=14, va='top', ha='left', weight='bold',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=.85, lw=0))
    on_t = lab.onset.to_numpy(); off_t = lab.offset.to_numpy(); typ = lab[f'c{k}'].to_numpy()
    cap = cv2.VideoCapture(str(d['video']))
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / (f"{'low' if meta.get('PC2', 0) < 0 else 'high'}PC2_{mouse}" + ('' if speed == 1 else f'_{speed:g}x'))
    fig.canvas.draw()
    wpx, hpx = fig.canvas.get_width_height()
    ff = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{wpx}x{hpx}', '-r', str(FPS_MP4),
          '-i', '-', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(stem) + '.mp4']
    proc = subprocess.Popen(ff, stdin=subprocess.PIPE)
    cur = -1; frame = None
    for j in range(int(WIN_S * FPS_MP4 / speed)):
        t = t0 + j * speed / FPS_MP4
        fi = int(np.clip(np.searchsorted(ct, t), 0, vi['n'] - 1))
        if fi != cur:
            if fi != cur + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok_, fr = cap.read(); cur = fi
            if ok_:
                frame = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        img.set_data(frame)
        n = int(np.searchsorted(tt, t))
        s = seg[:max(n - 1, 0)]; c = col[:max(n - 1, 0)]
        lc_.set_segments(list(s)); lc_.set_color([tcol[x] if x >= 0 else (.72, .72, .72, 1) for x in c])
        play.set_xdata([t - t0, t - t0])
        cur_txt = [(x, cc) for a_, b_, x, cc in ev_txt if a_ <= t <= b_]
        ov.set_text('\n'.join(x for x, _ in cur_txt)); ov.set_color(cur_txt[-1][1] if cur_txt else 'k'); ov.set_visible(bool(cur_txt))
        used = set(typ[on_t <= t]); act = set(typ[(on_t <= t) & (off_t >= t)])
        for c in range(k):
            sw[c].set_alpha(1 if c in used else .15); tx[c].set_alpha(1 if c in used else .3)
            sw[c].set_edgecolor('k' if c in act else 'none'); sw[c].set_linewidth(2.5 if c in act else 0)
            tx[c].set_fontweight('bold' if c in act else 'normal')
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    proc.stdin.close(); proc.wait(); cap.release(); plt.close(fig)
    # GIF from the MP4: 15 fps, same real-time speed, palette for good colours
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(stem) + '.mp4', '-vf',
                    f'fps={FPS_GIF},scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer',
                    str(stem) + '.gif'], check=True)
    return stem, t0


if __name__ == '__main__':
    what, mice = sys.argv[1], sys.argv[2:] or list(SESSIONS)[:6]
    import wheel_cohort as wc
    wc.use()
    for m in mice:
        d = load(m)
        if what == 'check':
            print(check(m, d), pick_window(m, d), flush=True)
        else:
            print(render(m, d), flush=True)

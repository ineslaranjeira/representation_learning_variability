# LD1 vs the representation-learning wheel-movement parameters (proficient sessions)

```
ld1_wheel_params.py                      runs the learning-cohort wheel pipeline (detection -> shapes -> K = 15 labels,
                                         wheel_stream.process_one) on the 260 LD1 sessions, per detector
                                         (WHEEL_DETECTOR=8count|2count), then wheel_cohort.MOVE_PARAMS (restricted to
                                         the task: params_task), feedback_restart.propensity and restart rates
  data/ld1_wheel_params_<det>.pqt          runner output (status, propensity, restart)
  data/ld1_wheel_params_task_<det>.pqt     task-restricted parameters (task_table)
ld1_vs_wheel_movement_params.ipynb       the tests and summary
```

LD1 = `clustering/data_files/mouse_LDA_5_bins_raw_shrink0.5_wmouse_360_02-10-2026` (paper file, via `lab_controls.LDA`).
Shapes / labels / mean speeds / trials of these sessions are written to the learning-cohort folders
(`data/training/...`), keyed by eid. They don't enter the training cohort, which is defined by `wheel_stream.sessions()`.

Result (2026-12-16): movement frequency / propensity is unrelated to LD1. Higher LD1 goes with slower wheel movements
(peak / mean speed r −0.36 to −0.49, survives RT and lab). With the 2-count detector only, it also goes with more short
pauses and faster restarting after rewards vs errors (r +0.47).

## Visualisation

`ld1_movement_distributions.ipynb` (8-count; `_2count.ipynb` = the same run with `WHEEL_DETECTOR=2count`): the
parameters along LD1, and distributions of movement duration, pause, peak / mean speed, reversals, jitter and
monotonic share, overall and per paper epoch, by LD1 group. The per-movement and per-pause tables come from
`ld1_wheel_params.movement_table` (`data/ld1_{movements,pauses,epoch_time}_<det>.pqt`). Figures are saved to
`figures/distributions_<det>/`.

## Detector check

`detector_check.py` + `ld1_detector_check.ipynb` (figures in `figures/detector_check/`): all 260 LD1 sessions are
ephysChoiceWorld with X4 wheel resolution (2 X1 counts = 8 raw steps). The 2-count-only movements are real, small and
slow wheel motion, mostly in the ITI and between trials, and more frequent at high LD1 (r +0.40). 8-count also drops
near-threshold movements, because brainbox's forward-window offset plus the onset shift collapse them below `min_dur`.
2-count bridges 22 % of 8-count pauses, so pause measures differ between detectors.

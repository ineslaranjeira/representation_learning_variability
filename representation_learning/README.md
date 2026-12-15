# Representation learning during IBL training

**Question.** When a mouse learns the IBL task slowly, is the bottleneck learning *what to do* (a
slow value/policy update over states it already represents), or learning *which states exist*
(discovering the task's structure: the stimulus, quiescence, the timing of the trial)?

## Where things stand (October 2026)

Notebooks 0–1 now live in `learning_simulation/`; 2–4 are archived in `archive/representation_learning_v0/` (frozen, superseded by the
learning-cohort folders below; paths fixed so they still run).

| notebook | what it does | main result |
|---|---|---|
| `learning_simulation/0_toy_known_states` | actor-critic agent that is *given* the task states (M1) on a toy task (`toy_task.py`) | learns in ~100 trials, ~100× faster than mice (median ~9,600 training trials). A small learning rate could close the gap, so trial counts alone can't decide between the two accounts |
| `learning_simulation/1_toy_wheel_threshold` | the same agent must respond with the wheel | bad movement execution costs time, not trials; the motor side doesn't explain slow learning in the toy |
| `archive/representation_learning_v0/2_epoch_structure_wheel` | do mice learn *where* in the trial to keep still? (wheel, training sessions) | no selective stillness: violations rise over training while free movement stays flat. The trial start is not signalled, so the only usable clock is time since feedback. Learning-speed groups barely differ |
| `archive/representation_learning_v0/3_choice_strategy` | per-session choice model: stimulus, bias, win-stay / lose-shift | fast and slow learners differ in **when** the stimulus starts to drive choices (onset median 4 vs 13 sessions); most variation in learning speed sits before that onset |
| `archive/representation_learning_v0/4_onset_predictors` | what, in sessions 1–2, predicts that onset | not the debiasing experience loop; **hidden stimulus effects** do (RT depends on contrast, errors are slower) — the stimulus registers before choices follow it |

The modelling sketch has three agents with the same learning rule and different state
representations: **M0** (no structure: all no-stimulus time is one state), **M1** (known structure:
stimulus, plus clocks for time since feedback and since the last movement), **M2** (state discovery: a
tree that splits states when the TD error says a cut matters).

## Why behaviour alone is not enough

All three models learn with the same rule; they differ in *which states the critic values*. Choices
show the policy, one bit per trial, and a slow learning rate and slow state discovery can produce the
same learning curve (notebook 0). Notebooks 2–4 also suggest that what the mouse *does* and what it
*knows* come apart: behaviour shows no selective stillness, and the stimulus affects RT before it
affects choice.

## Proposal: dopamine as a read-out of the critic

If midbrain DA carries the TD error, each DA response is a read-out of the critic's value V(s) at
that moment. That shows which states the mouse distinguishes, separately from what it does. With the
wheel, three tests become possible that behaviour can't run.

1. **The same movement, two contexts.** A wheel movement during quiescence restarts the timer and
   delays reward; the same movement in the ITI costs nothing. If the mouse represents the quiescence
   state (M1-like), a quiescence violation should evoke a negative RPE and a free ITI movement should
   not. Compare movements matched on kinematics, which controls the movement-related DA signal. This
   is the critic-side version of notebook 2: the critic may have learned the structure even though
   behaviour doesn't show it.
2. **The clock.** The only cue that the stimulus is coming is time since feedback. If the mouse uses
   that clock, DA should change systematically with elapsed time, towards the expected trial start.
   The ITI is ~1 s longer after errors, so post-correct vs post-error traces test *which* clock (time
   since feedback, or time to trial start), as the behavioural clock index in notebook 2 does.
3. **The pre-onset phase.** Slow learners spend many sessions with stimulus weight ≈ 0 while hidden
   stimulus effects already exist (notebook 4). Do DA stimulus and feedback responses become
   stimulus-specific *before* choices do? If they do, the representation exists before the policy
   uses it, and learning speed sits in the actor, not in state discovery.

**Formal version:** fit M0/M1/M2-style models to each mouse's DA responses (not its choices) and
compare them, session by session. This is a within-mouse comparison over thousands of trials, so a
handful of mice is enough.

**What it can't do:** with a few mice it shows the mechanism in each of them, but it can't explain
*why* fast and slow learners differ. That needs the ~100-mouse behavioural cohort (notebooks 3–4).

**Caveats:**
- DA-as-RPE is an assumption. VTA is the cleaner RPE signal; SNc carries more movement-related
  activity, which makes test 1 harder and the wheel regressors essential.
- GCaMP is slow (hundreds of ms). Early in training, RTs are long, which helps separate stimulus,
  movement and feedback; late in training they overlap.
- Tests 1 and 2 need the **continuous** trace through the ITI and quiescence. The export in
  `../neuromodulators/pose_qc_hmm_k4/` has only peri-event snippets (−1 to +1 s around stimulus and
  feedback) and no wheel, so it can't be used for this. The continuous signal is on Alyx (below).

## Data availability: DA mice with photometry during training

From `dopamine/da_inventory.py` (Alyx query, 26–27 Oct 2026; outputs `dopamine/da_inventory_mice.csv`,
`dopamine/da_inventory_sessions.csv`). Video and Lightning Pose availability, with video QC, are in
`dopamine/0_data_availability.ipynb`. "With signal" = training sessions with the processed continuous
`alf/photometry/photometry.signal.pqt`; all but a few of these also have the wheel. "First" = the
first training session that has it.

**2025–26 cohort: recorded from the first training session, nearly every session.**

| mouse | target | training sessions | with signal (+ wheel) | first | reached biased |
|---|---|---|---|---|---|
| ZFM-08818 | VTA | 66 | 61 (61) | 1 | yes |
| ZFM-08828 | VTA | 69 | 63 (63) | 1 | yes |
| ZFM-09044 | VTA | 65 | 57 (57) | 1 | yes |
| ZFM-09394 | VTA-r | 16 | 14 (14) | 1 | yes |
| ZFM-08827 | VTA | 65 | 59 (57) | 1 | **no** |
| ZFM-08689 | VTA | 5 | 5 (5) | 1 | no (stopped) |
| ZFM-09139 | SNc | 31 | 30 (30) | 1 | yes |
| ZFM-09140 | SNc | 16 | 15 (15) | 1 | yes |
| ZFM-09343 | SNc-l | 14 | 13 (13) | 1 | yes |
| ZFM-09826 | SNc-r | 27 | 27 (27) | 1 | yes |
| ZFM-09346 | SNc-r | 54 | 51 (51) | 2 | **no** |
| ZFM-09350 | SNc-r | 54 | 51 (51) | 1 | **no** |
| ZFM-09980 | SNc-r | 19 | 14 (14) | 1 | no (recent) |
| ZFM-09983 | SNc-r | 19 | 19 (19) | 1 | no (recent) |

**2021–22 cohort: recorded from session 1–3, but only about half the training sessions.**
ZFM-03447 (VTA, 32/54), ZFM-04026 (VTA, 41/68), ZFM-04022 (SNc, 26/57), ZFM-03448 (SNc, 50/105),
ZFM-04019 (SNc, 15/41), ZFM-03450 (SNc, 19/62). ZFM-08488 and 08554 (VTA, 2025) start only at training
session 13 (7/19 each). ZFM-08551 and the 2018 Dat-Cre mice have no photometry.

**Reading.**
- **VTA, complete from session 1: 4 mice that reached criterion**, spanning fast (ZFM-09394,
  16 sessions) to slow (ZFM-08818/08828/09044, 65–69 sessions), plus **one VTA mouse that never
  reached criterion** (ZFM-08827, 59 recorded sessions). That's enough for the within-mouse
  comparison, and the slow learners have long pre-onset phases, which is what test 3 needs.
- **SNc, complete from session 1:** 4 that reached criterion and 2 long non-learners
  (ZFM-09346/09350), useful as a movement-heavy comparison.
- **DA + wheel counts** (`dopamine/0_data_availability.ipynb`): 22 mice have DA + wheel in training (10 VTA,
  12 SNc; 672 sessions). 14 are covered from training session 1–2 at ≥ 70 % (6 VTA, 8 SNc). Habituation
  sessions have DA in 19 mice (52 sessions) but only the raw encoder log, not an extracted wheel.
- **Video:** every training session with photometry also has the left-camera video, but Lightning Pose
  has been run on only 5–11 sessions per 2025–26 mouse. Video QC (from the collaborators' LP sheet) is
  fine in most sessions; focus failures are the main loss (`dopamine/0_data_availability.ipynb`).
- Not yet checked: signal quality in training sessions (the pose-QC table covers biased/ephys only),
  whether the signal spans the whole session, and the behavioural onset of stimulus use in these
  mice (from their trial tables, as `archive/representation_learning_v0/choice_strategy.py`).

## Next steps

1. Load one complete VTA mouse (e.g. ZFM-08828): continuous signal + wheel + trials for a few early
   and late training sessions, check signal quality and alignment.
2. Compute stimulus-use onset (`archive/representation_learning_v0/choice_strategy.py` / `onset_predictors.py`) for the DA mice, to place
   each session relative to onset.
3. Test 1 (same movement, two contexts) on VTA mice, before and after onset.
4. Simulate what M0/M1/M2 predict for the three DA read-outs with the toy agents, before fitting.

## Index: which question lives where

Folders in this directory, then analyses elsewhere in the repo that answer neighbouring questions (so they are not
redone here).

| folder / file | question | notebooks |
|---|---|---|
| `learning_simulation/` | learning agents. Toy actor-critic on a sketch of the task (`toy_task.py`: M0 / M1 / M2 state representations, given states, wheel threshold); actor-critic agent with eligibility traces on top of `movement_simulation`'s sampler and task, perceiving only stimulus + time since feedback (`learner_sim.py`, imports `movement_sampler` / `task_sim` from `../movement_simulation`) | `0_toy_known_states`, `1_toy_wheel_threshold`, `2_learning_example` (one example at within-trial resolution), `3_mu_long_learning` (only the between-bout pause varied: sessions to criterion and exposure vs efficiency) |
| `dopamine/` | DA photometry during training | `0_data_availability`, `1_learning_progress` |
| `wheel_prototyping/` | (frozen) exploration of wheel-movement segmentations: primitives, proficient shapes, state definitions, learning-curve prototypes on 8–16 mice | `1_`–`12_` |
| `movement_simulation/` | task-agnostic day-1 movement statistics (how often / fast / long / monotonic) vs PC2, learning speed and LD1 (`0`, uses `wheel_cohort.movement_params`); open-loop streams of naive wheel movements with the statistics of real day-1 mice, no task: pauses (bimodal: inside / between bouts) + real movements from the day-1 library reweighted (exponential tilting) to a target speed / length / monotonicity; THETA set per mouse, along session-1 PC2 or learning speed, or one component at a time; validation against each mouse | `0_naive_movement_statistics`, `1_movement_sampler` (`movement_sampler.py`), `2_task_reward_rate` (the training task run on the open-loop streams: reward rate along the four parameters, PC2 and learning speed; `task_sim.py`) |
| `wheel_segmentation/` | final wheel-movement segmentation over learning: interval thresholds, K selection and state variants on the original 102 mice (`0`, `1`, `k_selection.py`); movement types / speed / rate vs learning and learning speed on the full learning cohort (`2`); day-1 movement types per trial epoch → learning speed (`3`); sessions embedded by their per-epoch movement profiles, PCA weighted per mouse × stage (`4`; interactive version in the learning-overview PCA explorer); PLS / LDA on learning speed (quintiles + non-learners) at days 1–3 and per stage (`5`). The 15 movement types described (shapes, properties, epochs, sharedness, training / PC trends, raw examples; `6`); the segmentation illustrated on raw wheel and how much motion the detector leaves out vs PC2 (`7`, `wheel_cohort.missed_motion`). Video clips of PC2-extreme mice with camera-clock screening (`video_clips/`). Expanded learning cohort (401 mice, 9,691 sessions): streaming runner (download → intervals → shapes, `wheel_stream.py`), session QC, pools, K re-selection (K = 15 kept, figures in `figures/k_selection_cohort/`) and labelling of every movement (`wheel_cohort.py`) | `0_alyx_interval_thresholds`, `k_selection.py`, `1_state_variants_learning`, `2_learning_trajectories`, `3_first_session_wheel_predicts_speed`, `4_session_wheel_pca`, `5_supervised_projections_speed`, `6_movement_types_K15`, `7_segmentation_illustrated`, `video_clips/`, `wheel_stream.py`, `wheel_cohort.py` |
| `tensor/` | tensor decomposition of movement states over learning: sessions × perceivable contexts (stimulus on/off × time since feedback × outcome) × states; learning trajectories in component space | `1_tensor_B_coarse`, `2_tensor_B_scaled`, `3_tensor_B_fine` (`tensor_b.py`) |
| `syllables/` | syllable (and wheel-state) use vs learning speed | `syllable_use_vs_learning_speed_by_stage` (overall use per modality × stage: primary), `first_session_syllables_vs_learning_speed` (session 1, + whole-profile PLS), `proficient_movement_vs_learning_speed` (proficient, per trial bin, + wheel states) |
| `speed_prediction/` | predict learning speed from the first training session (wheel movement states × perceivable contexts; lab and task baselines), cross-validated with permutation nulls | `1_session1_prediction`, `2_session1_trial_metrics` (`speed_prediction.py`) |
| `trial_discovery/` | can the trial be recovered from behaviour alone (no task events)? 1: periodicity of the moving / still sequence across learning, compared with the task's own rhythm | `1_periodicity` (`periodicity.py`) |
| `raw_signals/` | raw (unsegmented) signals: how whisking co-varies with wheel, paw and licking (all pairs), within sessions and between mice, across stages; example traces | `movement_coupling` (`raw_signals.py`) |
| `learning_cohort/` | selecting and filtering the expanded learning cohort: all Brainwide-Map mice, trained date recomputed with the IBL criterion (1a, else 1b), groups (learner / non-learner ≥ 40 sessions / promoted near-learner / excluded), session- and mouse-level QC (wheel processing of this cohort: `wheel_segmentation/`) | `cohort.py` |
| `learning_overview/` | analyses on that cohort: learning curves (from day 1, aligned to trained date, time-warped + matched-day / lab check), session-1 prediction of learning speed, early-session classifier of speed quantile, session PCA trajectories (+ interactive explorer `figures/pca_app/`), session LDA, warped-curve LDA, learning phases / types (25 % contrast milestone), learning as a trait (convergence of measures), days at the rig vs performance vs learning speed as drivers of RT / trial elongation / trials / no-go / choice bias (split-half, CV unique variance, matched day × performance) | `1_cohort_and_learning_curves`, `2_session1_predicts_learning_speed`, `3_early_sessions_classify_speed_quartile`, `5_session_pca_trajectories`, `6_session_lda_learning`, `7_warped_curve_lda`, `8_learning_phases_types`, `9_learning_trait_convergence`, `10_time_vs_performance_vs_speed` (`learning_curves.py`, `session_embedding.py`, `learning_measures.py`, `time_vs_performance.py`) |
| `timings/` | trial timings on the learning cohort: distributions over learning by learning speed (reaction / response / movement time, elongation; RT modes), and their change within the first training session at trial resolution (who speeds up, and whether the drop predicts learning speed) | `1_timing_distributions` (moved from `learning_overview/4_`), `2_first_session_timing_change`, `3_first_session_wheel_and_performance` (first-trial elongation artefact, wheel traces of session 1, RT next to no-go / accuracy / reward rate) (`first_session_timings.py`) |
| `perseveration_and_bias/` | errors, choice history and side bias on the learning cohort: perseveration vs a memoryless chance model (win-stay, overall repeats, repeat vs non-repeat errors), error anatomy (Shapley: stimulus use / bias / history; errors left by weak stimulus use = chance errors), side bias (strength, stability, rig vs mouse, LD1, learning speed), bias drift vs learning, biased periods (duration, count, reversals), reaction times and licking around error types (chance / bias / perseveration / block prior, trial-level shares) | `1_perseveration_vs_chance`, `2_error_anatomy`, `3_side_bias`, `4_bias_drift_and_learning`, `5_bias_periods`, `6_error_type_rt`, `7_error_type_licking` (`bias.py`, `error_types.py`, `error_licking.py`); `luck/`: first training sessions trial by trial — the task's side rule (repeat / stale / fresh draws: only ~22 % of day-1 stimuli are random), within-session learning on day 1 (procedure vs stimulus), luck on the random draws vs later behaviour and learning speed: `luck/1_first_session_luck` (`luck/first_session.py`) |
| `metadata_covariates/` | mouse metadata as covariates of training (`covariates.py`: Alyx weighings / water / restrictions, video lick & whisk around feedback): age vs behaviour and learning speed; `thirst/`: day-1 thirst & sex vs trials, weight across training and within-mouse thirst effects, licking / whisking vs thirst (habituation → proficient), thirst vs task variables (choice bias, elongation, RT, lapses) | `1_age`; `thirst/1_day1_thirst_sex_vs_trials`, `2_thirst_over_training`, `3_licking_whisking`, `4_thirst_and_task_variables` |
| `archive/representation_learning_v0/` | (frozen, Oct–Nov 2026, original 102-mouse cohort, 30 Hz wheel) epoch structure / selective stillness and the time-since-feedback clock (`2`, `epoch_structure.py`), per-session choice model and stimulus-use onset (`3`, `choice_strategy.py`), day 1–2 predictors of that onset incl. RT-by-contrast (`4`, `onset_predictors.py`), dataset inventory (`dataset_overview`). Choice model superseded by `perseveration_and_bias/bias.py` and `glmhmm/`, timing by `timings/` and `wheel_segmentation/8`, cohort by `learning_cohort/` | `2_epoch_structure_wheel`, `3_choice_strategy`, `4_onset_predictors`, `dataset_overview` |
| `archive/learning_prediction_v1/` | (frozen, inputs moved / renamed so they no longer run) earlier syllable-based learning-speed prediction (CPM-style, PLS, quartile decoder, 2025–Feb 2026) and the 2023 learning-overview notebooks; superseded by `syllables/`, `speed_prediction/`, `learning_cohort/` | — |

Elsewhere (paper-individuality/):

| question | notebook |
|---|---|
| producing the paper's learning-speed files (`training_time_05-05-2026` etc.) and the per-mouse `training_data_trials_*` downloads | `learning_prediction/learning_metrics.ipynb`, `learning_data.ipynb`, `compute_learning_time.ipynb` |
| do mice keep their syllable rank order from training to proficiency; proficient-likeness ("maturity") per modality × epoch vs learning speed | `learning_individuality/syllable_correlations.ipynb` (cells 13–15) |
| is the arrangement of mice preserved across stages (RSA / Mantel), identification across stages | `learning_individuality/individuality_across_learning.ipynb`, `relational_structure.ipynb` |
| syllables vs task measures (RT, accuracy, bias, engagement, learning speed), repeatability of the measures, identification from task measures (fig_ld1 D/E) | `non_emerging/session_metric_individuality.ipynb` |
| syllable use along LD1 / the LDs | `4_mice/lda_shrinkage.ipynb`, `figure_generation/fig_ld1.ipynb`, `figure_generation/supplements/fig_syllable_use_along_lds.ipynb` |
| LD1 vs task measures, with lab controls | `4_mice/LDA_behavior.ipynb`, `lab_controls.py` |

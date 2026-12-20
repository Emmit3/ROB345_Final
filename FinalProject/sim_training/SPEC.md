# Sim training: a coherent simulator, then pretrain in sim and fine-tune on real demos

Design spec from 2026-12-19, updated 2026-12-20. The three-seed `sim_v2` training matrix is complete. Closed-loop results are collected in `reports/summary.md`.

## Decisions

| Question | Decision |
|---|---|
| Training data | Sim data is allowed. Compare simulated pretraining and real fine-tuning (RialTo-style) with sim-only, real-only and co-training recipes. Keep the real test split separate from policy optimization and checkpoint selection. |
| Where the work lives | Only in this folder, `FinalProject/sim_training/`. No existing file is edited: not `simulation.py`, `sim_calibration.py`, `pole_flow.py`, `sim2real/*`, or anything in `checkpoints/`. Existing code is imported read-only. |
| Motion model | Approach 1: one fitted motion model (delay, then a spring-like second-order response, plus measured wobble), with randomization ranges taken from the spread across real flights. |
| Pole layouts | Training uses randomized layouts. Offline maps of recorded flights provide a reference for mask calibration. |
| Pole shape | The simulator uses the geometry in `scene/scene.json`. Offline map projection has a separate fit to recorded frames. |
| Room | Keep the calibrated room in `sim_calibration/`. A phone video of the room is not needed now. |
| What the policy sees | Pole features, as now: 16-strip coverage + base from the pole mask, 3 frames of history, y, side command (`pole_flow.py`). |

## Why: the measured gap

From `reports/sim_vs_real_motion.png` (80 demos, 22 usable autonomous runs, 16 sim flights):

| | Current MuJoCo sim | Partner's training sim | Real drone |
|---|---|---|---|
| Decision rate | fixed 17.7 Hz | fixed 20 Hz | about 15.6 Hz. Decision gaps are uneven: 64 ms median, 87 ms at the 90th percentile. Image-to-command takes 37 ms more. |
| Response to a sideways step | first-order: peaks at 96%, half-way at 0.26 s | first-order, randomized | overshoots: peaks at 114% (demos, n=199) to 122% (autonomous, n=7), half-way at 0.30 s, rings at about 1 Hz |
| Velocity error after the model | n/a | n/a | 2–3 cm/s, the same in demos and autonomous flight |

Two more findings shape the design:
- The learned policy's command chatter (3.3 left/right flips per second) appears equally in sim and real. It is a policy property, not a sim gap.
- Rule + CBF flips 6× more often in real than in sim (0.37 vs 0.07 per second). The real course is denser and the real masks noisier than the sim's 0–3 clean cylinders.

## Folder layout

```
sim_training/
  SPEC.md            this file
  HANDOFF.md         commands, work in progress and launcher instructions
  motion/            Phase 1: fit.py, model.py, timing.py, params.json
  scene/             Phase 2: layouts, camera geometry, offline maps, masks and noise calibration
  expert/            Phase 3: planner.py
  data/              generated sim flights and rebuilt real features (git-ignored)
  env.py             course simulation
  generate.py        simulated demos in il_dataset format
  train.py           training recipes and held-out evaluation
  eval/              closed_loop.py
  run_all.py         training and evaluation matrix
  live_v2.py         matching masker for real flight
  checkpoints/       new models only
  reports/           phase reports and figures
  tests/
```

## Phase 1: motion and timing

**Model** (`motion/model.py`), per axis (forward, sideways). Each step runs through four stages:
1. **Delay:** the command is held for its delay, D.
2. **Response:** a second-order response with gain g, natural frequency ωn and damping ζ: v̈ = ωn²(g·u(t−D) − v) − 2ζωn·v̇.
3. **Wobble:** a slowly varying disturbance (AR(1)) with the residual spread and correlation time measured in step 1 below.
4. **Tilt:** camera tilt follows acceleration, using the existing fitted degrees per m/s².

The course simulator and generator both use the NumPy implementation.

**Timing** (`motion/timing.py`) is a decision clock that resamples real decision gaps. There are two profiles:
- demos: used when generating training data, because the model is trained on demo-rate history;
- autonomous: used for closed-loop evaluation, because it is what live flight has. It adds the 37 ms image-to-command latency.

**Fit** (`motion/fit.py`) works in three steps:
1. Fit g, ωn, ζ and D for each demo flight and pooled over all flights. The fit runs on a 10 ms grid, by grid search with gain solved by least squares.
2. Store the pooled values plus the 10th–90th percentile range across flights in `params.json`. Each sim episode draws its parameters from that range.
3. Hold out the autonomous runs (excluding 01, 11 and 12, whose logs are broken) for testing only.

**Heading drift** (`motion/model.py`, `motion/params.json`) is enabled by default in `env.SimCourse`. A run draws an initial yaw offset with a 2° standard deviation, a linear drift rate from a two-component mixture, and a slowly varying yaw disturbance. The model integrates body-frame commands in world coordinates. The camera and expert use the simulated heading. The fit used 100 own-drone demos. The simulated median and 90th percentile of per-flight yaw span were 3.6° and 14°, compared with 4.6° and 18.3° in those demos.

**Runner** (`env.py`) steps the fitted motion model and checks geometric pole contact, turf bounds and the goal line. The closed-loop evaluator uses this course model and the autonomous timing profile.

**Original design targets**

- Step response on demo steps: the sim is half-way within ±20 ms of real (0.30 s) and peaks within ±5 points of real (114%).
- Held-out autonomous runs, replaying their logged commands: sideways velocity RMSE ≤ 2.0 cm/s. The original MuJoCo baseline scored 2.2 cm/s.
- The sim's decision-gap distribution matches real: median within 3 ms, 90th percentile within 5 ms.
- A future batched motion implementation should match the NumPy path within 1 mm over 20 s.
- Rule + CBF in the new runner still reaches the goal on all 4 standard layouts.
- Keep the existing simulation tests passing.

## Phase 2: pole shape, pole masks and random layouts

**Offline pole maps** (`scene/map_solve.py`, `scene/map_check.py`, `scene/feature_gap.py`). A per-flight least-squares fit combines pole bearings and approximate ranges from recorded masks with the calibrated fisheye and logged pose. It estimates a flow-deck scale correction. The resulting poles are projected back into the recorded frames to compare coverage and base height strip by strip. This reference is used for mask calibration. The projection uses a 0.053 m pole radius and places the bottom of the colored section 0.11 m above the floor. Those dimensions trade off against flow-deck scale in the fit. The simulator uses the geometry configured in `scene/scene.json`.

**Pole masks without rendering** (`scene/pole_camera.py`). The code casts rays through the fitted fisheye at the simulated attitude, intersects them with the colored sections of the pole cylinders, and removes the prop-guard pixels. The camera model uses a 640×480 source frame with the top 110 rows cropped. It samples 4×4 block centers by default and supplies one mask per visible pole in about 2 ms per frame. `pole_features.mask_features` extracts the existing features from the combined mask.

**Masker v2 and real feature rebuild** (`scene/masker.py`, `scene/masker_tune.py`, `scene/refeature.py`). The original HSV mask supplies confident pixels. V2 also keeps weak HSV components connected to those pixels. The tuned settings lower the saturation threshold by 20 and value threshold by 40 and widen the hue range by 6. On the tuning frames, occupied-strip recall rose from 0.699 to 0.748 and the median coverage ratio from 0.869 to 0.940. Precision moved from 0.862 to 0.836 against the offline-map reference. `real_v2/` contains rebuilt features using v2 at the live crop of 110 rows. Trials 39–68 were stored at crop 80 and required another 30 rows to be removed. `real_v1c/` applies the same crop with the original HSV masker as a control. Shared and mixed-color trials retain their existing features.

**Mask noise** (`scene/mask_noise.py`, `scene/noise_calibrate.py`). The simulator can miss a pole, trim its top to simulate glare, shift its base, add false blobs or cut horizontal gaps. The fitted v2 noise yields 0.757 occupied-strip recall and a 0.925 median coverage ratio on the calibration frames, versus 0.748 and 0.940 for the real v2 masks. Simulated coverage ratio varies less than real (IQR 0.33 versus 0.64). Calibration excludes precision from the fit because the offline maps omit poles beyond 2.2 m.

**Random layouts** use `scene/layouts.py`.

- **Where poles go.** Layouts contain up to eight poles with at least 0.15 m between centers.
- **Patterns.** Singles, slaloms, gates, rows, mixed patterns and empty courses. Slaloms rotate within ±15°, gates within ±30° and rows within ±40° about their centers.
- **Feasibility.** A grid search checks for a path to the goal box that accommodates the drone's 0.12 m guard radius. Layouts that fail the check are redrawn.

The calibration reports describe agreement against projected maps. The original design targets below remain open.

- Estimate pole radius to within ±5 mm at 95% confidence.
- Compare projected and rendered masks on 200 shared poses. Target coverage MAE below 0.02, base MAE below 0.03, and agreement on occupied strips at least 95% of the time.
- Match median per-pole coverage and missed-pole rate to within five percentage points on held-out flights.

## Phase 3: training

**Expert** (`expert/planner.py`). It uses the true pole positions and plans an A* path on a 4 cm grid at the start of each course. It inflates each pole by its radius, the drone's guard radius and a clearance allowance. A per-flight side bias varies the chosen route when either side is viable. At each decision, it rolls out the six keyboard actions (0 or 0.2 m/s forward, 0 or ±0.2 m/s sideways) through 0.8 s of the motion model, including already queued commands and the current heading. It favors progress and remaining near the path while penalizing key changes. It selects the greatest predicted clearance when all candidate actions fall inside the clearance margin. A preliminary 40-course evaluation with heading drift reached the goal on all 40 courses with zero collisions. That report used an earlier mask-noise fit.

**Generation** (`data/`). Each sim flight works as follows:
1. Draw a random layout and motion parameters.
2. Fly the expert through the motion model on the demo timing profile.
3. Turn the projected and noised masks into features.
4. Write a trial folder in `il_dataset` format with `data_log.json`, `metadata.json` and `pole_features.npy`. Apply per-flight flow-deck scale error to logged x and y.

`pole_flow.load_trial` reads these sim flights. Side labels come from `hindsight_sides`. The main `sim_v2` set has 2,000 flights and 533,065 frames with heading drift, rotated layouts and refined mask noise. The expert reached the goal box on 1,947 generated flights and crossed the finish line outside the box on 53. `sim_v1` is an older 2,000-flight comparison set that predates these additions and the generation RNG and camera sampling fixes.

**Models** (`train.py`). These reuse the model, loss, input conditioning and augmentation from `pole_flow.py`.

1. **Real-only baseline.** Train on the real training split using this folder's recipe.
2. **Sim-only.** Train on sim flights, report metrics on the real validation split and save the final epoch's exponential moving average weights.
3. **Sim then real.** Pretrain on sim flights, then fine-tune on the real training split at the default rate of `3e-4` for 30 epochs.
4. **Co-training.** Mix sim and real examples in one training set and upsample the real examples to target a 30% share.
5. **Gentle fine-tune.** Fine-tune a sim-only checkpoint on the real training split at `3e-5` for five epochs.

Three seeds each. All checkpoints go to `sim_training/checkpoints/`.

**Evaluation** uses held-out demos and closed-loop simulation.

- **Real demos.** `train.py` splits `real_v2` into disjoint sets of 94 training, 12 validation and 12 test flights. It reports test direction accuracy for windows with a lateral command, the rate of full-strength predicted dodges during encounters, and action MAE on the validation split. Motion and timing were calibrated on a broader pool that included some evaluation flights.
- **Closed loop.** `eval/closed_loop.py` runs the expert, rule and learned policy on the same 100 randomized courses with autonomous timing, flow-deck scale error and simulated mask noise. A 0.10 m CBF clearance is used for the rule and learned policies in the comparison. A run completes by crossing the 3.05 m line before the 25 s navigation limit. A crossing inside the goal box is a separate measure of lateral alignment. Closed loop shares the simulated mask geometry and noise with training, which can favor the sim-trained models. The simulation ends at the finish line or another terminal outcome, before any descent.
- **Real flights.** The operator launches real flights. Models trained on v2 features use `sim_training.live_v2` with the flags in `HANDOFF.md` so the live masker and crop match training.

**Single-seed results from the older sim set.** With v2 real features, the real-only baseline scored 75.4% test direction accuracy and 0.0718 validation action MAE. The `sim_v1` sim-only checkpoint scored 77.0% and 0.0596. The default fine-tune scored 73.7% and 0.0691. Its first epoch reached 0.0735 validation MAE.

**Three-seed offline results with `sim_v2`.** Direction is measured on the real test flights and action error on the real validation flights.

| Recipe | Test direction | Validation action MAE (m/s) |
|---|---:|---:|
| Real only | 76.2% | 0.0718 |
| Sim only | 77.9% | 0.0585 |
| Standard fine-tune | 75.2% | 0.0692 |
| Co-training | 77.3% | 0.0608 |
| Gentle fine-tune | 76.2% | 0.0653 |

**Criteria for comparing recipes:**
- Compare the held-out real direction accuracy with the real-only baseline (within 1 point) and compare validation action error.
- Give priority to avoiding collisions, then to completing the forward crossing. Use goal-box hits to measure lateral alignment.

Fewer command flips per second are a secondary measure. If the real-data recipes fail to improve on sim-only in the held-out comparison, the sim-only checkpoint is the candidate for the operator's flight and the real demos serve as an evaluation set.

**Clearance and real-flight trace checks.** The first 100 simulated rule plus CBF courses yielded 75 forward crossings, including 59 goal-box hits, plus 23 timeouts and two collisions. On the paired first 20 courses, increasing the CBF target from 10 to 15 cm raised 10th-percentile clearance from 7.5 to 13.4 cm and changed collisions from one to zero, forward crossings from 15 to 11, and timeouts from four to nine. At 10 cm, requiring three accumulated tracker hits gave the same outcome counts as requiring two. The full comparison uses the existing 10 cm setting. See [course replays](reports/visual_check/rule_course_outcomes.png) and [training curves](reports/visual_check/training_curves.png).

Replay traces on seeds 5016 and 5041 show that each constraining track was displaced by more than 0.5 m from the nearest true simulated pole during the recorded interventions. The simulated drone stayed over 1 m from its nearest pole in both runs. Recorded real flight 29 showed a similar prolonged reduction of the forward command, with CBF interventions on 90% of policy steps. The real trace lacks independent true pole positions. Six archived real rule plus CBF flights had a 64.4 ms median decision gap and 25.1% median intervention rate. The current simulated rule baseline had 64.2 ms and 35.3%. The simulator resamples the real timing distribution. See [the trace comparison](reports/visual_check/real_vs_sim_cbf_stall.png) and [the geometry audit](reports/visual_check/spacing_audit.json).

## Tests (`tests/`)

- **Motion model.** A step response with known parameters hits the analytic peak and halfway time. Tests also cover delay, timing resampling and heading drift.
- **Pole camera:** a pole straight ahead at a known range lands in the centre strips with the expected base row; mirrored poles give mirrored features; guard pixels are never pole.
- **Layouts:** every generated layout is feasible and inside the turf.
- **Expert.** Tests check collision avoidance, goal rate and keyboard-style commands across random layouts.
- **Data format:** a generated trial loads through `pole_flow.load_trial`.

## Out of scope for now

- Reinforcement learning in the sim (RialTo's PPO step). It can come after Phase 3 if sim-then-real helps.
- A photo-textured room from a video, and image-based policies (option B).
- Wiring the motion model into the partner's `sim2real/sim.py`.

## Risks

- **Mask noise model too clean.** Then sim features would look easier than real ones. The Phase 2 noise check guards against this, and training keeps the existing feature augmentation.
- **The expert's style differs from the pilots'.** The expert is smooth; the pilots press keys. Fine-tuning on real demos is meant to absorb this; the sim-only model shows the size of the gap.
- **Real velocities are the flow-deck estimate**, which smooths a little, so real shake may be slightly understated.

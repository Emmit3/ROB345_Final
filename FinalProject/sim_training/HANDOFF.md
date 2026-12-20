# Handoff: sim training for the pole-course policy (2026-12-20)

For whoever continues this work (Codex or a person). The project: a Crazyflie 2.1 Brushless flies a
coloured-pole slalom. The policy is `pole_flow.py`: a flow-matching MLP on 32 "pole features" (16 strip
coverages + 16 base heights from a colour mask) × 3 frames, plus lateral position y and a side one-hot that
a rule supplies. Goal of this folder: a sim that matches the real drone well enough to **pretrain in sim,
then fine-tune on the ~100 real keyboard demos** (RialTo-style), and show whether that beats training on
real data alone.

## Completed comparison (2026-12-20)

`sim_v2` contains 2,000 flights and 533,065 frames. All 15 training runs and 19 closed-loop evaluations finished.
The main comparison uses the same 100 courses per checkpoint. See [the final summary](reports/summary.md),
[training curves](reports/visual_check/training_curves.png), and the rule failure replays in
[video](reports/visual_check/rule_failure_demos.mp4) and [trajectory plots](reports/visual_check/rule_course_outcomes.png).

Sim-only v2 led held-out direction accuracy at 77.9% and validation action MAE at 0.0585 m/s.
It averaged 73.3% forward completion and 2.7% collisions in closed loop. Rule plus CBF had 75% forward completion,
2% collisions and 59% goal-box hits. Sim-only v2 seed 1 had the highest held-out direction accuracy at 78.8%
and crossed on 74 courses with two collisions. The co-trained v2 seed-1 checkpoint had one collision and 67 crossings.
The simulated expert, which sees true pole positions, crossed on all 100 courses with zero collisions.
The v2 seed-1 stack processed 200 recorded frames at 9.6 ms median and 15.4 ms p95 on this PC in the
[offline timing check](reports/visual_check/live_v2_offline_timing.json). The measurement covers inference and filtering.

The [trace comparison](reports/visual_check/real_vs_sim_cbf_stall.png) shows sustained CBF braking in both
recorded flight 29 and simulated course 5016. In the simulated replay, the constraining pole estimate was displaced
from the true pole geometry. The [spacing audit](reports/visual_check/spacing_audit.json) and the paired
[margin](reports/visual_check/rule_cbf_margin_comparison.json) and
[track confirmation](reports/visual_check/rule_cbf_confirmation_comparison.json) checks record the follow-up experiments.

## Rules to keep
- **All new work in `FinalProject/sim_training/`.**
  - Never edit `simulation.py`, `sim_calibration.py`, `pole_flow.py`, `safety_filter.py`, `player.py`, `augmentation/*`, `sim2real/*` or `il_dataset/*`, and never write into `checkpoints/`.
  - Import them read-only.
  - New checkpoints go to `sim_training/checkpoints/`.
- **Sim data may be used for training** (decided 2026-12-19). The real test split (`pole_flow.SPLIT["test"]`) is never trained on.
- **Hardware is the user's.** Never open a camera (index 1 is the user's webcam), never use the radio, never start a flight. The user launches real flights.
- **No git commit or push unless the user asks.** Branch `pole-flow-hybrid`. Everything here is untracked right now.
- **Run Python as `.venv/Scripts/python.exe` from `FinalProject/`.** Plain `python` is a different interpreter. Windows; Git Bash works.
- **Memory is tight (16 GB, often <1 GB free).** Set `OPENBLAS_NUM_THREADS=1` for any multi-process job, otherwise numpy commits about 700 MB per process. `generate.py`, `refeature.py` and `noise_calibrate.py` set it themselves. Keep pools to 6–10 workers.

## Tracker expiry experiment and camera check

`--tracker-miss-limit 8` and `--tracker-miss-limit 16` enable the experimental expiry tracker in
`sim_training.eval.closed_loop` with the Kalman CBF tracker. A Kalman update or a detection within the default 0.10 m
match radius resets the miss count. The view check protects tracks outside a conservative viewing sector, behind
a detected closer pole, or during a corrupted frame. The live launcher continues to use the existing tracker.
See the [paired results](reports/track_expiry/comparison.md) and [course 5069 replay](reports/track_expiry/new_collision_5069.mp4).

Check a local flight camera with `.venv/Scripts/python.exe -m sim_training.camera_check --camera 0` or pass the raw
receiver URL with `--stream-url`. Close the preview with Q or Escape. If Windows Media Foundation opens a camera
but returns zero frames, try `--backend dshow` and confirm which index displays the receiver. Set
`$env:OPENCV_VIDEOIO_PRIORITY_LIST = 'DSHOW'` in PowerShell before launching if DirectShow is the backend that works.
During flight the live runner opens the video
window and records the decision review under the run's `--eval-out` directory. See the
[seed 1 checkpoint commands](checkpoints/sim-pretrain-v2-s1/README.md).

## What is built (all in this folder)
| Piece | File | State |
|---|---|---|
| Motion model | `motion/model.py`, `motion/params.json`, `motion/fit.py` | Done. See details below. |
| Decision timing | `motion/timing.py` → `motion/timing.npz` | Done. See details below. |
| Heading drift | `motion/model.py` (`heading=True`), `params.json["heading"]` | Done. See details below. |
| Random layouts | `scene/layouts.py` | Done. See details below. |
| Pole masks without rendering | `scene/pole_camera.py`, `scene/fisheye.py` | Done. See details below. |
| Offline pole maps (yardstick only) | `scene/map_solve.py`, `scene/map_check.py`, `scene/feature_gap.py` | Done. See details below. |
| Masker v2 | `scene/masker.py`, `scene/masker_tune.py` → `reports/masker_tune.json` | Done. See details below. |
| Real features rebuilt | `scene/refeature.py` → `data/real_v2/`, `data/real_v1c/` | Done (118 trials each). See details below. |
| Sim mask noise | `scene/mask_noise.py`, `scene/noise_calibrate.py` → `scene/noise_v2.json` | Done. See details below. |
| Expert | `expert/planner.py` | Done. See details below. |
| Env | `env.py` (`SimCourse`) | Done. Heading is on by default. |
| Generator | `generate.py` | Done. See details below. |
| Training | `train.py` | Done. See details below. |
| Closed-loop eval | `eval/closed_loop.py` | Written by an agent. See details below. |
| Live launcher | `live_v2.py` | Verified offline. See details below. |
| Tests | `tests/` | 109 unittest tests, all passing. See details below. |
| One-command runner | `run_all.py` | Runs every remaining step and skips any whose result exists. |

**Motion model:**
- A second-order velocity response with a per-axis delay and AR(1) wobble.
- Fitted per flight on 66 demo flights. Forward: ωn 6.5, ζ 0.5, delay 0.08 s. Lateral: gain 0.95.
- The per-episode randomization ranges are the 10th–90th percentiles.

**Decision timing:**
- `demo` profile: resampled real gaps, median 56.7 ms, no latency.
- `autonomous` profile: gaps median 64 ms, plus 37 ms image-to-command latency.

**Heading drift:**
- Takeoff offset ±2°, a linear drift drawn from a two-part mixture, and wander.
- Fitted to 100 demo flights. Per-flight yaw span, sim vs real: median 3.6° vs 4.6°, 90th percentile 14° vs 18°.
- Commands are in the body frame; position is in the world frame. The camera and the expert use the heading.

**Random layouts:**
- Motifs: singles, slalom, gate, row, mixed, empty. At most 8 poles, at least 0.15 m between centres.
- Patterns are rotated: rows ±40°, gates ±30°, slaloms ±15°.
- A grid search confirms every layout lets the drone reach the goal.

**Pole masks without rendering:**
- Rays are cast through the calibrated fisheye at crop 110 and intersected with the pole cylinders.
- `pole_masks()` returns one mask per pole.
- About 2 ms per frame at step 4.

**Offline pole maps:** a per-flight least-squares map with flow-deck scale correction. It is used only to measure how real masks differ from truth.

**Masker v2:**
- Hysteresis on HSV: the strong pixels are today's mask; faint pole-coloured pixels that touch them are added.
- Best settings: s_drop 20, v_drop 40, hue_widen 6.
- Against map truth: recall 0.70 → 0.75, width kept 0.87 → 0.94, precision 0.86 → 0.84.

**Real features rebuilt:**
- Every image is cropped to the live crop 110. Trials 39–68 were stored at crop 80, so their old features did not match live.
- Shared trials (another drone, `_shared`) keep their original features.
- The v1 rebuild matches `il_dataset` exactly on crop-110 trials.

**Sim mask noise:**
- Failure modes: whole-pole miss 20%, glare cutting the top of near poles, base jitter, false blobs, horizontal gaps.
- Fitted to masker v2's errors against map truth: recall 0.757 vs 0.748 real, width 0.925 vs 0.94.
- `noise_v2_fit1.json` is the first, coarser fit, used for sim_v1.

**Expert:**
- Privileged: A* once per course, then each decision rolls out the 6 keyboard actions through the motion model and picks the safest one.
- 100% in goal with 0 collisions on 40 courses, heading drift included.

**Generator:**
- Writes trial folders in `il_dataset` format. A per-flight flow-deck scale error (0.85–1.2) is applied to the logged x/y.
- Each worker keeps one sim, and a failed flight is retried rather than crashing the run.

**Training:**
- Modes: `pretrain`, `finetune`, `realonly`, `cotrain` and `test`. They reuse `pole_flow`'s model, loss, augmentation and split by import.
- Checkpoints keep `pole_flow`'s format.

**Closed-loop eval:**
- Flies `pole_flow.build_pole_policy` the way `player.py live` does: autonomous timing, degraded masks, flow-scale error, and CBF if asked.
- Has `--policy expert|rule|pole-flow`.

**Tests:**
- Run command (list the modules; pytest is not installed):
  `SIM_TEST_WORKERS=1 .venv/Scripts/python.exe -m unittest sim_training.tests.test_motion sim_training.tests.test_layouts sim_training.tests.test_pole_camera sim_training.tests.test_mask_noise sim_training.tests.test_masker sim_training.tests.test_refeature sim_training.tests.test_train sim_training.tests.test_expert_env sim_training.tests.test_generate`
- `test_live_v2` (11 tests) runs separately.
- The suite found three real bugs, all fixed on 2026-12-20:
  1. The generator's random stream replayed the env's (same seed), so the flow-scale error was tied to the layout type. It now uses `default_rng([seed, 1])`.
  2. `pole_camera` sampled each 4×4 block at its top-left pixel, so mirrored poles did not give mirrored features. It now samples block centres, guards included.
  3. `metadata.json` could contain `Infinity` on empty courses. It now writes `null`.

**Live launcher:**
- Runs `player.py` unchanged with v2 patched into every place the live path masks a frame.
- Replay check: 1468 of 1468 frames match the `real_v2` features. Adds about 6–7 ms per step.

## Data (gitignored: `data/`)
- `data/real_v2/`, `data/real_v1c/`: real demos with rebuilt features. Each is a copy of `data_log.json` and `metadata.json` plus a new `pole_features.npy`.
- `data/sim_v1/`: 2,000 flights, 535,796 frames, 97.4% in goal.
  - No heading drift and no rotated patterns; first noise fit.
  - Generated **before** the generator RNG fix and the camera block-centre fix.
  - This is the ablation.
- `data/sim_v2/`: **the main sim set.**
  - Heading drift, rotated patterns, refined noise, seeds 200000+.
  - Was generating at handoff. It is complete when `data/sim_v2/generation.json` exists.
  - If it is missing, rerun (about 15 min; deterministic):
    `.venv/Scripts/python.exe -m sim_training.generate --name sim_v2 --flights 2000 --workers 8 --seed 200000 --noise sim_training/scene/noise_v2.json`
- `data/noise_cache/`: prepared frames for `noise_calibrate.py`, so refits take about 2 minutes.

## Results at the original handoff
**Held-out real test split**, scored by `train.py test`. "Direction when pressed" means the model's first sideways move matches the pilot's key.

| Checkpoint (`checkpoints/…`) | Features | val dir | test dir | test full dodge | val MAE |
|---|---|---|---|---|---|
| real-only-orig-s0 | il_dataset (today) | 0.726 | 0.754 | 0.171 | 0.0725 |
| real-only-v1c-s0 | v1, crop fixed | 0.724 | 0.752 | 0.171 | 0.0725 |
| real-only-v2-s0 | v2 | 0.724 | 0.754 | 0.175 | 0.0718 |
| sim-pretrain-v1-s0 (**sim only**, no real data) | v2 val/test | **0.780** | **0.770** | **0.216** | **0.0596** |
| sim-then-real-v1-s0 (fine-tune lr 3e-4, 30 epochs) | v2 | 0.732 | 0.737 | 0.227 | 0.0691 |

**The fine-tune made things worse.** Real val went from 0.0596 MAE / 0.78 direction to 0.0735 / 0.743 after the first epoch and never recovered (`checkpoints/sim-then-real-v1-s0/metrics.jsonl`). Fitting the small, inconsistent real demos overwrites what the sim taught. `run_all.py` therefore also runs co-training (sim kept in every batch) and a gentle fine-tune (lr 3e-5, 5 epochs). If neither beats sim-only on the real test split, ship sim-only and use the real demos for evaluation.

The sim-only model never saw a real flight and still beats every real-only model on real held-out flights. That is one seed on the older sim set; confirm it with 3 seeds on sim_v2.

These offline scores are capped by the pilot's inconsistent left/right choices (a ceiling of roughly 80–85%). Masks matter more for closed loop and sim-to-real than for this score.

**Closed loop** (agent's preliminary run: 40 courses, autonomous timing, v2 noise, probably before heading drift was added):
- expert: 100% in goal, 0.065 flips/s.
- rule alone, no CBF: 55% in goal, 10th-percentile clearance −0.5 mm (collisions).

Rerun both with the current code.

## In progress at handoff
1. `data/sim_v2` regeneration with the fixed code. It was restarted at 02:13 (log: `reports/logs/generate_sim_v2.log`) and is complete when `data/sim_v2/generation.json` exists.
2. The fine-tune `sim-then-real-v1-s0` (log: `reports/logs/train_sim-then-real-v1-s0.log`).
3. The closed-loop evaluator agent had not filed its final report. Its script is done and was being validated.

**To finish everything, run:** `.venv/Scripts/python.exe -m sim_training.run_all`
- It does each step in order and skips any step whose output already exists, so it is safe to rerun after a crash.
- It writes `reports/summary.md` and `reports/summary.json`.
- `--summary` only rebuilds the table.
- `--no-closed-loop` skips the sim flights.
- The steps it runs are listed below, if you want to run them by hand.

## Next steps (in order)
Run everything from `FinalProject/`, with `PY=.venv/Scripts/python.exe`.

1. **Training matrix**, 3 seeds each. Each run writes `checkpoints/<out>/{model.pt,metrics.jsonl,test.json}` and takes a few minutes on the RTX 4070.
   ```
   for s in 0 1 2; do
     $PY -m sim_training.train realonly --real sim_training/data/real_v2 --out real-only-v2-s$s --seed $s
     $PY -m sim_training.train pretrain --sim sim_v2 --real sim_training/data/real_v2 --out sim-pretrain-v2-s$s --seed $s
     $PY -m sim_training.train finetune --init sim-pretrain-v2-s$s --real sim_training/data/real_v2 --out sim-then-real-v2-s$s --seed $s
     $PY -m sim_training.train cotrain --sim sim_v2 --real sim_training/data/real_v2 --real-frac 0.3 --out cotrain-v2-s$s --seed $s
   done
   # ablation: was heading/rotation/refined noise worth it?
   $PY -m sim_training.train finetune --init sim-pretrain-v1-s0 --real sim_training/data/real_v2 --out sim-then-real-v1-s0
   ```
   Notes:
   - `pretrain` validates on real val every epoch, so its `test.json` doubles as the **sim-only** result.
   - The first load of a sim set writes `data/<sim>/_cache_*.pt`; later loads are fast.
2. **Closed loop**, the same 100 courses for every policy:
   ```
   $PY -m sim_training.eval.closed_loop --policy expert --courses 100 --seed 5000 --name expert
   $PY -m sim_training.eval.closed_loop --policy rule --cbf 0.10 --courses 100 --seed 5000 --name rule-cbf
   $PY -m sim_training.eval.closed_loop --policy pole-flow --checkpoint sim_training/checkpoints/<name>/model.pt --rules plain --cbf 0.10 --courses 100 --seed 5000 --workers 6 --name <name>-cbf
   ```
   Caveat: the closed-loop sim uses the same mask geometry and noise as the sim training data, so sim-trained models have a home advantage there. The real test split is the unbiased comparison.
3. **Decide whether to adopt sim-then-real** (criteria from `SPEC.md`):
   - Real test direction accuracy no worse than real-only (within 1 point), and action error no worse.
   - Prioritize fewer collisions, then count forward crossings of the 3.05 m line by the 25 s limit. A crossing outside the lateral goal box counts as completion. Track goal-box hits as a separate alignment measure.
   - Fewer command flips per second would be a bonus. Demos: 0.1–0.4; learned policy today: about 3.3.
4. **Update `SPEC.md`.** Its Phase 2/3 text predates these changes:
   - the offline-map yardstick;
   - masker v2 and the crop-110 fix;
   - heading drift and rotated patterns;
   - the predictive expert.
5. **Then the user can fly.**

## Flying a model trained here
- **Fly v2-feature checkpoints with the v2 launcher.** Training used v2 features, so live must mask with v2:
  ```
  .venv/Scripts/python.exe -m sim_training.live_v2 live --model sim_training/checkpoints/<name>/model.pt --rules plain --cbf 0.10 --color blue --group 6 --camera 0
  ```
- **Old checkpoints (v1 features) need `--masker v1`.** The features differ on about 69% of frames.
- **`player.py live` flags changed upstream.** It is now `--model rule|<model.pt> --rules plain|guard|commit --cbf <metres>`. The old `--pole-flow --rule-only --clearance --checkpoint` flags are rejected.
- **Re-time v2 on a quiet machine before flying.** The rule and the CBF each mask the frame, so v2's extra cost is paid twice.
- Every run folder gets a `masker.json` recording which masker flew.

## Known issues / open questions
- **Shared trials don't fit the sim.** The 14 `_shared` trials come from another drone, camera and room, and their map solve fails. They keep their original mixed-colour features and are not matched by the sim.
- **Shape and scale can't be separated from flight data alone.** Pole radius (0.053), black-base height (0.11 fitted) and flow-deck scale trade off against each other. A tape-measure reading of pole diameter and base height would pin them down.
- **Real mask width varies more than sim's** (IQR 0.64 vs 0.33). The training augmentation's ±15% size jitter partly covers it.
- **Grid edge in the noise fit.** `miss_p` landed at the top of its grid (0.20). A wider grid may fit slightly better (`noise_calibrate.py`, about 2 minutes with the cache).
- **Possible leftover live process.** The user had a `player.py live ... --clearance 0.05` process from 23:18 still running. It is not ours, so don't stop it.

## Where things are
- Spec: `SPEC.md`.
- Reports: `reports/` (JSON plus figures).
- Run logs: `reports/logs/`.
- Earlier analysis scripts:
  - motion gap: `analysis/motion_gap/`, which includes `motion_gap.json` and the step-response figure;
  - live_v2 replay, dry-run and timing checks: `analysis/live_v2_checks/`.

  These were run from a scratch folder, so their paths may need adjusting.
- Motion-gap figure for the write-up: `../reports/sim_vs_real_motion.png`.

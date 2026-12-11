# Final Project: Vision-Based Obstacle Avoidance with Imitation Learning

In the final project, we will train a policy that flies the Crazyflie through an obstacle course using only its camera. The drone will take off from the start position and fly toward the goal region while avoiding obstacles. We will do this with behavior cloning, as discussed in class (Lecture 20).

Main steps:

1. **Camera:** connect the receiver and check the picture (`camera_test.ipynb`).
2. **Collect demos:** fly the course with the keyboard while recording (`keyboard_control_IL.py`).
3. **Check each demo:** done automatically when you land (plots + a video of what the camera saw).
4. Use the recorded images and commands in `il_dataset/`.
5. Train the flow matching policy with `train.py`.
6. Replay the checkpoint with `player.py replay` and run a flight with `player.py live`.
7. **Present on demo day:** 4-5 slides on your technical approach.

Run the commands below from this repository's `FinalProject/` directory.

| File | What it is |
| --- | --- |
| `camera_test.ipynb` | Connect the receiver, live view, crop check (plus optional record/flight tests) |
| `keyboard_control_IL.py` | Fly with the keyboard and record synchronized (image, state, action) at 20 Hz. Its control loop provides an example of reading the camera while flying |
| `analyze_il_data.py` | Checks a demo and makes plots + a video of the camera images. Runs automatically after each demo |
| `dataloader.py` | PyTorch `Dataset`/`DataLoader` over a folder of demos, plus `preprocess_frame` for flight time |
| `il_dataset/` | Raw training inputs, indexed by trial. Each contains camera JPEGs, its command log, and metadata |
| `labeled_videos/` | Derived videos, plots, and reports, grouped by source dataset and trial |
| `model.py`, `flow_matching.py` | Image encoder, action vector field, flow matching loss, and sampler |
| `dinov2_encoder.py` | Frozen pretrained DINOv2-S/14 patch encoder and trainable spatial projection |
| `train.py`, `policy.py`, `player.py` | Train a checkpoint, load it for inference, and replay or fly it |
| `simulation.py`, `simulation_room.xml` | Run the player in a rendered indoor pole course and score collisions and landings |
| `landing.py` | Measure forward displacement and hand off to the scripted descent |
| `real_eval.py`, `flight_log.py` | Draw decision vectors over real trajectories and record the live camera, commands and estimator telemetry |

## 0. Setup

Data collection and the notebook run in the `mae345` env, with two extra packages:

```
conda activate mae345
pip install cflib pynput
```

Training needs PyTorch, which conflicts with the `mae345` env, so make a second env. It also needs cflib and pynput, so you can fly your trained model from it:

```
conda create -n mae345-il python=3.11
conda activate mae345-il
pip install torch torchvision opencv-python numpy matplotlib cflib pynput "mujoco>=3.2,<4"
```

From `FinalProject/`, run `python -m unittest discover -v` to check the policy, player, landing rule and simulator. Installing the DINOv2 dependencies in section 5 also enables the encoder tests.

**macOS permissions** (one time):
- **Camera:** *System Settings → Privacy & Security → Camera* → allow the app you run Python from (Terminal / iTerm / VS Code).
- **Keyboard:** the data collection script reads keys globally, so that same app needs *Privacy & Security → Input Monitoring* (and *Accessibility* if keys still aren't seen). Restart the app after granting.

## 1. Camera: `camera_test.ipynb`

```
conda activate mae345
jupyter lab
```

Run **Parts 0–3**:

- **Part 0:** mount the camera on the drone and plug the receiver into your Mac.
- **Part 1:** find the receiver's camera index (the 640x480 one). Note this number.
- **Part 2:** live view. Power on the drone, then hold the receiver's left button until it locks onto your camera. Wave a hand in front of the camera to check the picture is yours.
- **Part 3:** check that the crop removes the receiver's overlay text.

Parts 4–6 are optional checks: record a clip, a hover test, fly while recording. They're useful if something misbehaves later.

Then **shut down the kernel** (Kernel → Shut Down) so it releases the camera and radio.

## 2. Collect demos: `keyboard_control_IL.py`

Every demo is a complete run: take off from the nominal start position and fly to the goal region (the end box) while avoiding the obstacles. How many demos you collect is up to you; more, consistent demos generally help. Rearrange the poles between demos so they cover several layouts. Discard bad runs with `n`.

From a terminal (the keyboard listener doesn't work inside Jupyter):

```
conda activate mae345
python keyboard_control_IL.py --group <your drone's radio channel> --camera <index from Part 1>
```

- **Trial number:** you're asked for one (number them 1, 2, 3, …). Existing trials are listed, and you're asked before one is overwritten.
- **Setup wait:** wait for "Connected!" and "Estimator converged", with the drone flat and still.
- **Recording:** press `u`. The drone takes off, hovers 3 s, and **recording starts automatically**. Fly the course, then press `l` to save and land.
- **Where it goes:** demos are saved to `F2026/FinalProject/imitation_data/trial_XX/`. Use `--out <folder>` to save somewhere else.

**Keys** (velocity 0.2 m/s, yaw rate 45°/s):

| Key | Action |
| --- | --- |
| `u` | arm + take off (0.5 m), 3 s hover, then recording starts |
| `w` / `s` | forward / back |
| `a` / `d` | left / right |
| `w`+`a`, `w`+`d` | **diagonal**: forward-left / forward-right. Hold both keys at once |
| `space` / `c` | up / down |
| `q` / `e` | turn left / right |
| `l` | stop recording, **save**, land |
| `n` | stop recording, **discard** the demo, land |
| `esc` | **emergency stop**: cuts the motors, the drone drops. Data is saved |

Keys go to the script even when the terminal isn't focused, so don't type into other windows while flying.

### Tips for good demos

The model can only be as consistent as your demos. These are some things that the TAs learned from collecting data:

- **Pick one way of avoiding obstacles and stick to it.** Holding `w`+`a` / `w`+`d` to curve around an obstacle while still moving forward works well. If you sometimes curve and sometimes stop and slide sideways, the same image gets two different labels.
- **Stay at the takeoff height and keep facing forward.** Climbing (`space`/`c`), turning (`q`/`e`) and backing up (`s`) produce camera views and commands your policy will rarely see. Avoid them unless you plan to use them on purpose.
- **Don't stop and hover mid-course.** Every frame you hover teaches the policy to hover in front of obstacles.
- **Start from the nominal start position every time, and finish in the goal region.** The poles can and should move between demos (the policy has to handle new layouts), but the start and the goal region don't.
- **Discard bad runs with `n`.** A crash or a wrong turn is better thrown away than trained on.

### Cropping

The receiver draws an overlay along the top of the image: signal strength, frequency, signal strength (e.g. `92%  5789MHz  94%`). The script cuts off the top 80 rows of each frame (`--crop`, default 80) so the overlay doesn't end up in your data. The receiver doesn't always show the overlay, but when it does, the text can reach down to about row 105. If you see text in notebook Part 3 or in a demo's `image_samples.png`, record with `--crop 110`. Either is fine: the data loader lines up demos recorded at different crops (step 4).

## 3. Check each demo

When you land, the script runs `analyze_il_data.py` on the demo (skip it with `--no-analysis`). Derived outputs go under `labeled_videos/<source dataset>/<trial>/`, next to the source dataset directory.

| File | What to look for |
| --- | --- |
| `trajectory.mp4`, `trajectory.gif` | Playback of the recorded camera images |
| `image_samples.png` | No overlay text at the top, no static |
| `trajectory_analysis.png` | The flight path: did it go where you meant? |
| `action_analysis.png` | The commands you sent |
| `analysis_report.json` | Data quality and summary statistics |
| `policy_vs_pilot-*.mp4` | Replay with pilot and policy steering labels, produced by `player.py replay --video` |

It also prints the collection rate (about 18 Hz is normal) and any gaps in the data. To re-run it: `python analyze_il_data.py imitation_data/trial_XX`, or `python analyze_il_data.py` for every trial. Discard or re-fly any demo that looks wrong.

## 4. Build your dataset

Each demo is a folder:

```
trial_XX/
  images/frame_000000.jpg ...   camera frames, top crop_top rows already removed
  data_log.json                 one entry per frame: image_path, state, action, timestamp
  metadata.json                 crop_top, image_shape, collection rate, ...
```

- **state:** `x, y, z, vx, vy, vz, roll, pitch, yaw`, from the Flow deck and the drone's estimator.
- **action:** the command you were sending, `[vx, vy, vz, yaw_rate]` in m/s and deg/s.

The dataset contains 22,136 camera frames from 68 real flights. The original staff import contains trials 01–38. The team collected trials 39–68. The 12 pink-pole flights from commit `061d0e43` (trials 69–80) were removed because the receiver's frequency-scan overlay is burned into every frame. See [il_dataset/DATA_QUALITY.md](il_dataset/DATA_QUALITY.md), and screen new demos with `python check_overlay.py`. New flights continue from trial 69. A trial's folder name is its ID across collection sessions. For an additional flight, copy its `images/`, `data_log.json`, and `metadata.json` into the next unused `il_dataset/trial_XX/` folder. [Course staff archive](https://drive.google.com/file/d/1hgEG0j39_dQzKIepr9XRy3im8qH9uI3t/view?usp=drive_link)

```text
il_dataset/trial_39/images/                      training frames
il_dataset/trial_39/data_log.json                synchronized commands and state
il_dataset/trial_39/metadata.json                camera and timing settings
labeled_videos/il_dataset/trial_39/              videos, plots and reports from this trial
runs/<run>/                                     model checkpoints and training metrics
```

Run `python dataloader.py` in `mae345-il` to check action counts and verify that replay and live preprocessing agree.

**Mixed crops:** every image has to cover the same part of the camera frame, so the loader crops every demo to the **largest** crop in the folder. With the staff demos that's 110, so your crop-80 demos lose 30 more rows when loaded. Nothing changes on disk. Removed rows can't be put back, so you can't train at a smaller crop than any demo was recorded with.

## 5. Train the flow matching policy

This checkout includes a one-epoch CNN checkpoint and a labeled replay from held-out trial 41. To reproduce the full recording, run `python player.py replay --checkpoint checkpoints/flow-setup/best.pt --trial 41 --full-trial --video`.

```sh
python train.py --out runs/course --epochs 20
python player.py replay --checkpoint runs/course/best.pt --full-trial
python player.py replay --checkpoint runs/course/best.pt --trial 41 --video
```

The first command creates a new run directory. With 68 flights the default split uses 54 whole flights for training and 14 for validation. Supply `--split` to use named training, validation and final test cohorts, or specify `--train-trials` and `--val-trials`. Replay defaults to the validation IDs saved in the checkpoint.

The CNN encodes one normalized camera image. The action network learns the direction from Gaussian noise to a demonstrated sequence of forward and lateral commands. Training scales these commands by the largest absolute planar speed in the training split. A horizontal flip mirrors the entire sequence. The default horizon is one command. For a four-command plan, train with `--horizon 4`. Windows end at trial boundaries, trimmed idle periods and recording gaps longer than two nominal frame periods.

### Train with DINOv2

```sh
python -m pip install "transformers>=4.45,<5" safetensors
python train.py --encoder dinov2 --epochs 2 --workers 2 --seed 0 --out runs/flow-dinov2
python player.py replay --checkpoint runs/flow-dinov2/best.pt --full-trial
python player.py sim --checkpoint runs/flow-dinov2/best.pt --episodes 3
```

DINOv2 uses the same camera crop and ImageNet normalization as the CNN. The loader resizes the image to 140 × 252 pixels. The encoder discards the class token and pools the 10 × 18 patch grid into 2 × 4 regions, preserving obstacle position for steering. Training updates the projection and flow head while the backbone stays frozen. The CNN remains the default for `train.py`.

The player selects the encoder from the checkpoint. A DINOv2 checkpoint stores the learned layers and the exact revision of the pretrained backbone. The first run on a machine downloads that revision to the Hugging Face cache. With the weights cached, set `HF_HUB_OFFLINE=1` to train, replay, or simulate offline. [Pretrained weights and model card](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)

Each epoch samples plans on the validation images and scores the first command, which is the command the player uses. `metrics.jsonl` records average absolute errors for forward and lateral velocity and lateral error on turning frames, all in m/s. `best.pt` is selected by mean planar error. It contains the weights, model dimensions, horizon, Euler steps, image settings, action scale and bounds, command order, and trial split.

With `--video`, replay writes one vector overview per selected flight in `labeled_videos/<dataset>/<trial>/`. Supply `--eval-out` to keep the videos, frame-by-frame decisions and aggregate scores together.

### Review the trained policy on real flights

The DINOv2 flow-matching run in `checkpoints/flow-real80/` trained for six epochs on 64 flights. Eight validation flights selected epoch 3 with a mean planar command error of 0.0559 m/s. Eight different flights supplied the final test. Each split includes staff recordings, the team's initial batch and its newest batch. That newest batch was trials 69–80, which have since been removed as corrupted, so this checkpoint and its results are not reproducible on the current dataset. [Trial IDs](checkpoints/flow-real80/split.json) · [Training metrics](checkpoints/flow-real80/metrics.jsonl)

Open an existing overview or generate another one from the saved checkpoint.

```sh
python player.py review labeled_videos/real_eval/flow-real80-test/trial_13 --frame 19
python player.py replay --checkpoint checkpoints/flow-real80/best.pt --test-split --video --eval-out labeled_videos/real_eval/my-test-review
```

The native reviewer starts paused. Use **A/D** or the arrow keys to step one frame, **Space** to play or pause, the **Frame** slider to scrub, and **Q** to close. It uses the timestamps in the adjacent decision log for playback.

Each video pairs the real camera image with the pilot's measured path. The bright trail ends at the current timestep. Teal shows the policy proposal, orange shows the pilot's command, and purple shows measured motion. The compass points forward at the top and left on the left. Arrow length gives speed on a shared scale. The map shows those same velocities at the drone's position, scaled to one second. The heading gap is the angle between the arrows and is omitted for speeds below 0.01 m/s.

The collector records global estimator velocities and yaw. The player rotates measured velocity into the horizontal body frame used by the flight commands. It records those components, both heading gaps, positions, original timestamps and frame indices in `decisions.jsonl`. Video playback uses the mean recording cadence. [Bitcraze estimator variables](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/api/logs/) · [Crazyflie coordinate system](https://www.bitcraze.io/documentation/system/platform/cf2-coordinate-system/) · [Hover setpoint frame](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/api/cflib/crazyflie/commander/)

The policy proposes a command on every recorded frame before the first 3.05 m crossing. The imitation score uses the eligible training-style windows, which trim leading and trailing pilot idle frames. After the crossing, the video continues with the real pilot footage and marks the handoff. The pilot determined the motion and subsequent camera views during these recordings.

| Held-out result | DINOv2 flow policy | Constant 0.2 m/s forward |
| --- | ---: | ---: |
| Mean absolute error across forward and lateral commands, 2,413 frames | 0.0770 m/s | 0.0570 m/s |
| Lateral error on 984 pilot turning frames | 0.1726 m/s | 0.2000 m/s |

Trial 13 reaches the distance threshold at frame 345. That test split also included trial 75, from the removed pink-pole batch. Its overview was deleted with the corrupted data, but `summary.json` still counts it. [Trial 13 overview](labeled_videos/real_eval/flow-real80-test/trial_13/decisions.mp4) · [All eight results](labeled_videos/real_eval/flow-real80-test/summary.json)

### Pause and resume training

During training, press Ctrl+C once in the training terminal. You can also request a pause from a second terminal in `FinalProject/`.

```sh
python train.py --pause runs/flow-real80-resumable
```

The trainer finishes the current epoch, saves the weights and AdamW optimizer state in `latest.pt`, then exits. The pause command creates a `PAUSE` file in the run directory, which the trainer consumes at the epoch boundary. To schedule a pause when launching or resuming, add `--pause-after 3` for epoch 3. Every completed epoch prints its duration and an estimate of the remaining time.

Resume with `python train.py --resume runs/flow-real80-resumable`. The run restores its split, weights, optimizer and completed epoch count. Set `--epochs` to change the total number of epochs. To start a fresh run on the clean data, run `python train.py --split il_dataset/split_clean68.json --encoder dinov2 --epochs 6 --workers 2 --out runs/flow-clean68`. That split keeps the `flow-real80` assignments for trials 1–68.

### Train with the pole masks

```sh
python train.py --split il_dataset/split_clean68.json --encoder dinov2 --epochs 6 --workers 2 --mask-augment 0.7 --out runs/flow-real80-maskaug
python player.py replay --checkpoint runs/flow-real80-maskaug/best.pt --test-split --full-trial
```

`--mask-augment 0.7` uses the cached SAM masks and camera effects on 70% of training observations in place of the default affine transform and color jitter. It keeps the other observations at their recorded appearance. Either kind of training observation can be mirrored with its steering labels. Validation and test use the original recordings. Resume restores the saved augmentation probability.

Test a distance-triggered landing on a recorded flight using the included checkpoint.

```sh
python player.py replay --checkpoint checkpoints/flow-setup/best.pt --trial 41 --land-after-m 1.0 --video
```

Replay, simulation and live flight start landing after **305 cm (3.05 m)** of forward displacement. Set `--land-after-m` to override the threshold in meters. Replay measures forward displacement from the first recorded x position, reports the first crossing and scores steering only on earlier frames. The distance-specific video marks the handoff over the original footage. Held-out trial 4 crosses the default threshold at frame 288 (3.053 m). Trial 41 ends below 3.05 m and reports a null landing event. Use `replay --full-trial` to reproduce the validation score over every eligible frame.

### Test the checkpoint in simulation

```sh
python player.py sim --checkpoint checkpoints/flow-setup/best.pt --episodes 3 --results runs/simulation/cnn-3.05m.json
python player.py sim --checkpoint checkpoints/flow-setup/best.pt --layout center --episodes 1 --video
python player.py sim --checkpoint runs/flow-real80-maskaug/best.pt --layout center slalom mirrored --appearance pink-poles --episodes 2 --results runs/simulation/maskaug-pink.json --video --video-dir runs/simulation/videos
```

MuJoCo starts the drone in a 0.5 m hover. At 20 Hz, the player reads the simulated forward camera and sends the first command in the sampled plan. The next camera view depends on that motion. The course provides an open lane, a center pole and two mirrored slaloms. Each seed changes the policy's sampled noise. Use `--layout` to select courses and `--seed` to set the first seed.

Use `--appearance pink-poles` or `--appearance dim-room` to test a color or lighting change while keeping the course geometry and control settings fixed. Pair the same layouts, appearance and seeds when comparing checkpoints.

At the requested forward displacement the player commands zero horizontal speed and descends at 0.2 m/s. A successful episode requires floor contact inside the 0.5 m square goal. The report records the reason, time and forward distance at the start of descent, along with the final position and outcome. With `--video`, the first episode per layout goes in `labeled_videos/simulation/` by default. Use `--video-dir` to save the clips alongside a benchmark report. By default (`--realism nominal`) the model uses fixed attitude and instant velocity tracking in a synthetic room. `--realism calibrated` uses the room, camera and dynamics fitted to the real flights (next section).

### Calibrate the simulator to the real flights

```sh
python sim_calibration.py fit          # about 15 minutes; writes sim_calibration/
python sim_calibration.py compare      # real | nominal | calibrated frames in sim_calibration/compare.jpg
python sim_calibration.py gap --checkpoint checkpoints/flow-dinov2/best.pt
python player.py sim --checkpoint checkpoints/flow-dinov2/best.pt --realism calibrated --episodes 3 --video
```

`fit` measures the simulator from trials 1–68:

| Quantity | How it is measured | Fitted value |
| --- | --- | --- |
| Command to velocity | first-order lag with dead time, fitted to body-frame velocity on trials 39–68 | gain 1.02 / 0.98, lag 0.10 s, **delay 150 ms** |
| Velocity disturbance | residual of that fit | 0.015 / 0.022 m/s |
| Camera tilt | logged pitch and roll against acceleration | 4.1° / 4.3° per m/s² (correlation 0.92) |
| Camera latency | lag between image shift and logged lateral velocity | 0 frames behind the estimator |
| Lens and room | ray-cast turf, end panel and white surfaces from each frame's logged pose and fit them to 300 real frames | equidistant fisheye f ≈ 230 px, mount tilt ≈ 1°, end wall ≈ 4.2 m, turf ≈ 3.9 m wide |
| Prop guards | per-trial median of the static dark pixels | 46 real RGBA templates, one drawn per episode |
| Colours, noise | real medians, then rendered and corrected until they match | within 1 grey level; pixel noise σ 5.6 |

Two independent checks agree with the lens fit. Image shift during yaw gives about 200 px/rad, which underestimates because the yaw rate is noisy. Pole widths over their floor contact point give a 0.10 m diameter.

The calibrated camera renders a five-face cube map and remaps it through the fitted fisheye, the mount tilt and the acceleration tilt. It composites a real guard template, blurs, adds noise and JPEG-compresses the frame. Commands reach the drone 150 ms late with the fitted gain and disturbance. The room is still flat-shaded: real frames show netting, windows and clutter, so the gap remains large. A linear classifier on the DINOv2 policy's features separates real from calibrated sim frames 99.3% of the time, against 99.8% for the nominal sim. The feature distance falls 28% (`sim_calibration/gap-*.json`).

The calibrated simulator ranks the clean checkpoints differently. Each cell counts touchdowns inside the goal for seeds 0–2 at 3.05 m. [Reports and videos](runs/simdemo-calibrated/)

| Checkpoint | Simulator | Open | Center pole | Slalom | Mirrored | In goal | Pole hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN `flow-setup` | nominal | 3/3 | 2/3 | 0/3 | 3/3 | 8/12 | 1 |
| CNN `flow-setup` | calibrated | 2/3 | 1/3 | 0/3 | 0/3 | 3/12 | 2 |
| DINOv2 `flow-dinov2` | nominal | 0/3 | 1/3 | 0/3 | 2/3 | 3/12 | 2 |
| DINOv2 `flow-dinov2` | calibrated | 3/3 | 1/3 | 0/3 | 0/3 | 4/12 | 5 |

Neither simulator has been checked against closed-loop real flights yet. After a live flight with `--eval-out`, compare its outcome with the same checkpoint in both simulators.

### Results on the included checkpoints

The earlier `flow-setup` and `flow-dinov2` checkpoints used the same 54 training trials and 14 held-out trials from the first 68 flights. Command errors below use all 3,709 held-out frames, including 1,473 turning frames. Simulation uses the default 3.05 m landing distance and seeds 0–2 per layout. Each course column counts touchdowns inside the goal.

| Encoder | Mean planar error (m/s) | Lateral error on turns (m/s) | Open | Center pole | Slalom | Mirrored | Total in goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.0712 | 0.1747 | 3/3 | 2/3 | 0/3 | 3/3 | 8/12 |
| DINOv2-S/14 | 0.0672 | 0.1574 | 0/3 | 1/3 | 0/3 | 2/3 | 3/12 |

DINOv2 crossed 3.05 m and touched down in 10 episodes. Three touchdowns were inside the goal and seven missed laterally. Two flights hit a pole before the handoff. On the center-pole course, seed 0 handed off at 3.0508 m and reached the floor 2.51 seconds later. [CNN results at 305 cm](labeled_videos/simulation/cnn-3.05m-results.json) · [DINOv2 results at 305 cm](labeled_videos/simulation/dinov2-3.05m-results.json) · [DINOv2 landing video at 305 cm](labeled_videos/simulation/flow-dinov2-best-center-seed0-3.05m.mp4)

At the earlier 2.5 m threshold, the CNN landed inside the goal in 8/12 runs and DINOv2 in 1/12. [CNN results at 2.5 m](labeled_videos/simulation/cnn-results.json) · [CNN center-pole video](labeled_videos/simulation/flow-setup-best-center-seed0-2.5m.mp4) · [DINOv2 results at 2.5 m](labeled_videos/simulation/dinov2-results.json) · [DINOv2 landing video at 2.5 m](labeled_videos/simulation/flow-dinov2-best-mirrored-seed2-2.5m.mp4)

An always-forward command of 0.2 m/s has a mean planar error of 0.0408 m/s on this split and a lateral error of 0.2000 m/s during turns. Many recorded frames command straight flight, which makes overall command error a poor predictor of obstacle-course success.

On an RTX 4070 Laptop GPU, raw-frame preprocessing and plan generation took a median of 13.2 ms for DINOv2 (95th percentile 18.2 ms) and 4.1 ms for the CNN (95th percentile 6.8 ms). These timings cover 96 calls after warm-up using frames from trial 41. Camera capture and radio transmission were outside the measurement.

The DINOv2 training run selected epoch 1 of 2. After installing its dependencies, rerun the included checkpoint directly from `FinalProject/`.

```sh
python player.py sim --checkpoint checkpoints/flow-dinov2/best.pt --layout center --seed 0 --episodes 1 --video
python player.py replay --checkpoint checkpoints/flow-dinov2/best.pt --trial 4
```

## 6. Fly a checkpoint

For a physical closed-loop evaluation, supply the drone's radio channel, the receiver index and a new recording directory. In PowerShell, replace the values of `$channel` and `$camera` with the ones verified for your drone.

```powershell
$channel = Read-Host "Drone radio channel"
$camera = Read-Host "Receiver camera index"
python player.py live --checkpoint checkpoints/flow-real80/best.pt --group $channel --camera $camera --eval-out labeled_videos/real_eval/flight-01
```

After the operator confirms takeoff, the player anchors the distance rule at the stabilized hover. Each steering command comes from a newly read camera frame following the previous dispatch. The drone's motion changes its next observation. At 3.05 m forward the player stops horizontal steering and starts the controlled descent. The 25-second navigation limit and stale-camera and estimator checks also end navigation.

The run records the camera image behind each command accepted by the motion commander. It pairs that image with the most recent estimator sample received by its host capture time. After landing, `decisions.mp4` shows sent-command and measured-motion vectors. `decisions.jsonl` contains command and timing data, `telemetry.jsonl` continues through descent, and `events.jsonl` records the handoff, landing and disarm calls. The logs distinguish an issued command from its measured physical response.

```sh
python player.py live --checkpoint runs/course/best.pt --group 1 --camera 0
```

Live flight uses the 3.05 m threshold automatically. For a one-meter test, add `--land-after-m 1.0`. The player anchors `stateEstimate.x` after the takeoff hover. At the first measured crossing it stops horizontal motion and hands control to `MotionCommander.land()`, which descends at 0.2 m/s. After landing it disarms the drone. The live and simulated navigation time limits both default to 25 seconds. Use `--seconds` to change that limit. Expired position data and operator abort can also initiate landing.

Choose your radio channel and receiver camera index. For a 640×480 MJPEG receiver, pass `--stream-url URL` in place of `--camera`. The player checks camera inference and the estimator on the ground. Press Enter to take off. The flight uses the collector's 0.5 m height and three-second hover, then sends the first action of each fresh plan at up to 20 Hz. The policy commands zero vertical speed and yaw rate. Ctrl-C, the time limit, a camera error or an expired command initiates landing and disarming. The default maximum command age is 0.5 seconds.

To use the policy in another player, load once with `FlowMatchingPolicy.from_checkpoint(path)`. Call `policy.plan_frame(raw_bgr)` for a NumPy array of shape `[horizon, 4]` ordered `vx, vy, vz, yaw_rate`. Raw receiver frames go through the saved crop and resize. Offline replay uses the dataset's preprocessed JPEG observations.

## 7. Demo day: flights

See slides 29-30 of Lecture 20 for details on how your flights will be scored. As mentioned there, you will have two flights under nominal conditions, 1 flight under a lighting change, and 1 flight with different colored obstacles.

## 8. Demo day: 4–5 slides

Along with flying your policy on demo day, present **4–5 slides** on your technical approach. For example:

- **Model:** neural network architecture, inference latency, etc.
- **Data:** how many additional demos you collected, how you flew them, and anything you filtered, cleaned, or weighted.
- **Training:** loss, data augmentation, how long you trained, and how you picked the final checkpoint.
- **What you tried:** the alternatives you compared, what didn't work, and how the final model does in flight.

We hope you enjoy the project! 

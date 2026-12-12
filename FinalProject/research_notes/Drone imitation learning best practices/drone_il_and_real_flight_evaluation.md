# Vision-based imitation learning for small and nano drones, and how real flights are evaluated

Scope note: this covers (a) what successful drone IL and end-to-end visuomotor systems did, weighted toward the Crazyflie class, and (b) how papers evaluate real flights and compare policies statistically. The user's setup: Crazyflie 2.1 Brushless with a flow deck, vx/vy velocity commands at 20 Hz through cflib MotionCommander, an analog 5.8 GHz FPV feed to a laptop, a conditional flow-matching policy on frozen DINOv2 features, about 91 keyboard demos, a ~3 m slalom of coloured poles, sim used only for evaluation. Sim-trained work is listed only as context.

## Q1. What did successful nano-drone / small-drone end-to-end visuomotor systems do (architecture, input, action space, data, augmentation, covariate shift, control rate, latency)?

### Takeaway
The most successful real nano-drone learned navigators (DroNet to PULP-DroNet v3) use a small CNN on one grayscale frame. It outputs a continuous yaw rate plus a collision probability that scales forward speed, and both outputs are low-pass filtered before the flight controller. They are trained on tens of thousands of labelled human-piloted frames, with simple photometric and geometric augmentation. Very low-data human-demo IL that holds up in real flight is rare. The closest precedent is Ross et al. 2013, which handled covariate shift with DAgger, iteratively adding human-relabelled on-policy data.

### Cited Findings
**DroNet (Loquercio et al., RA-L 2018)**
- An 8-layer residual CNN takes one 200x200 grayscale frame and outputs a steering angle and a collision probability. It was trained on car/bicycle data: Udacity driving for steering and a separately collected collision set. It flew outdoors at altitude and indoors in parking lots and corridors, and runs in real time even on a CPU. — [DroNet project page](https://rpg.ifi.uzh.ch/dronet.html); [rpg_public_dronet GitHub](https://github.com/uzh-rpg/rpg_public_dronet); [DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf)

**PULP-DroNet on Crazyflie (Palossi et al. 2018–2019)**
- DroNet was ported to a PULP-Shield on a Crazyflie 2.0 and ran at up to 18 fps fully onboard. A 27 g nano-UAV achieved closed-loop autonomous navigation with all processing onboard. — [arXiv 1805.01831](https://arxiv.org/pdf/1805.01831v2); [arXiv 1905.04166](https://ar5iv.arxiv.org/html/1905.04166)
- Deployment on a Crazyflie 2.1 gave a 2x smaller memory footprint and a 1.6x speedup over the hand-crafted CNN. It also added a more robust flight-controller integration for cases where the network output is weak. — [JETCAS paper](https://cris.unibo.it/bitstream/11585/847044/1/JETCAS_redux.pdf)

**PULP-DroNet v3 / Tiny-PULP-DroNet v3 (Lamberti et al. 2024, arXiv 2407.12675). Most relevant Crazyflie IL data point**
- Data: a human pilot flew a Crazyflie 2.1 with an AI-deck. The log has about 66k labelled images (~600 MB) from 301 sequences in 20 environments. Each frame is grayscale QVGA, with the pilot's normalized yaw-rate stick input (-1 to +1), the state estimate, and front ToF distance. — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)
- Labels: steering comes straight from the pilot's yaw-rate command, so this is behaviour cloning of a human pilot. Collision is binary: an obstacle in the line of sight closer than 2 m. Frames with zero yaw were partly dropped to reduce straight-flight bias. — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)
- Augmentation: random horizontal flip, brightness change, vignetting, and blur. This took about 66k images to about 124k. The 70/10/20 split was by sequence. — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)
- Outputs and loss: collision probability (BCE) plus yaw-rate regression (MSE). The collision term is off for the first 10 epochs. Forward velocity and yaw rate each go through a first-order low-pass filter (alpha = 0.3) before the controller. — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)
- Rate: on GAP8, Tiny-PULP-DroNet v3 runs at 139 fps, v3 at 34 fps, and v2 at 19 fps, at about 100 mW. The Crazyflie runs attitude control at 500 Hz and position control and estimation at 100 Hz. — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)

**Ross et al. 2013, MAV forest flight with DAgger (arXiv 1211.1690)**
- A small quadrotor flies through natural forest at low altitude with one cheap camera, at a constant speed of up to 1.5 m/s. It learns to adjust heading to avoid trees from "a small set" of human pilot demonstrations using modern IL (DAgger). It was tested indoors in a controlled setting and outdoors in real forests. — [arXiv 1211.1690](https://arxiv.org/abs/1211.1690)

**Giusti et al. 2016, forest trail (RA-L)**
- Trail perception is framed as 3-class classification (left, straight, right) with a deep CNN. Data came from a hiker wearing a head-mounted three-camera rig, so the side cameras supply "off-course" views that act as built-in recovery labels. It was demonstrated on a quadrotor MAV, and the dataset (~14 GB) is public. — [EPFL Infoscience](https://infoscience.epfl.ch/record/218621); [Zenodo dataset](https://zenodo.org/record/7755647)
- Caveat: a later paper reports label noise in that dataset, from the hiker hesitating at sharp turns. — [arXiv 1806.03626](https://arxiv.org/pdf/1806.03626)
- NVIDIA TrailNet (IROS 2017) extended the approach for low-flying autonomous trail following. — [TrailMAV IROS 2017](https://research.nvidia.com/sites/default/files/pubs/2017-09_Toward-Low-Flying-Autonomous/TrailMAV-IROS2017.pdf)

**NanoFlowNet (Bouwmeester, Paredes-Vallés, de Croon, ICRA 2023)**
- Dense optical flow runs in real time on a 34 g Crazyflie with an AI-deck. Obstacle avoidance computes yaw rate by comparing flow in the left and right image halves. The flow deck is used only for positioning. Flights ran in open and cluttered arenas with OptiTrack ground truth. This is not IL. — [arXiv 2209.06918](https://arxiv.org/pdf/2209.06918)
- A known limitation: flow-based avoidance needs enough motion and struggles with obstacles directly ahead. — [TU Delft repository](https://repository.tudelft.nl/file/File_90ca5925-9d0f-4105-aac8-a2429f57ffac?preview=1)

**Frozen foundation-model features plus a small policy head (closest analogue to DINOv2 + flow matching)**
- Flex (MIT, 2024): a frozen VLM encoder (BLIP-2; FLAVA and ALBEF also tried) feeds patch-wise features to a small trained head. Actions are continuous vx, vy, vz and yaw rate. Training used 300 simulated demos (22,844 frames). Real deployment streamed images over Wi-Fi to a laptop GPU, with inference just over 1 Hz. A small ViT head beat Conv by 10 or more points and was much smoother. An MLP head almost completely failed out of distribution. About 64 patches (8x8 tokens) were needed for ~90% sim success. — [Flex arXiv 2410.13002](https://arxiv.org/html/2410.13002v2)
- Flex's real-world evaluation is qualitative only: no trial counts and no success rate, just example runs. — [Flex arXiv 2410.13002](https://arxiv.org/html/2410.13002v2)
- DINOv2 caution (ground and mobile manipulation, not drones): in a Spot study, ResNet18 and DINOv2 policies "fail completely" by memorizing spatial layouts. — [UMN thesis](https://conservancy.umn.edu/server/api/core/bitstreams/17b02e84-0f6e-4d40-9f43-efc573d0e9e5/content)
- DINOBot (manipulation) argues that IL on DINO-ViT features is very data-efficient. — [DINOBot arXiv 2402.13181](https://arxiv.org/pdf/2402.13181v1.pdf)
- LIMO (ETH, 2026) uses a DINOv2 backbone for ground-robot goal navigation. It augments a few expert demos with planner-generated trajectories because demos are scarce. — [arXiv 2601.17815](https://arxiv.org/pdf/2601.17815)

**Generative / diffusion drone work (2024–2025)**
- DroneDiffusion (ICRA 2025) applies the Diffusion Policy framework to quadrotor residual dynamics, not a visuomotor policy. Real flights were run, and inference was not onboard. — [arXiv 2409.11292](https://arxiv.org/html/2409.11292v2)
- FlightDiffusion (2025) uses diffusion to generate action-annotated FPV flight data for training navigation policies. Real-flight tests were not confirmed. — [arXiv 2509.14082](https://arxiv.org/pdf/2509.14082v1)

**Sim-trained context (not recommended for this project)**
- Bhattacharya et al. (UPenn, 2024/25): behaviour cloning from a privileged expert, on depth images. A ViT plus recurrent model transferred zero-shot to hardware at up to 7 m/s. — [arXiv 2405.10391](https://arxiv.org/html/2405.10391v3)
- SOUS VIDE (Stanford, 2024): BC trained in a Gaussian-splat sim with 100k–300k pairs, outputting thrust and body rates at 20 Hz on an Orin Nano. More data beyond that range added little. The paper adds no explicit latency compensation. — [arXiv 2412.16346](https://arxiv.org/html/2412.16346v2)
- RL bootstrapped with IL for vision racing (Xing et al. 2024): RL fine-tuning beat IL alone by about 0.4 s per lap over 10 real laps. — [arXiv 2403.12203](https://arxiv.org/html/2403.12203v1)
- Nano-drone racing sim-to-real with PULP-DroNet: vanilla PULP-DroNet scored lowest in sim. — [arXiv 2312.08991](https://arxiv.org/pdf/2312.08991)

**Analog video, latency, noise**
- AnalogDepth (2026): analog VTX produces spatially structured degradations that differ from AWGN. A noise bank built from real FPV recordings beat Gaussian-noise augmentation for depth estimation. — [arXiv 2609.24312](https://arxiv.org/pdf/2609.24312)
- Latency randomization ranges used for Crazyflie vision policies: camera latency 20–60 ms, action latency 0–20 ms, plus frame drops and camera-mount perturbations. — [Crazyflow arXiv 2606.01478](https://arxiv.org/pdf/2606.01478)
- Air Learning: measure the real latency distribution with hardware-in-the-loop, then inject sampled delays during training. — [arXiv 1906.00421](https://arxiv.org/pdf/1906.00421)

### Inferences
- Action space: the best-documented real Crazyflie IL (PULP-DroNet) uses a continuous lateral or steering command plus a gated forward speed. Forward speed is not free-form; it is scaled by collision confidence and low-pass filtered. Classification (Giusti's 3 classes) also worked, mostly for trail following. For keyboard demos, which are discrete in effect, a policy over continuous vx/vy is reasonable. Smoothing the output, as PULP-DroNet does with alpha = 0.3, or chunked actions likely matter as much as the head type.
- Data volume: 91 demos is roughly two orders of magnitude fewer frames than PULP-DroNet's 66k. Frozen pretrained features (Flex, DINOBot) are the main argument that small data can work. The DINOv2 "memorizes layout" failure is a real risk when pole layouts change.
- Covariate shift: the precedents are DAgger with human relabelling (Ross 2013) and off-axis cameras that give recovery labels (Giusti). Collecting deliberate recovery demos (start off-line, steer back), or DAgger-style human corrections during autonomous flights, is the evidence-backed real-data route.
- Analog FPV: train-time augmentation built from real recorded analog artifacts (tearing, colour noise, dropouts) is better supported than Gaussian noise. Measure the end-to-end camera-to-command latency on the actual pipeline; analog FPV plus capture card plus DINOv2 plus 20 Hz commands is likely 50–150 ms. Then either inject delay into training or verify it is small next to the action horizon.
- DroNet's control mapping, from memory and to be checked against the PDF: v_k = (1-alpha) v_{k-1} + alpha (1-p_coll) V_max with alpha = 0.7, and similar smoothing on steering. This matches the alpha = 0.3 filter weight reported in PULP-DroNet v3 (complementary convention).

### Gaps
- I could not extract DroNet's real-flight numbers (filter constants, distance-before-crash results); the PDF would not parse.
- I could not extract Ross et al. 2013's exact DAgger iteration count, data size, or failure-rate results (the full PDF was too large to fetch). The abstract is cited only for what it says.
- I found no peer-reviewed paper that trains a diffusion or flow-matching visuomotor policy from human demos and flies it on a real nano-drone. I also found no Crazyflie IL paper that uses an analog FPV camera, and no drone-specific DINOv2 + IL paper.
- Not covered for lack of tool budget: Kaufmann's "Deep drone acrobatics" and "Champion-level drone racing" (both sim/RL-trained; context only), NavDP, Tello student IL projects, and the "Fully onboard AI-powered human-drone pose estimation" paper.

## Q2. How do drone navigation papers evaluate real flights (success definitions, collisions, distance, trials, layouts, statistics, baselines)?

### Takeaway
Drone papers usually run 5 to 30 trials per condition on a fixed, mocap-instrumented course. They report success counts per segment or per condition, often with collisions per metre, tracking error, and average speed, and compare against the previous version of their own system. They almost never report confidence intervals. The robot-learning methods literature (Kress-Gazit et al. 2024; STEP 2025) says this is underpowered: 10–20 trials cannot separate policies that differ by 10 points. It recommends predefined success criteria, interleaved blind A/B runs in one session, raw counts with interval estimates, failure-mode taxonomies, and sequential tests that allow early stopping.

### Cited Findings
**Drone-paper protocols**
- PULP-DroNet v3: a U-shaped corridor, 2 m wide, with 1 m obstacles, split into three segments (straight with 2 obstacles; 180-degree turn; straight with 2 obstacles). There are two scenarios, static, and static plus a dynamic obstacle that appears and is removed after 5 s. Target speeds are 0.5, 1.0, and 1.5 m/s, with 5 runs per network and speed (90 flights total) and 24-camera Qualisys mocap at 100 Hz. Metrics are per-segment success counts (x/5) and average speed. The baseline is the previous version (v2), and the environment was unseen during training. — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)
- PULP-DroNet v3 results: v3 completed the full static path in 4/5 runs at 0.5 m/s, and Tiny-v3 in 5/5. The v2 baseline never cleared segment 1. With the dynamic obstacle, v3 completed 3/5, 5/5, and 2/5 at 0.5, 1.0, and 1.5 m/s. (The paper's table and text are slightly inconsistent for one cell.) — [arXiv 2407.12675](https://arxiv.org/html/2407.12675)
- SOUS VIDE: 105 hardware flights over 4 scenes and 9 conditions. Metrics are completion category, collision rate (collisions per metre), trajectory tracking error (m), and proximity percentile (fraction of path within 30 cm of reference). Trials per condition: 5 for ablations and robustness, 15 for multi-objective and clutter, 30 for an extended trajectory. Perturbations: lighting at 40%, people moving through the scene, removed or occluded landmarks, +30% payload, and leaf-blower gusts. Example results: 23/30 on the extended trajectory (0.02 collisions/m) and 13/15 in clutter without mocap. — [arXiv 2412.16346](https://arxiv.org/html/2412.16346v2)
- GAP*flow (Crazyflie 2.1, 2026): evaluates obstacle avoidance, lane following with 45 and 90 degree turns, flight distance, and generalization to unfamiliar environments. It reports a braking-speed/braking-space ratio against a PULP-DroNet baseline. Its arXiv ID looks unusual, so verify before citing. — [arXiv 2607.12593](https://arxiv.org/pdf/2607.12593)
- Falcon/FalconGym (sim-IL, larger quad): 30 hardware flights over 3 tracks and 120 gates, reported as 95.8% gate success with 10 cm mean error through 38 cm-radius gates. This is an example of counting per gate rather than per run. — [arXiv 2503.02198](https://arxiv.org/pdf/2503.02198v2)
- Flex: real flights reported only qualitatively, with no counts. Many drone-IL papers do this. — [Flex arXiv 2410.13002](https://arxiv.org/html/2410.13002v2)

**Best-practice methodology (Kress-Gazit et al. 2024, "Robot Learning as an Empirical Science: Best Practices for Policy Evaluation", arXiv 2409.09491)**
- Define success criteria in detail before trials, ideally written by someone other than the evaluator. In their example, three authors disagreed 2–1 on whether one episode succeeded. — [arXiv 2409.09491](https://arxiv.org/html/2409.09491v1)
- Control initial conditions with image overlays or floor markings. Run all policies in the same session, interleaved and blind to the evaluator, so lighting and other drift affects all of them equally. Keep demonstrators and evaluators separate, and use the same evaluator across comparisons. — [arXiv 2409.09491](https://arxiv.org/html/2409.09491v1)
- Monitor for distribution shift. One policy fell from 13/20 to 0/8 on the same initial conditions after a lab rearrangement. — [arXiv 2409.09491](https://arxiv.org/html/2409.09491v1)
- Go beyond success rate: use sub-goal rubrics (one policy had 17% overall success but completed one sub-goal in 23/23), STL robustness margins, smoothness (SPARC, velocity-peak counts), and task-specific measures. — [arXiv 2409.09491](https://arxiv.org/html/2409.09491v1)
- Statistics: report counts, not just percentages, and use interval estimates or a Bayesian analysis. Examples: 15/18 vs 11/17 gives only about a 0.11 posterior probability that B beats A under a uniform prior, and 13/20 vs 14/20 cannot be told apart. — [arXiv 2409.09491](https://arxiv.org/html/2409.09491v1)
- Failure modes: categorize failures with frequency and video. Similar success rates can hide different failures (one policy failed at grasp 6/7 times, the other at placement 6/6). Report in- vs out-of-distribution initial conditions, the timing and ordering of runs, and release raw rollouts. — [arXiv 2409.09491](https://arxiv.org/html/2409.09491v1)

**Sequential testing (STEP: "Is Your Imitation Learning Policy Better than Mine?", TRI 2025, arXiv 2503.10966)**
- Most IL evaluations use about 10–60 trials. Adding trials after looking at batch results is p-hacking, and repeatedly applying Barnard's test inflated Type-I error in their simulation. STEP fixes alpha and N_max up front, then decides after each paired trial (pi_1 better, pi_0 at least as good, or no decision). It cuts trials by up to 32% while keeping error control. Code: tri-ml.github.io/step. — [arXiv 2503.10966](https://arxiv.org/html/2503.10966v4); [STEP project page](https://tri-ml.github.io/step)
- It assumes i.i.d. initial conditions and Bernoulli outcomes. The paper recommends setting N_max as large as you can afford, because easy comparisons stop early anyway. — [arXiv 2503.10966](https://arxiv.org/html/2503.10966v4)
- Gap sizes: a 36-point hardware gap was decided in about 17–20 trials and a 52-point gap in 7–8. A 10-point gap (0.59 vs 0.68) needs about 500 trials; at N = 100 no method reached significance. — [arXiv 2503.10966](https://arxiv.org/html/2503.10966v4)
- A 2026 survey cites about 356 trials per policy to separate 0.6 from 0.7 at alpha = 0.05 with 80% power. — [Physical AI survey, arXiv 2610.21171](https://arxiv.org/pdf/2610.21171)
- N-SCORE (2026) extends sequential comparison to continuous partial-credit progress metrics. This fits "distance flown before failure" or "poles passed" for a slalom. — [arXiv 2603.13616](https://arxiv.org/abs/2603.13616)

### Inferences
- Suggested protocol for the slalom. This synthesizes the sources above; it is not taken from any single paper.
  1. Pre-register a success definition: land past 3.05 m, with no pole contact and no net or ground contact before the line. Also record partial credit: poles correctly passed, distance before failure, and human interventions.
  2. Use a fixed set of K layouts (some seen, some held-out colours or positions) and randomize which layout comes next.
  3. Interleave policies in an ABAB or randomized order within each battery, so battery voltage and lighting drift hit every condition.
  4. Mark the start pose on the turf.
  5. Report x/n with a Wilson or Clopper-Pearson 95% interval. As standard binomial statistics (not from the sources), 8/10 has a Wilson 95% CI of about [0.49, 0.94], which shows why n = 10 per condition supports only coarse claims.
  6. Use STEP or Barnard/Fisher for A/B comparisons, and N-SCORE-style tests for progress metrics.
  7. Log failure categories (clipped pole, wrong side, drift into net, late or no landing, video dropout) with video.
- Comparison baselines seen in the literature: previous version or ablations (PULP-DroNet, SOUS VIDE), a human pilot, and simple non-learned controllers. For this project, the natural baselines are a scripted open-loop trajectory for the known layout, a human keyboard pilot (success rate and time), and ablations (no augmentation, MLP head vs flow-matching head, different frame stacks).
- Fly at least 20–30 trials per main condition when the goal is to claim a difference. For headline numbers with intervals, 10 per condition is the floor and gives very wide intervals.

### Gaps
- I found no drone-specific evaluation standard or checklist. The best-practice and statistics papers are manipulation-focused, but their methods transfer directly.
- I found no drone navigation paper in this search that reports confidence intervals or human interventions per flight. That suggests it is rare, but this was not a systematic survey.
- I could not verify the exact "mean distance before failure" metric definitions in DroNet or Ross 2013, as noted in Q1 Gaps.

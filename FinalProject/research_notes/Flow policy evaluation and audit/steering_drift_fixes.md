# Practical fixes for poor steering, multimodal action choice and constant lateral drift in small-data vision imitation policies (Crazyflie pole course, frozen DINOv2 + flow-matching head)

Scope reminder: about 68 teleop demos (about 22k frames at 20 Hz). Discrete keyboard-style pilot commands, with vy = 0 on most frames and about 40% turning frames. Observed problems: offline MAE worse than a constant-forward baseline, turn-direction agreement about 50%, false-turn rate about 0.7, closed-loop drift to the right in sim, and jitter from fresh noise every frame. Hardware: one RTX 4070 laptop GPU. Deadline: days to two weeks.

Draft ranking for the report writer (the reasoning is in the Inferences sections below):
1. **Remove the left/right bias.** Mirror-flip images, negate vy, and audit the vy label mean. Impact high, effort hours.
2. **Rebalance or reweight turning frames, or switch vy to a 3-class head** (left/straight/right, plus an optional offset). Impact high, effort about 1 day.
3. **Stop per-frame independent resampling.** Use a fixed/warm-start noise, or chunk prediction with receding-horizon execution, or temporal ensembling/EMA, or BID-style selection. Impact high on jitter and mode switching, effort hours to 1 day.
4. **Keep spatial DINOv2 information** (patch tokens with attention pooling, not CLS/global pool). Impact medium-high, effort about 1 day.
5. **Sim scripted-expert labels plus DAgger/DART in the calibrated MuJoCo sim, co-trained with real data.** Impact potentially highest for closed-loop robustness, effort 2-5 days.
6. **Real-drone HG-DAgger / recovery flights**, plus a PilotNet-style lateral-shift augmentation. Impact medium-high, effort 1-3 days.
7. **Fallback: a segmentation/color-threshold steering heuristic**, as a sanity baseline and demo safety net. Impact guaranteed baseline, effort about 1 day.

## Action chunking and smoothing (ACT temporal ensembling, Diffusion Policy receding horizon, BID, EMA; horizons at 20 Hz; reactivity trade-off)

### Takeaway
Predicting a chunk of future actions, then either executing part of it open-loop or blending overlapping chunks, is the standard cure for jitter and mode-switching from independent per-step sampling. Longer execution horizons trade reactivity for consistency. BID gives a principled middle ground: sample several candidates per step and pick the one most coherent with the previous chunk. It costs about 2x inference.

### Cited Findings
- ACT predicts action chunks. Chunking "reduces the effective horizon of the task by k-fold, mitigating compounding errors". Temporal ensembling queries the policy every step and averages the overlapping chunk predictions with exponential weights w_i = exp(-m*i) to smooth motion — [ACT, Zhao et al. 2023](https://arxiv.org/pdf/2304.13705)
- Practitioners report m = 0.01 as "a satisfactory balance between responsiveness and stability" for most tasks. A smaller m places more weight on recent actions, which is more reactive but less steady — [Open-TeleVision](https://arxiv.org/pdf/2407.01512)
- TACTIC used an ensembling coefficient of 0.01 for all tasks except one, where 0.1 was used "to prevent the policy from getting stuck" — [TACTIC](https://arxiv.org/pdf/2609.30969)
- Diffusion Policy uses action-sequence prediction with receding-horizon control and "commits to only one mode within each rollout". By contrast, "LSTM-GMM and IBC are biased toward one mode, while BET failed to commit". It reports a 46.9% average success improvement across 12 tasks — [Diffusion Policy project page](https://diffusion-policy.cs.columbia.edu/); [arXiv 2303.04137](https://arxiv.org/abs/2303.04137)
- The BID paper characterises the trade-off as follows:
  - Open-loop chunk execution is consistent but slow to react.
  - Closed-loop resampling every step is reactive but loses cross-step consistency.
  - In a 1D diagnostic with action horizons {1, 2, 3, 5, 7, 10}, longer horizons matched the expert better in deterministic settings, but horizon 1 was best under high noise.
  
  [BID, Liu et al. 2024 / ICLR 2025](https://arxiv.org/html/2408.17355v2)
- BID attributes vanilla closed-loop failures to independent sampling across steps: successive chunks follow different latent strategies, so the robot "oscillates between modes", producing jittery trajectories — [BID](https://arxiv.org/html/2408.17355v2)
- BID method details:
  - It samples N = 16 candidate chunks from the policy and N from a weaker policy (an early checkpoint), with mode size K = 3.
  - The backward-coherence term is a weighted L2 distance to the previously selected chunk over the overlapping steps, with decay rho = 0.5.
  - The forward-contrast term favours candidates near the strong policy's samples and away from the weak policy's samples.
  
  [BID](https://arxiv.org/html/2408.17355v2)
- BID results:
  - About 32% relative improvement over vanilla closed-loop sampling across 7 simulation tasks, and 46% combined with EMA.
  - Inference on VQ-BeT went from about 12.6 ms (1 sample) to about 25.6-27.3 ms (8-32 samples, A5000 GPU).
  - Real-world dynamic picking success roughly doubled.
  
  [BID](https://arxiv.org/html/2408.17355v2)
- BID's evaluation of simple baselines:
  - EMA blending of overlapping predictions (default lambda = 0.5) was competitive but hurt 2 of 7 tasks, and its best decay was task-dependent.
  - Averaging can produce implausible actions when consecutive chunks follow different strategies.
  - "Warmstart" (initialising the diffusion noise from the previous decision) gave mild average gains but degraded 3 of 7 tasks.
  
  [BID](https://arxiv.org/html/2408.17355v2)
- In BID's setup, Diffusion Policy predicts 16-step chunks. The real-world placing task ran at 10 Hz with 16-step chunks, about 1.6 s per chunk — [BID](https://arxiv.org/html/2408.17355v2)
- A 2026 analysis argues that chunking's benefit is not mainly temporal consistency. It credits more temporal expressivity, less compounding error, and "implicit ensembling" (behaving like an ensemble of randomized-delay policies) — [Why Does Action Chunking Improve BC?](https://arxiv.org/abs/2608.02547)
- A training-free "median temporal ensembling" variant exists for robust aggregation of chunked predictions. Only the title was seen; it was not read — [Median Temporal Ensembling](https://arxiv.org/pdf/2609.27167)

### Inferences
- **Why averaging helps and where it hurts.** Fresh noise each frame with a single-step action head is exactly the "vanilla closed-loop, independent sampling" regime BID identifies as causing mode oscillation. Any of the following should reduce jitter and left/right flip-flopping: (a) a chunk head with partial open-loop execution, (b) temporal ensembling, (c) EMA, (d) a fixed noise seed. But averaging a "left" chunk with a "right" chunk yields "straight into the pole". So **pair averaging with mode commitment** (BID-style coherence selection, or a discrete direction head with hysteresis) rather than relying on averaging alone.
- **Suggested horizons at 20 Hz** (by analogy to the 10 Hz / 16-step = 1.6 s setup above):
  - Predict about 16 steps (0.8 s) and execute about 4-8 steps (0.2-0.4 s) before replanning.
  - Or execute 1 step with temporal ensembling, m about 0.01-0.1.
  - Pole avoidance needs reactivity at closing speed, so start with an execution horizon of about 4 (0.2 s) and sweep {1, 4, 8} in sim.
- **Cheapest fix (minutes).** Use a fixed noise vector (e.g. zeros, i.e. the flow's "mean-ish" path) or warm-start the noise from the previous step, then add EMA on the output velocity (alpha about 0.3-0.5). BID found warm-start mixed, so validate in the calibrated sim.
- **BID cost fits the hardware.** BID needs a second (weaker) checkpoint and N = 8-16 samples per step. A flow head on cached DINOv2 features is cheap, so 16 samples in a batch at 20 Hz is feasible on a 4070. The backward-coherence term alone (no weak model) is a simple first version.

### Gaps
- I did not verify Diffusion Policy's exact default To/Tp/Ta values (commonly cited as To = 2, Tp = 16, Ta = 8) from the fetched pages. The project page and abstract did not list them.
- I did not confirm the original ACT default value for m from the ACT paper itself, only from downstream users.
- I found no drone-specific study of chunk length versus reactivity at 20 Hz.

## Handling multimodality (left vs right around a pole): flow matching, per-frame resampling, fixed noise/warm start, classification heads (BeT/VQ-BeT), weighting turning frames

### Takeaway
Generative heads (diffusion/flow) can represent left and right modes. But sampling them independently every frame causes mode switching, and with small data the modes may not be learned well at all. A discrete left/straight/right head (a BeT-style bin plus offset) with class rebalancing is the most direct, low-effort fix for about 50% turn-direction agreement and a 0.7 false-turn rate.

### Cited Findings
- **Diffusion Policy on multimodality.** It learns multimodal behaviour and commits to one mode per rollout thanks to sequence prediction plus receding horizon. Single-step baselines either collapse to one mode or fail to commit — [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- **Independent resampling causes mode switching.** Independent per-step sampling makes consecutive chunks follow different strategies, causing oscillation. Coherence with the previous decision keeps the policy within one mode while still reacting — [BID](https://arxiv.org/html/2408.17355v2)
- **BeT: bins plus offsets.** BeT fits k-means on actions and encodes each action as a discrete bin plus a continuous offset. The model predicts a categorical over bins plus an offset. Ablations show the bins enable multimodality and the offsets are needed for accuracy — [Behavior Transformers](https://arxiv.org/pdf/2206.11251)
- **Choice of k in BeT.** If k is too small, modes merge into one bin. If k is too large, a mode splits across bins — [Behavior Transformers](https://arxiv.org/pdf/2206.11251)
- **VQ-BeT.** It replaces k-means with hierarchical vector quantization of actions or action chunks, plus a transformer over the latents. It reports 5x (sim) and 25x (real) speedups over diffusion-based multi-pass models — [VQ-BeT](https://arxiv.org/html/2403.03181v2)
- **Steering-label imbalance biases cloned models.** Imbalanced steering data (high density at a few angles, sparse elsewhere) "can lead to a biased behaviour cloning model" — [Behavioral Cloning Models Reality Check for Autonomous Driving](https://arxiv.org/pdf/2409.07218)
- **Common practitioner fixes for steering imbalance:**
  - Randomly discard about 85% of zero-steering frames.
  - Oversample turn bins.
  - Mirror images, negate steering to symmetrise the data, then histogram-equalize.
  
  These are hobby/student sources: [manavkataria behavioral_cloning_car](https://github.com/manavkataria/behavioral_cloning_car); [Medium write-up](https://medium.com/@jmitchell1991/behavioral-cloning-self-driving-car-simulation-14531358c87e); [donghankim Behavioral-Cloning](https://github.com/donghankim/Behavioral-Cloning)
- **Theory of imbalance in BC.** Standard BC weights each behaviour by its frequency, so frequent behaviours dominate. One paper proposes a meta-gradient method to choose balancing weights automatically, evaluated on manipulation — [Towards Balanced Behavior Cloning from Imbalanced Datasets](https://arxiv.org/pdf/2508.06319)

### Inferences
- **Treat vy as categorical.** With keyboard teleop, vy is effectively categorical ({-v, 0, +v}), so a continuous generative head is modelling a 3-point distribution. A **3-way softmax for vy** (vx kept as regression, or also binned) matches the data generator exactly, gives calibrated P(left), P(straight) and P(right), and allows class-weighted or focal cross-entropy.
- **Mode-commitment logic.** Add a simple hysteresis / "commit until pole passes" rule on the logits, for example: only switch direction if P(other) > 0.6 for 3 consecutive frames.
- **Why MAE loses to constant-forward.** Offline MAE worse than constant-forward is expected when 60% of frames are straight and the model fires turns at random (false-turn rate 0.7). Per-class recall/precision for turning frames and a confusion matrix are better metrics than MAE.
- **Possible label lag.** Turn-direction agreement of about 50% (chance for a binary choice) suggests the visual features do not encode where the pole is relative to image centre. That points to the pooling issue below and to possible label timing lag: keyboard reaction delay means the turn label may lead or lag the visual cue. Shift labels by -2 to +5 frames and check which offset maximises agreement.
- **Ordering of loss fixes.** Inverse-frequency class weights or focal loss on the turn classes are easy to add (hours). Undersampling straight frames is equivalent and simpler. Check that the false-turn rate does not rise: tune the class weight so turn precision stays acceptable.

### Gaps
- I found no published study testing fixed-noise or deterministic ODE sampling specifically for flow-matching policies against mode switching. BID's "warmstart" result (mixed) is the closest evidence.
- I found no source applying focal loss to discrete steering classification in drone BC. The recommendation is by analogy.

## Interactive and corrective data (DAgger, HG-DAgger, sim DAgger with privileged scripted expert, DART, real recovery flights, lateral-offset augmentation)

### Takeaway
Small-data BC drifts because it never sees recovery states. The fastest high-leverage fix is to use the calibrated MuJoCo sim with a privileged scripted expert (one that knows the pole positions) to label states visited by the learner (DAgger), or to inject noise into the expert (DART). That gives unlimited corrective labels at no pilot cost. On the real drone, a few HG-DAgger-style intervention flights and PilotNet-style viewpoint-shift augmentation add recovery data cheaply.

### Cited Findings
- **Ross et al. (ICRA 2013).** They flew a quadrotor through a forest using monocular vision only, starting from a small set of pilot demonstrations and applying DAgger: the drone flies its current policy while the pilot supplies corrective joystick labels. They reached up to 1.5 m/s and avoided 680 trees over more than 3 km — [Ross et al. 2013](https://arxiv.org/abs/1211.1690)
- **DART (CoRL 2017).** It injects noise into the supervisor's controls during demonstration collection so the data includes recovery from errors. The noise level is optimised to approximate the trained policy's error. It improved a real grasping task by 62% over BC. The v1 abstract reports better-than-DAgger performance with 75% fewer demos in a driving simulator. It avoids DAgger's issues of tedious corrections, unsafe states and repeated retraining — [DART, Laskey et al. 2017](https://proceedings.mlr.press/v78/laskey17a.html); [arXiv 1703.09327](https://arxiv.org/abs/1703.09327v1)
- **HG-DAgger (IROS 2019).** The human expert decides when to take over during learner rollouts, which reduces the risk of letting a novice policy control data gathering. It improved over DAgger and BC in simulated and real autonomous driving — [HG-DAgger, Kelly et al.](https://arxiv.org/pdf/1810.02890)
- **HG-DAgger limitation.** It only learns from data generated when the expert takes control, so it learns recovery but not necessarily staying on-course — [Interactive IL survey](https://arxiv.org/pdf/2506.00098)
- **PilotNet viewpoint augmentation.** Left and right cameras act as shifted views. All images are additionally warped to simulate arbitrary lateral shifts and rotations, with the steering label adjusted to steer back toward centre. The warp assumes a flat ground plane, which distorts objects above the road, but was effective experimentally — [Bojarski et al. 2016](https://arxiv.org/pdf/1604.07316); [The NVIDIA PilotNet Experiments](https://arxiv.org/pdf/2010.08776)
- **Shift-proportional steering labels.** A Formula SAE project shifted images and labelled them with a steering change proportional to the shift — [Formula SAE racecar](https://arxiv.org/pdf/1708.02215)

### Inferences
- **Sim DAgger loop** (highest-value, about 2-4 days):
  1. Roll out the current policy in the MuJoCo sim with rendered FPV.
  2. At each frame, query a scripted expert that knows the pole positions, e.g. "steer away from the nearest pole within the corridor ahead, otherwise vx forward, vy 0". Emit the same discrete command set as the pilot.
  3. Aggregate the data and retrain the head on cached DINOv2 features. This is cheap because the encoder is frozen.
  4. Run 3-5 iterations.
  
  DART is a cheaper alternative: run the scripted expert with injected lateral noise once, then train.
- **PilotNet-style lateral shift for a drone.** Shift or crop the image horizontally by delta pixels and add a corrective vy label proportional to -delta (or a yaw-equivalent). The pole course is not a flat ground plane, so warps will be approximate. Crop-shift with small deltas is the safest variant.
- **Real recovery flights.** Deliberately start off-line or angled toward a pole, and record the pilot's corrections. Keep only correction segments, HG-DAgger style. A handful of flights directly targets "drifts right regardless of obstacles".

### Gaps
- I did not find a public paper using MuJoCo specifically for Crazyflie DAgger. The scripted-expert design is our inference.
- Lateral-shift augmentation magnitudes and label gains for quadrotor FPV were not found. They must be tuned in sim.

## Sim-generated demonstrations, co-training ratios, domain randomization, privileged teacher to student (Loquercio 2021, Kaufmann 2023)

### Takeaway
Agile-drone work from UZH succeeds by training students on privileged-expert labels in simulation, with input abstraction and sensor-noise or residual modelling to cross the gap. For manipulation BC, co-training sim with real data via a weighted loss reliably helps, with more weight on real data when sim data dominates.

### Cited Findings
- **Loquercio et al., Science Robotics 2021.** The student policy imitates a privileged sampling-based expert with a full 3D point cloud and perfect state, and unlimited compute in sim. The student uses depth from stereo as an abstract input to bridge sim and real, with simulated realistic sensor noise. It transferred zero-shot to forests, snow, collapsed buildings etc., at up to about 10 m/s — [Learning High-Speed Flight in the Wild](https://arxiv.org/abs/2110.05113v1); [project page](https://rpg.ifi.uzh.ch/AgileAutonomy.html)
- **Kaufmann et al., Nature 2023 (Swift).** The policy is trained with deep RL in sim, then fine-tuned in a sim augmented with data-driven residual models of perception and dynamics identified from real flight data. The perception pipeline is a learned gate detector plus VIO feeding a small control policy — [Champion-level drone racing](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10468397/)
- **Maddukuri et al. 2025.** A co-training ratio alpha weights sim versus real data in the BC loss, with far more sim than real demos. It gave about 38% average real-world improvement across two domains — [Sim-and-Real Co-Training](https://arxiv.org/html/2503.24361v2)
- **Theoretical analysis for diffusion policies.** The balanced mixing ratio should use both sources but "place more weight on real" when sim data is much more plentiful — [Mechanistic Analysis of Sim-and-Real Co-Training](https://arxiv.org/pdf/2604.13645)
- **RoboMIND 2.0.** It tested real:sim ratios of 0:1, 1:0, 1:1 and 1:5. More sim beyond 1:1 still helped real performance — [RoboMIND 2.0](https://arxiv.org/pdf/2512.24653)
- **Caveat on co-training.** It does not always beat sim-only, and the residual visual gap can limit it — [Zero-HLM](https://arxiv.org/pdf/2610.35075)

### Inferences
- **Input abstraction for this project.** Using SAM masks or a pole mask (which already exist for the real trials) as an intermediate input would narrow the MuJoCo-to-real visual gap, analogous to Loquercio's depth abstraction. Pole masks are trivial to render in sim.
- **Starting recipe:**
  - Sample batches about 50/50 real/sim, or weight the real loss higher.
  - Sweep the ratio over {0.25, 0.5, 0.75} sim and pick by real held-out turn-direction agreement.
  - Randomise sim lighting, pole colour/texture, camera intrinsics jitter and motion blur.
- **Use sim for evaluation too.** The privileged expert gives ground-truth "correct direction" labels in sim, enabling exact closed-loop metrics (collisions per lap, lateral drift).

### Gaps
- I did not retrieve DAgger specifics from the Loquercio paper. The search snippets describe privileged imitation only.
- I found no co-training results specifically for drones or for frozen-encoder flow policies.

## Input and architecture fixes (frame stacking/state and copycat risk; DINOv2 spatial resolution; fine-tuning; small CNN; mirroring)

### Takeaway
Keep spatial patch information from DINOv2: the pole's horizontal position is what decides the turn, and CLS or global pooling discards it. Be cautious with action-history or velocity inputs because of the copycat problem. Mirror augmentation (flip image, negate vy) directly removes systematic right bias.

### Cited Findings
- **Copycat problem.** BC from observation histories learns to copy the expert's previous action, a causal-confusion shortcut that fails at test time. Wen et al. propose adversarially removing previous-action information from features — [Fighting Copycat Agents, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html); follow-up [Residual Action Prediction](https://arxiv.org/pdf/2207.09705)
- **CLS summaries and attentive pooling.** CLS-style summaries from pretrained encoders often carry task-irrelevant content. Attentive Feature Aggregation (cross-attention pooling with a learned query) improved robustness across 14 pretrained representations — [arXiv 2511.10762](https://arxiv.org/html/2511.10762v2)
- **Patch Policy.** Replacing patch tokens with CLS or average pooling "severely degrades performance". CLS favours semantics over spatial detail, and average pooling lacks resolution — [Patch Policy](https://arxiv.org/pdf/2607.18236)
- **Limits of frozen features.** Frozen pretrained features can miss temporal cues and fine spatial detail, and the proposed method beats Spatial Softmax and TokenLearner — [When Pre-trained Visual Representations Fall Short](https://arxiv.org/html/2502.03270v2)
- **Mirroring in driving BC.** Mirroring images and negating steering is used to symmetrise steering distributions — [donghankim Behavioral-Cloning](https://github.com/donghankim/Behavioral-Cloning); [Medium write-up](https://medium.com/@jmitchell1991/behavioral-cloning-self-driving-car-simulation-14531358c87e)
- **Small CNNs.** A small CNN (DroNet, 200x200 grayscale input, a steering head plus a collision head) suffices for navigation from a single forward image and runs in real time even on a CPU — [DroNet](https://rpg.ifi.uzh.ch/dronet.html)

### Inferences
- **Cheapest bias fix (hours).** Horizontal-flip augmentation with vy negated (and yaw negated if used) makes the training distribution exactly left/right symmetric. A persistent right drift after this points to a control/sim bug, e.g. a sign convention, a vy offset, or camera mounting yaw, rather than the policy. Also check whether the mean predicted vy on straight frames is nonzero, and test the policy on mirrored validation frames: predictions should mirror.
- **Pooling.** Replace global/CLS pooling with the 16x16 patch grid (for 224 px input), pooled to e.g. a 4x4 or 2x8 (rows x columns) grid. Horizontal resolution matters most. Alternatively use a learned attention-pooling query or two. Features can stay cached, so this is a cheap change.
- **Fine-tuning.** Fine-tuning the last 1-2 ViT-S blocks with a low learning rate is feasible on a 4070. With 68 demos it risks overfitting, so do it only after the head/pooling fixes.
- **History inputs.** If adding a frame stack, use image-only history (2-3 frames for optical-flow cues). Avoid feeding previous actions, because keyboard commands are highly autocorrelated, which is a copycat risk.

### Gaps
- I found no paper specifically on DINOv2 pooling choices for drone navigation. The evidence is from manipulation.

## Simple strong baselines for monocular pole avoidance (segmentation/color heuristics, PULP-DroNet)

### Takeaway
A small CNN or even a hand-coded rule on a pole mask is a strong, debuggable baseline on Crazyflie-class platforms. A mask-centroid steering heuristic should be built as a sanity check and fallback.

### Cited Findings
- **PULP-DroNet.** It adapts DroNet to Crazyflie 2.x with a GAP8 AI-deck, running onboard at about 12-19 fps. It outputs a collision probability and a steering angle. A 2024 tiny variant reports a 100% success rate on an unseen obstacle-populated corridor with a 180-degree turn. Code, datasets and models are open source — [PULP-DroNet](https://arxiv.org/pdf/1805.01831); [open-source version](https://arxiv.org/pdf/1905.04166); [2024 follow-up](https://arxiv.org/html/2407.12675v1); [GitHub pulp-platform/pulp-dronet](https://github.com/pulp-platform/pulp-dronet)
- **DroNet.** Single forward image, steering plus collision outputs, real-time on CPU — [DroNet](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf)

### Inferences
- **Heuristic baseline (about 1 day).** Use colour thresholding (blue/pink poles) or the existing SAM masks:
  1. Compute the largest or closest (lowest-bottom-edge or widest) pole blob.
  2. If its width exceeds a threshold and its centroid is in the central band, command vy away from the centroid side. Otherwise fly vx forward.
  3. Add hysteresis.
  
  This gives (a) a sanity check of whether the information is in the image, (b) a scripted expert usable for sim DAgger on rendered images, and (c) a demo fallback.
- **Compare against the heuristic.** If the heuristic beats the learned policy on turn-direction agreement against pilot labels, the learning pipeline (pooling, labels, balancing) is the bottleneck, not the data.

### Gaps
- I found no published SAM- or colour-threshold pole-avoidance heuristic for Crazyflie to cite. This is an engineering recommendation.
- NanoFlowNet and other AI-deck optical-flow work were not retrieved in this pass.

# Training methodology and covariate-shift fixes for small real-data behaviour cloning (quadrotor pole slalom, one forward FPV camera)

Setup these notes assume: about 91 keyboard-teleoperated real flights (about 25k frames at 20 Hz), split by trial into 71 train / 10 val / 10 test. The checkpoint is the one with the lowest validation MAE over 6 epochs, and val MAE moves between 0.054 and 0.072 from epoch to epoch. The policy is conditional flow matching. A calibrated MuJoCo sim is used for evaluation only, alongside real flights. The pilot can take over by keyboard. Sim is never used for training data.

## Q1. Does offline validation loss / action error predict closed-loop success, and what do practitioners do instead?

### Takeaway
No, not reliably. Offline action error on expert data correlates only weakly to moderately with closed-loop success. It was weakest for plain MSE in Codevilla et al. (|r| about 0.39). In robomimic, picking by lowest validation loss or by the last checkpoint lost 10-100% relative success compared with the best checkpoint. Practitioners rank checkpoints with rollouts (sim or a few real trials), report averages over several late checkpoints, use EMA weights or a fixed training budget, or use newer offline metrics built to track closed-loop behaviour (thresholded or critical-interval errors, RACE).

### Cited Findings
- **Codevilla et al. 2018 (ECCV), "On Offline Evaluation of Vision-based Driving Models":** "offline prediction error is not necessarily correlated with driving quality," and two models with the same prediction error can drive very differently. — [arXiv 1809.04843](https://arxiv.org/abs/1809.04843)
- Codevilla et al. correlation with success rate (absolute Pearson, generalization condition, top 50% of models): MSE 0.39, absolute error (MAE) 0.61, thresholded relative error 0.64, quantized classification error 0.65. The best offline metric was still "far from perfect." In model selection, TRE picked the best-driving model in 10 of 12 cases; MSE did so in 6 of 12. — [ar5iv 1809.04843](https://ar5iv.labs.arxiv.org/html/1809.04843)
- Codevilla et al.: the choice of validation data matters more than the metric. MSE vs. success correlation was 0.39 on central-camera data with no action noise, 0.54 on data with action noise, and 0.77 with three cameras (lateral views). The authors explain this as needing to evaluate on observations *off* the expert's trajectory. — [ar5iv 1809.04843](https://ar5iv.labs.arxiv.org/html/1809.04843)
- **robomimic (Mandlekar et al. 2021, CoRL), "What Matters in Learning from Offline Human Demonstrations":** choosing by lowest validation loss or by final checkpoint gave policies "significantly worse than the best one (10% to 100% decrease)" in relative success rate. Lesson L3: "Improving offline policy selection is important for real world settings." — [ar5iv 2108.03298](https://ar5iv.labs.arxiv.org/html/2108.03298)
- robomimic protocol: in sim, every E epochs they ran 50 rollouts (E=20 for image agents trained 600 epochs) and reported the max success over training, averaged over 3 seeds. On real robots, which they call time-consuming, they evaluated only the **final checkpoint** over 30 rollouts and did no real-world tuning, so those results are a "lower bound." — [ar5iv 2108.03298](https://ar5iv.labs.arxiv.org/html/2108.03298)
- **Diffusion Policy (Chi et al. 2023, RSS):** holds out no validation set for model selection. It reports "the average of last 10 checkpoints (saved every 50 epochs)" and, for some tasks, the average of the best-performing checkpoints. It mentions EMA as "commonly used in DDPMs" and notes that BatchNorm must be swapped for GroupNorm when EMA is used. It notes that Florence et al. (IBC) "evaluate every checkpoint and report results for the best-performing checkpoint." — [ar5iv 2303.04137](https://ar5iv.labs.arxiv.org/html/2303.04137)
- A 2025 analysis of diffusion policies reports that the lowest-validation-loss checkpoint still had high action error, and argues that some "overfitting" is needed for accurate trajectories. Validation loss bottomed out early (around step 650) and then rose while the policy kept improving. — [arXiv 2505.05787](https://arxiv.org/pdf/2505.05787)
- **Critical Interval MSE (2026):** validation loss on expert demos "is often poorly correlated with real-world performance." Across 27 checkpoints, raw MSE had Spearman ρ = -0.61 with rollout performance. CI-MSE, which scores only task-critical segments and aligns actions, reached ρ = -0.87. Correlations were weaker and less consistent when validation data came from different operators than the training data. — [arXiv 2606.29898](https://arxiv.org/abs/2606.29898)
- **RACE (2026):** averaged validation loss misranks checkpoints for two reasons. It penalizes deviations without asking whether the policy can recover from them, and it keeps weighting later reference steps after an early deviation would already have pushed execution off course. RACE uses state-dependent thresholds and a running product over time, and its rankings matched real-robot deployment success. — [arXiv 2611.05838](https://arxiv.org/abs/2611.05838)
- What practitioners actually do (examples):
  - Evaluate every checkpoint on the robot and report the best. — [arXiv 2503.22634](https://arxiv.org/pdf/2503.22634)
  - Keep the top checkpoints by validation loss *and* by action-matching validation loss, then roll all of them out. — [arXiv 2606.16447](https://arxiv.org/pdf/2606.16447)
  - Sirius screened 5 checkpoints with 5 real trials each, then evaluated the best one over 32 trials. — [ar5iv 2211.08416](https://ar5iv.labs.arxiv.org/html/2211.08416)
- A 2026 low-cost-arm scaling study (ACT, DP, SmolVLA, π0.5) says it had not checked whether offline validation loss predicts real success, and cites informal reports that it does not for ACT and Diffusion Policy. — [arXiv 2610.37170](https://arxiv.org/pdf/2610.37170)

### Inferences
- The epoch-to-epoch swing in val MAE (0.054-0.072) is probably mostly noise in the closed-loop sense. With 10 val trials it is a weak, noisy signal, and picking its minimum adds selection noise of its own (robomimic's 10-100% loss). Better options are: (a) train for a fixed budget and use EMA weights; (b) average or compare the last few checkpoints; (c) rank the top 2-4 candidates by closed-loop success in the **calibrated MuJoCo sim**, which is evaluation-only and fully compatible with the project rule; (d) confirm the top 1-2 with a few real flights (Sirius-style screening).
- Flow matching, like diffusion, is a stochastic sampler. MAE between one sample and the pilot command is noisy for multimodal actions (pass left vs. right of a pole). A thresholded or "big error" rate, or an error measured only in the critical windows near each pole pass (CI-MSE idea), is more likely to track success than mean MAE.
- Codevilla's finding that off-trajectory validation data raises correlation from 0.39 to 0.77 suggests something for this project: if recovery/correction segments are collected (Q4), keep some as a separate "recovery validation" set. Error on those is likely more predictive than error on clean demos.

### Gaps
- I did not find the Diffusion Policy GitHub issue thread on validation loss itself; the claim that DP val loss is uninformative is backed above by papers, not the repo thread.
- I found no LeRobot documentation statement on checkpoint selection (not fetched).
- I found no study of offline-metric correlation specifically for quadrotor FPV policies.

## Q2. Splitting, leakage, and whether to retrain on train+val (or all data)

### Takeaway
Split by flight (trial), never by frame. Consecutive 20 Hz frames are nearly identical, and frame-level splits inflate validation scores. Stratifying blue- and red-pole courses across splits is sensible. Refitting on train+val after fixing hyperparameters is common in classical ML, but you then lose the signal you would use to pick a checkpoint. In small-data IL it is safest when the training recipe is a fixed budget (fixed epochs, EMA) chosen beforehand and the refit model is judged by closed-loop evaluation, not by val loss.

### Cited Findings
- scikit-learn: "The i.i.d. assumption is broken if the underlying generative process yields groups of dependent samples." All samples in a validation fold should come "from groups that are not represented at all in the paired training fold" (GroupKFold). — [scikit-learn cross-validation docs](https://scikit-learn.org/stable/modules/cross_validation.html)
- scikit-learn on autocorrelated data: shuffled KFold "would result in unreasonable correlation between training and testing instances (yielding poor estimates of generalization error)." Shuffling time-ordered data leads to "an inflated validation score: it will be tested on samples that are artificially similar (close in time) to training samples." — [scikit-learn cross-validation docs](https://scikit-learn.org/stable/modules/cross_validation.html)
- scikit-learn: tuning against the test set lets knowledge "leak into the model," so "a test set should still be held out for final evaluation." Preprocessing (e.g., normalization statistics) should be learned on training data only. — [scikit-learn cross-validation docs](https://scikit-learn.org/stable/modules/cross_validation.html)
- robomimic sampled data subsets "uniformly per human" so that subsets were not biased toward higher- or lower-quality data. This is a precedent for stratifying splits by a known nuisance factor. — [ar5iv 2108.03298](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Diffusion Policy trains a fixed number of epochs (3000 for image tasks) and reports the last checkpoints, with no validation-based early stopping. This is a fixed-budget recipe that is easy to refit on more data. — [ar5iv 2303.04137](https://ar5iv.labs.arxiv.org/html/2303.04137)

### Inferences
- The current trial-level split is correct. Also check that val/test trials are not near-duplicates of training trials (same course layout flown back-to-back). Ideally keep at least one course configuration per colour out of training, which is a stricter generalization test.
- Stratify val/test by course type (blue/red) and, if logged, by outcome (clean vs. pilot-corrected). With only 10 val trials, an unbalanced split can swing val MAE by itself.
- Normalization statistics (action/state scaling, image mean/std) should come from the train split only.
- Retraining on all 91 trials:
  - Benefit: about 28% more data, which robomimic shows matters on harder tasks.
  - Risk: no held-out signal for picking the checkpoint, and no clean test.
  - Practical recipe: (1) settle the recipe (epochs, LR, EMA, augmentations) on the 71/10/10 split, preferably using sim success to pick it; (2) retrain on train+val, or all data, with exactly that fixed budget and take the final EMA checkpoint; (3) compare it closed-loop in sim and on a few real flights against the 71-trial model. If test trials go into training, offline test numbers can no longer be reported, so closed-loop sim and real success become the only test.
- Use several seeds if compute allows. Seed variance in BC is often comparable to the effects being tested; robomimic averages 3 seeds.

### Gaps
- I found no IL-specific paper that directly measures the effect of "refit on train+val" vs. "keep val for selection." The recommendation above is an inference from general ML practice plus the fixed-budget recipes in DP/robomimic.

## Q3. DAgger family on real robots and drones: what works, data efficiency, and protocol for a keyboard pilot

### Takeaway
Interactive methods are the most direct fix for compounding error, and they all use only real data.
- **Classic DAgger:** the expert labels states visited by the learner. This was shown on a real monocular MAV in a forest (Ross et al.), where it needed offline relabelling to work around pilot lag.
- **HG-DAgger:** the expert takes over only when unsafe, and only the takeover segments are aggregated. On a real car it went from 11 collisions to 0 in 5k samples.
- **Intervention-weighted methods (IWR, Sirius):** the intervention segments are upweighted. Sirius reports +27% real-robot success.
- **DART:** noise is injected into the expert's own commands during collection. 49% → 79% on a real grasping task, with no learner-in-the-loop rollouts.

For a keyboard pilot who can already take over, HG-DAgger/Sirius-style intervention logging is the cheapest fit.

### Cited Findings
**Ross et al. 2013 (ICRA), "Learning monocular reactive UAV control in cluttered natural environments" (real Parrot ARDrone)**
- 3 DAgger iterations in each setting. Flights covered over 3.4 km in total, with more than 680 trees avoided. About 1 km of training flight in a low-density park and about 1.2 km in dense forest. — [ar5iv 1211.1690](https://ar5iv.labs.arxiv.org/html/1211.1690)
- Labelling protocol: while the learner flies, "the expert controls are recorded but not executed on the MAV." A sliding line in the pilot's view showed where the current joystick input would steer, which reduced over-steering. After the first iteration, the pilot labelled the recorded video **offline at 3× slower than real time** to remove reaction-time lag in the labels; faster flight needs slower replay. The pilot could take over or force a landing, and only data from the "safe" part of each flight was used for training. — [ar5iv 1211.1690](https://ar5iv.labs.arxiv.org/html/1211.1690)
- Results: average distance before failure was about 50 m (low density) and about 40 m (high density), or about 120 m if narrow-FOV and branch/leaf failures are excluded. In indoor tests no interventions were needed after 3 iterations. Failure causes: 29.3% narrow FOV, 31.7% hard-to-see branches and leaves. Commands ran at about 10 Hz; speeds were about 1-1.5 m/s outdoors. — [ar5iv 1211.1690](https://ar5iv.labs.arxiv.org/html/1211.1690)

**HG-DAgger (Kelly et al. 2019, ICRA; real car)**
- Protocol: the novice drives until the expert judges the state unsafe. The expert then takes full control and recovers, and labels are collected **only** during those recoveries. Control goes back to the novice afterwards; on the car this was via a button. — [ar5iv 1810.02890](https://ar5iv.labs.arxiv.org/html/1810.02890)
- Data: BC initialization from 10,000 expert labels, then 5 epochs of about 2,000 labels each. — [ar5iv 1810.02890](https://ar5iv.labs.arxiv.org/html/1810.02890)
- Real vehicle, first 5,000 samples: BC had 11 collisions and 66 road departures; DAgger 11 and 11; HG-DAgger 0 and 0. HG-DAgger's steering distribution was 21.1% closer to human driving. The authors caution that the small amount of on-vehicle data limits statistical significance. DAgger (where the expert labels without being in control) was unstable in later epochs, which the authors attribute to perceived actuator lag. — [ar5iv 1810.02890](https://ar5iv.labs.arxiv.org/html/1810.02890)
- HG-DAgger also learns a "doubt" threshold from ensemble variance at intervention points. In sim, rollouts starting below the threshold had a 0.607×10⁻³ collision rate vs. 7.533×10⁻³ above it. Limitation: the expert must be able to react fast enough. — [ar5iv 1810.02890](https://ar5iv.labs.arxiv.org/html/1810.02890)

**EnsembleDAgger (Menda et al. 2019, IROS)**
- Uses ensemble variance as a confidence signal to decide when the novice acts, maximizing novice actions while bounding failure probability. **Simulation only** (inverted pendulum, MuJoCo HalfCheetah). — [arXiv 1807.08364](https://arxiv.org/abs/1807.08364)

**ThriftyDAgger (Hoque et al. 2021, CoRL)**
- The robot asks for help when a state is novel or risky, within a fixed human-intervention budget. Reached 100% execution success on a real cable-routing task. In a 10-person user study supervising 3 robots, it raised human performance by 58% and robot performance by 80% compared with the next-best method. — [arXiv 2109.08273](https://arxiv.org/abs/2109.08273)

**Intervention-based learning: IWR (Mandlekar et al. 2020, RSS)**
- Humans remotely monitor policies and take over on failure, and the policy is retrained on the intervention data. Per the abstract, agents trained on intervention data beat agents trained on the same number of non-interventional demonstration samples, on real threading and coffee-making tasks. — [arXiv 2012.06733](https://arxiv.org/abs/2012.06733)

**Sirius (Liu et al. 2023, RSS)**
- Warm start from 30-80 demos. Then 3 rounds of deployment and retraining, each ending once intervention samples reach one third of the initial demo count. — [ar5iv 2211.08416](https://ar5iv.labs.arxiv.org/html/2211.08416)
- Weighting: samples are split into demo, intervention, robot, and pre-intervention (the 15 steps before each takeover). The target weights are P*(intv)=0.5 and P*(preintv)=0, with the demo ratio kept, implemented as weighted BC with weight P*/P. — [ar5iv 2211.08416](https://ar5iv.labs.arxiv.org/html/2211.08416)
- Results: +27% real-robot and +8% sim success over the state of the art (IWR, BC-RNN, IQL baselines). Memory: the buffer is capped at 500 trajectories; dropping the least-intervened trajectories matched or beat keeping all data. The paper's text conflicts on convergence speed-up (2× vs. 3×). Single operator. — [ar5iv 2211.08416](https://ar5iv.labs.arxiv.org/html/2211.08416)

**DART (Laskey et al. 2017, CoRL)**
- Injects noise into the supervisor's control stream during demonstration and optimizes the noise level, making it "a noise injection variant of Behavior Cloning." On a real Toyota HSR grasping task with 4 supervisors: BC 49%, DART (α=3) 79%, DART (α=6) 72%, with 20 evaluations each. In sim it matched DAgger. On Humanoid it was about 3× cheaper in computation, because DAgger must retrain between rounds. Supervisor reward dropped about 5% under DART, vs. more than 80% lower reward for DAgger's learner-driven rollouts. DART demos stay near the supervisor policy, which means less cognitive load and safer collection. — [ar5iv 1703.09327](https://ar5iv.labs.arxiv.org/html/1703.09327)

### Inferences
**Recommended protocol for this project (all real data)**
1. **HG-DAgger / Sirius rounds.** Fly the current policy on the real course with the pilot ready on the keyboard. Log every frame with a flag: `policy` / `pilot_takeover`.
   - On takeover, record the pilot's commands as labels until the pilot hands back control.
   - Aggregate the takeover segments and retrain.
   - Weighting: upweight takeover frames (Sirius: about 50% of each batch) and drop or downweight the roughly 0.5-1 s of policy frames just before each takeover (the pre-intervention window: the 15 steps Sirius used is 0.75 s at 20 Hz).
   - Do 2-4 rounds. Sirius ends each round when intervention data reaches about one third of the original demo count, which here would be about 25-30 short corrected flights per round.
   - The trigger is already in place (keyboard takeover). The main extra work is logging the takeover flag and the hand-back.
2. **Classic DAgger (label without control)** is a poor fit for a keyboard pilot in real time. Keyboard commands are discrete and laggy, and Ross et al. needed 3× slow-motion offline relabelling to get usable labels. If you do it, relabel recorded policy flights offline in slow motion. Expect a lot of pilot time per minute of flight.
3. **DART-style noise.** During normal pilot demos, add small random perturbations to the executed command: lateral or yaw offsets for a few hundred ms. Record the pilot's *intended* (un-noised) command as the label. This yields recovery states without the learner flying. It is the cheapest option when the policy is not yet safe to fly, but keep the noise mild for crash safety. Laskey's α scaling sets the noise from the expected learner error.
4. **Ensemble or uncertainty gating** (EnsembleDAgger/ThriftyDAgger/HG-DAgger doubt) is optional. With flow matching, the spread across multiple samples at one frame is a cheap stand-in for ensemble variance. It could flag "risky" frames for the pilot or for relabelling, but this is untested for drones.

**Cost comparison**
- BC on more clean demos: cheapest per frame, but does not fix covariate shift.
- DART: about the same pilot time as BC, plus a noise injector.
- HG-DAgger/Sirius: needs policy flights with crash risk, plus a retrain per round. The most targeted data per minute of pilot time.
- Classic DAgger: the most pilot effort, plus label-lag problems.

### Gaps
- I found no exact intervention-rate numbers for IWR, Sirius, or ThriftyDAgger on real hardware; they appear only in figures.
- Sirius states a human reaction time for its 15-step window, but the extracted text gave an implausible value ("22 seconds"). Treat the window length as the reliable fact.
- I found no paper applying HG-DAgger or DART specifically to small FPV quadrotors with keyboard control.

## Q4. Recovery / corrective data with one camera on a drone

### Takeaway
Classic recovery data comes from extra cameras that view the scene from off-trajectory poses, plus a corrective label: DAVE-2's left and right cameras with labels that steer back "in two seconds," and the left/right/forward hiker cameras of Giusti et al. With one forward camera on a drone, the equivalents are:
- deliberate drift-and-recover manoeuvres flown by the pilot, keeping only the recovery segment;
- DART noise during demos;
- HG-DAgger takeovers;
- (more weakly) synthetic viewpoint shifts and rotations of real images with a corrected label.

### Cited Findings
- **DAVE-2 (Bojarski et al. 2016):** left and right cameras give two off-center shifts. Other shifts and all rotations are synthesized from the nearest camera with a viewpoint transform that assumes flat ground; the resulting distortions "don't pose a big problem." Transformed frames are labelled with a steering command that returns the car to the desired pose "in two seconds." Perturbations are drawn with standard deviation "twice the standard deviation that we measured with human drivers." Results: about 98% autonomy on road; 10 miles on the Garden State Parkway with no interventions. — [ar5iv 1604.07316](https://ar5iv.labs.arxiv.org/html/1604.07316)
- **Giusti et al. 2016 (RA-L), forest trails:** three cameras on a hiker's hip (forward, yawed left, yawed right) give labelled "turn left / straight / turn right" views from a single walk. A DNN classifier was then flown on a quadrotor. The abstract describes accuracy as comparable to humans. A press summary reports 85% vs. 82% for humans, which I did not verify against the paper. — [EPFL Infoscience](https://infoscience.epfl.ch/record/218621); [Robohub](https://robohub.org/drones-recognise-and-follow-forest-trails-in-search-of-lost-people)
- **TrailNet (Smolyanskiy et al. 2017):** extended Giusti with a three-camera wide-baseline rig to estimate lateral offset as well as heading. — [arXiv 1705.02550](https://arxiv.org/pdf/1705.02550)
- **DroNet (Loquercio et al. 2018, RA-L):** avoids drone pilot data entirely. Steering comes from Udacity car driving data, and collision probability from car and bicycle collision footage. A single 200×200 grayscale frame maps to steering and collision probability, and the drone generalized to indoor corridors and parking lots. — [DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf); [GitHub](https://github.com/uzh-rpg/rpg_public_dronet)
- Codevilla et al.: adding lateral-camera and action-noise data to *validation* raised the offline/online correlation from 0.39 to 0.77, which shows the value of off-trajectory states. — [ar5iv 1809.04843](https://ar5iv.labs.arxiv.org/html/1809.04843)
- Ross et al. used offline relabelling of recorded flights (label-only correction) at 3× slow motion. — [ar5iv 1211.1690](https://ar5iv.labs.arxiv.org/html/1211.1690)

### Inferences
- **Drift-and-recover flights.** The pilot deliberately yaws or slides toward a pole or off the racing line, then corrects. Label the *correction* segment and mask out the deliberate-drift segment, which is the "pre-intervention" frames (weight 0) in Sirius terms. If the drift frames are kept as positives, the policy learns to drift.
- **Label-only correction of recorded flights.** Replay existing flights, including the failed and quarantined ones, at 0.3-0.5× speed. Have the pilot re-key the command they *should* have given, and use that as the label for the same images (Ross-style relabelling). This is cheap: no flying is needed. It is especially useful for the last few seconds before failures.
- **Synthetic viewpoint shifts** (DAVE-2-style) are harder for a drone with 3D motion and near-field poles: the flat-ground assumption fails for vertical poles. Small yaw rotations (pure rotations need no depth) with a corrected yaw-rate label are the safest single-camera synthetic recovery, and they use only real images. Lateral translation shifts would distort pole geometry.
- DroNet's collision-probability head suggests one more option: a binary "about to fail" head trained on real pre-failure frames. It could be used for gating or for curation.

### Gaps
- I found no published single-forward-camera drone IL work that measures drift-and-recover vs. DART vs. HG-DAgger head to head.

## Q5. Data quality: idle frames, reaction-delay alignment, demo filtering

### Takeaway
Evidence that data quality matters is strong:
- In robomimic, BC trained on "worse" operators lost about 27-35% absolute success.
- In Diffusion Policy, keeping idle actions caused LSTM-GMM and IBC to overfit to small actions.
- Ross et al. needed explicit lag removal (slow-motion relabelling).
- Influence-based curation (CUPID) improves policies while training on less data.

Evidence that "more mixed-quality data hurts" depends on the model. History-aware or expressive models such as BC-RNN can still gain from added worse data.

### Cited Findings
- **robomimic multi-human data:** 6 operators (2 better, 2 okay, 2 worse). Worse operators made longer demos (Square: 185±46 vs. 357±150 steps). BC's gap between Better and Worse 100-demo subsets was "roughly 27% and 35% for Can and Square." BC-RNN nearly closes it on Can (99.3% vs. 92.0%) but not on Square (66.0% vs. 39.3%). Most algorithms decline when worse demos are added, but BC-RNN "is able to uniformly improve from the added data" (Square: 66.0% → 73.3% for Worse+Better). The 300-demo MH set does worse than the 200-demo PH set because of "suboptimal and multimodal data." — [ar5iv 2108.03298](https://ar5iv.labs.arxiv.org/html/2108.03298)
- **Diffusion Policy, real Push-T:** idle actions were *not* removed "due to task requirements," and this contributed to LSTM-GMM and IBC overfitting small actions. Haptic feedback made demos "both quicker and higher quality." Receding-horizon action chunks "help address the latency gap," and performance held up to 4 steps of latency in a simulated ablation. — [ar5iv 2303.04137](https://ar5iv.labs.arxiv.org/html/2303.04137)
- **Ross et al. (MAV):** pilot reaction lag delayed labels and encouraged imperfect commands, so they relabelled at 3× slow motion. — [ar5iv 1211.1690](https://ar5iv.labs.arxiv.org/html/1211.1690)
- **Belkhale, Cui, Sadigh 2023, "Data Quality in Imitation Learning":** defines data quality as whether a dataset keeps the policy in distribution at test time, using two properties: *action divergence* (mismatch between expert and policy actions) and *transition diversity* (noise in the system for a given state and action). "State diversity is not always beneficial." — [arXiv 2306.02437](https://arxiv.org/abs/2306.02437)
- **CUPID (Agia et al., CoRL 2025):** estimates each training demo's influence on closed-loop expected return from evaluation rollouts. It filters harmful demos and picks the most useful new ones, and "significantly improves policy performance in mixed-quality regimes, even when using only a fraction of the training data." — [arXiv 2506.19121](https://arxiv.org/abs/2506.19121); [PMLR v305](https://proceedings.mlr.press/v305/agia25a.html)
- **DemInf (2025):** scores demo quality offline by mutual information between state and action representations, without rollouts. — [arXiv 2502.08623](https://arxiv.org/pdf/2502.08623v3)
- **Sirius:** dropping the least-intervened trajectories (keeping the "informative" ones) matched or beat keeping everything, while cutting memory to 15-30%. — [ar5iv 2211.08416](https://ar5iv.labs.arxiv.org/html/2211.08416)

### Inferences
- **Idle frames.** Remove pre-takeoff, landed, and hover-waiting frames whose command is zero and unrelated to the slalom. Keep genuine "coast straight" frames mid-course, since they are task-relevant.
- **Reaction-delay alignment.** Keyboard pilots react to the FPV feed late: video latency plus human reaction time, typically a few hundred ms (no source measured this rig). Estimate the lag by cross-correlating command onsets with visual events, such as a pole crossing the image centre, or yaw-rate response vs. command. Then shift labels earlier by that many frames (at 20 Hz, 200-300 ms is 4-6 frames) and check whether it helps in closed loop (sim and real). This is the offline version of Ross's slow-motion relabelling.
- **Filtering.**
  - Quarantine flights that crashed or needed rescue, or keep only their pre-failure-free segments plus any recovery segment (Ross used only "safe" segments).
  - Prefer demo-quality filtering checked by closed-loop results. Running CUPID needs rollouts, but a cheap proxy works: train with and without a suspect group of flights and compare sim success.
  - Do not blindly drop all slow or "worse" demos. robomimic shows expressive models can benefit from them, and flow matching is expressive. Multimodality (some flights pass left, some right of the same pole) is fine for flow matching but harmful for MSE-regression policies.
- Keyboard commands are discrete steps, which gives high action divergence between frames. Light temporal smoothing of labels, or predicting action chunks, may reduce this noise. This is untested here; validate it in closed loop.

### Gaps
- I found no paper that quantifies the effect of shifting labels by measured human reaction latency in IL. The supporting evidence is indirect (Ross's slow-motion relabelling, DP latency robustness).
- I found no direct evidence on removing idle frames for flow-matching policies; the evidence is DP's note on other model classes.

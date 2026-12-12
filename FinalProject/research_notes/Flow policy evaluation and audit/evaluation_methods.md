# Evaluation Methods for a Vision-Based BC Policy (Crazyflie, DINOv2 + flow-matching head, pole course)

Setup being evaluated: frozen DINOv2 ViT-S/14, patch features average-pooled into a 2x4 or 4x8 grid, flow-matching head that outputs (vx, vy) at 20 Hz. Trained on about 68 teleop demos (about 22k frames). The MuJoCo sim is calibrated with 150 ms delay, first-order lag, tilt-vs-acceleration and fisheye. Symptoms so far: offline MAE is worse than a constant-forward baseline; turn-direction agreement is about 50% (chance); in closed loop the drone drifts right no matter the layout.

Source-verification note: content from the Codevilla 2018, SIMPLER, STEP, robomimic/HF-blog and Darcet pages was fetched or read in search excerpts during this research. The DAgger, Geirhos, attention-rollout, Diffusion Policy and ACT citations are standard references. Their URLs are given, but their full text was not re-read in this session, and claims about them are limited to their well-known headline content.

---

## 1. Why offline MAE / open-loop error is a poor predictor of closed-loop success, and what to use instead

### Takeaway
Offline per-frame error is measured on the expert's state distribution. Closed-loop failure comes from compounding errors on the policy's own distribution and from a few critical decisions (which side of a pole). These look tiny in an average error. The literature recommends: (a) closed-loop rollouts as the ground truth; (b) if you must evaluate offline, use thresholded or quantized (classification-style) errors on validation data that contains off-nominal and recovery states, not MSE on nominal frames; (c) never select checkpoints by validation loss alone.

### Cited Findings
- Behavior cloning's errors compound. A policy with per-step error epsilon trained on expert states can incur cost growing quadratically in horizon T (O(T^2 epsilon)), versus linear for DAgger-style on-policy data aggregation — [Ross, Gordon & Bagnell 2011, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (DAgger)](https://arxiv.org/abs/1011.0686)
- Codevilla et al. (ECCV 2018), in CARLA: "offline prediction error is not necessarily correlated with driving quality". Two models with the same prediction error can drive very differently — [Codevilla et al. 2018, arXiv abstract](https://arxiv.org/abs/1809.04843)
- Correlation (|r|) of offline metrics with driving success rate (CARLA Town 2, central camera, no noise): steering MSE 0.39; absolute error (MAE) 0.61; speed-weighted and cumulative speed-weighted error gave no gain over MAE; **quantized classification error 0.65**; **thresholded relative error (alpha = 0.1) 0.64** — [Codevilla et al. 2018, full HTML](https://arxiv.org/html/1809.04843v1)
- For hyperparameter/checkpoint selection, thresholded relative error picked the best-driving model in 10 of 12 cases, versus 6 of 12 for MSE — [Codevilla et al. 2018](https://arxiv.org/html/1809.04843v1)
- **The validation data matters more than the metric.** Correlation rose from 0.39 (central camera, no noise) to 0.54 when the validation data included action noise and to 0.77 with three cameras (side cameras that show off-center/recovery views). The recommendation is validation data that contains perturbations and recoveries — [Codevilla et al. 2018](https://arxiv.org/html/1809.04843v1)
- Online metrics correlate with each other: success rate vs average route completion r = 0.8, vs km per infraction r = 0.77. The authors suggest reporting several online metrics — [Codevilla et al. 2018](https://arxiv.org/html/1809.04843v1)
- robomimic study: the authors frame training/validation loss in offline policy learning as only a stand-in for task success, and list "Improving Offline Policy Selection is important" as a key lesson — [robomimic study page](https://robomimic.github.io/study); [Mandlekar et al. 2021, CoRL](https://arxiv.org/abs/2108.03298)
- A secondary source quotes robomimic: the checkpoint chosen by validation-loss early stopping was "50 to 100% worse" than the best checkpoint found by rollouts. This number was not verified against the paper text — [HF community blog "Is using a validation set useful for end-to-end learning in robotics?"](https://huggingface.co/blog/m1b/validation-loss-robotics)
- The same blog's own experiments: for Diffusion Policy on PushT, validation loss *rose* 134.57% from 20K to 50K steps while success *rose* 55.27%. On ACT Transfer Cube, success rose 16.67 points while validation loss fell only 2.03%. The conclusion is that validation-loss early stopping is ineffective; run a few rollout evaluations per checkpoint instead — [HF blog](https://huggingface.co/blog/m1b/validation-loss-robotics)
- ACT/ALOHA's stated practice was to load the lowest-validation-loss checkpoint for evaluation. The HF blog uses this as the counter-example practice — [Zhao et al. 2023, ACT](https://arxiv.org/abs/2304.13705), as quoted in the [HF blog](https://huggingface.co/blog/m1b/validation-loss-robotics)
- SIMPLER (real-robot manipulation): plain validation MSE as a predictor of real-world policy ranking gave Pearson r = 0.308 and MMRV = 0.375. A visually matched sim gave r = 0.924 and MMRV = 0.056. A calibrated sim is a far better proxy than offline loss — [Li et al. 2024, SIMPLER, HTML](https://arxiv.org/html/2405.05941v1)
- 2026 literature still holds that action loss alone is not enough for reliable checkpoint selection, and proposes coverage/reliability-based criteria that land near a closed-loop oracle (only search-snippet level, not read in full) — [Physical AI survey, arXiv 2610.21171](https://arxiv.org/pdf/2610.21171); ["Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining", arXiv 2611.01565](https://arxiv.org/pdf/2611.01565)
- Flow and diffusion heads are multimodal. Diffusion Policy is motivated by representing multimodal action distributions, e.g. going left or right around an obstacle. A mean-error metric penalizes a correct mode choice that differs from the pilot's — [Chi et al. 2023, Diffusion Policy](https://arxiv.org/abs/2303.04137)

### Inferences (actionable on this setup)
- **"MAE worse than constant-forward" is expected and not by itself damning.** Most frames are near-straight, so a constant predictor wins on average error. Replace or augment it with:
  1. **Thresholded relative error / sign accuracy on vy:** the fraction of frames where |vy_pred - vy_true| < alpha*|vy_true| (Codevilla's TRE), plus **3-class quantized accuracy** of vy into {left, straight, right} using a deadband (e.g. |vy| < 0.1 m/s = straight). Report a confusion matrix and balanced accuracy. The current 50% turn agreement is this metric, and it says the policy is at chance on the decision that matters.
  2. **Event-restricted error:** compute metrics only on "decision windows", e.g. 1 s before the pilot's lateral command crosses a threshold (Wen et al.'s keyframes, see section 4). Averaging over straight segments hides these.
  3. **Mode-aware metric for the flow head:** draw N = 16-32 samples per frame and report (a) the min-over-samples error (best-of-N), (b) the probability mass on the pilot's side, P(sign(vy) = sign(vy_pilot)), and (c) sample spread. A policy that puts 50/50 mass on left/right while the sampler collapses to one side is a different failure from a policy that is confidently wrong.
  4. **Recovery-state validation:** Codevilla's three-camera result corresponds here to rendering sim frames from laterally offset or yawed poses along the logged trajectory (the calibrated sim can do this) and checking that vy points back toward the pilot's line. This is the closest cheap analogue to the side-camera validation that raised correlation from 0.39 to 0.77.
- **Checkpoint selection:** run each candidate checkpoint in sim closed loop (e.g. 20 episodes, randomized layouts) and pick by sim success, not by validation loss.

### Gaps
- No source found that measures offline-online correlation specifically for quadrotor obstacle avoidance. The Codevilla numbers come from CARLA car driving and are a transferable heuristic, not a drone result.
- The robomimic "50-100% worse" figure is from a secondary source; the exact table in the paper was not verified.

---

## 2. Closed-loop metrics for obstacle-course navigation and how many episodes are needed

### Takeaway
Report a small set of complementary closed-loop metrics per episode: success, collision, progress (gates/poles passed), lateral deviation from the pilot's or reference line, and interventions. With binary success, use Wilson intervals. Compare policies with paired designs (same layouts and seeds) and McNemar tests, or with sequential testing (STEP) to save real flights. At n = 20, one success moves the rate by 5 points, so small differences are noise.

### Cited Findings
- Codevilla 2018 used success rate, average route completion and km per infraction, and found them mutually correlated (r = 0.8 and 0.77). They recommend measuring several online metrics — [Codevilla et al. 2018](https://arxiv.org/html/1809.04843v1)
- Drone navigation success definition used by Loquercio et al.: a run succeeds if the drone reaches the goal within a 5 m radius without crashing. Success rate is reported vs flight speed (headline: about 70% at 10 m/s). A group presentation states 60%, so the figures conflict and the paper table should be checked — [Loquercio et al. 2021, "Learning High-Speed Flight in the Wild", arXiv](https://arxiv.org/abs/2110.05113); [project page](https://rpg.ifi.uzh.ch/AgileAutonomy.html); conflicting figure in [Kaufmann workshop slides](https://neural-implicit-workshop.stanford.edu/assets/pdf/kaufmann.pdf)
- Crazyflie/AI-deck closed-loop practice (PULP-Frontnet): closed-loop field tests reported 100% success over 18 runs on unseen subjects, compared against an ideal motion-capture controller (median absolute angular error < 5 deg). The paper explicitly studies how network design choices affect closed-loop control accuracy, i.e. evaluation against an oracle controller — [Palossi et al., PULP-Frontnet, arXiv 2103.10873](https://arxiv.org/abs/2103.10873)
- On nano-drones, sub-optimal pipelining of image acquisition and processing and Wi-Fi streaming overhead cut closed-loop throughput by 33-92% versus inference-only throughput in some prior works. Closed-loop rate/latency must be measured, not assumed — [NanoCockpit, arXiv 2601.07476](https://arxiv.org/html/2601.07476)
- Statistics: Wald intervals degenerate near 0% and 100%, so binary success rates should use Wilson intervals. Recommended paired tests for head-to-head comparisons are exact McNemar on discordant pairs plus bootstrap CIs on the paired difference — [Mulligan, arXiv 2610.05882](https://arxiv.org/pdf/2610.05882)
- With n = 20 trials, one extra success shifts the rate by 5 percentage points, so small gaps in point estimates should not be treated as rankings. Wide Wilson CIs at 10-20 trials are estimates of uncertainty, not evidence of significance — [arXiv 2610.26584](https://arxiv.org/html/2610.26584); [arXiv 2610.18697](https://arxiv.org/pdf/2610.18697)
- Cochran-Mantel-Haenszel tests stratified by task have been used for matched comparisons across multiple tasks/layouts — [DreamAvoid, arXiv 2605.11750](https://arxiv.org/pdf/2605.11750)
- Distribution-free lower confidence bounds on BC policy success, designed to need as few rollouts as possible and reported tighter than common alternatives at small rollout counts — [Vincent et al., "How Generalizable Is My Behavior Cloning Policy?", arXiv 2405.05439](https://arxiv.org/html/2405.05439v2)
- STEP (RSS 2025) is sequential testing for comparing two IL policies on binary success. You decide after each trial whether to continue, and it cuts required trials by up to 32% versus state-of-the-art sequential methods without losing probabilistic correctness. It extends to multi-policy comparison via pairwise tests — [Snyder et al. 2025, arXiv 2503.10966](https://arxiv.org/abs/2503.10966); [RSS proceedings](https://roboticsproceedings.org/rss21/p077.html)
- Sequential tests on graded (continuous) scores can cut hardware trials substantially versus binary success. A stopped-early cell should report a confidence sequence rather than a fixed-sample interval — [dexterous manipulation review, arXiv 2610.33486](https://arxiv.org/pdf/2610.33486)
- Behavior cloning models show high variance across training runs, which harms generalization. This motivates evaluating multiple training seeds, not just multiple rollouts — [Codevilla et al. 2019, "Exploring the Limitations of Behavior Cloning for Autonomous Driving"](https://arxiv.org/abs/1904.08980)

### Inferences (concrete protocol)
- **Per-episode log (sim and real):** success (all poles passed on the correct side, no collision, landed in the goal zone); collision (bool, and the index of the pole hit); progress (number of poles passed before failure, normalized); **signed** mean and final lateral offset relative to the pilot's mean trajectory for that layout (signed matters, because the drift is directional); fraction of time |vy| > deadband; time to complete; interventions (real flights: safety-pilot takeovers per run or per meter).
- **Directional-bias metric:** mean signed lateral error across *all* layouts. If it is the same sign on mirrored and non-mirrored courses (as observed: always right), the drift is policy- or data-driven, not layout-driven. Pair each layout with its mirror and report the paired difference.
- **Sample sizes:** in sim, run >= 50-100 episodes per checkpoint over randomized pole positions and start-pose jitter, with fixed seeds shared across checkpoints (paired). Rough Wilson numbers: 10/10 successes gives a 95% CI of about [0.72, 1.0]; 5/10 gives about [0.24, 0.76]. On the real Crazyflie, aim for 10-20 runs per condition and use STEP or McNemar for comparisons.
- **Seeds:** train 3 seeds of the final configuration and report the across-seed spread (Codevilla 2019 variance warning).
- **Graded metrics** (progress, lateral error) give more statistical power per flight than binary success. Use paired t-tests or bootstrap on them.

### Gaps
- Exact Wilson CI numbers above were computed from the standard formula, not taken from a source. Recompute with `statsmodels.stats.proportion.proportion_confint(method="wilson")`.
- The 2026 papers (Mulligan, DreamAvoid etc.) were seen only as search snippets.

---

## 3. Sim-to-real validation: does the calibrated sim predict real outcomes?

### Takeaway
Validate the sim as an *evaluator*, not just as a dynamics model. Evaluate several checkpoints or policies in both sim and real, then report Pearson r and a rank metric (SIMPLER's MMRV). Also close the control gap by fitting sim parameters to logged open-loop trajectories, and close the visual gap by measuring and reducing feature-space differences.

### Cited Findings
- SIMPLER identifies **control** and **visual** gaps as the main obstacles to sim evaluation. It mitigates them without a full digital twin and reports strong sim-real correlation that also reproduces real sensitivity to distribution shifts — [Li et al. 2024, arXiv abstract](https://arxiv.org/abs/2405.05941)
- **MMRV (Mean Maximum Rank Violation).** For each policy pair whose sim ordering disagrees with the real ordering, the violation is |R_i - R_j| in real success. Take each policy's maximum violation, then average over policies. The range is [0, 1] and lower is better. It discounts mis-rankings of near-identical policies. Pearson r is reported alongside, but it is noise-sensitive when policies perform similarly — [SIMPLER HTML](https://arxiv.org/html/2405.05941v1)
- SIMPLER used 6 checkpoints/policies (including deliberately under-trained checkpoints at 15% and at the start of training) and about 1,500 episodes. Visual Matching gave MMRV 0.056 and r 0.924, versus validation MSE at MMRV 0.375 and r 0.308 — [SIMPLER HTML](https://arxiv.org/html/2405.05941v1)
- Control-gap method: system identification of controller gains so that **open-loop replay** of logged real action sequences in sim matches real end-effector trajectories (minimizing translation/rotation error, simulated annealing) — [SIMPLER HTML](https://arxiv.org/html/2405.05941v1)
- Visual-gap method: green-screen real backgrounds plus texture matching. Partial visual matching gave no improvement; only the full combination got the lowest MMRV (0.050) — [SIMPLER HTML](https://arxiv.org/html/2405.05941v1)

### Inferences (actionable)
- **Rank-correlation test (about 1-2 days):** pick 4-6 checkpoints spanning quality (early, mid, final, the constant-forward baseline, a mirror-augmented variant). Fly each 5-10 times on 1-2 real layouts and 50+ times in sim on the same layouts. Compute Pearson r, Spearman rho and MMRV on success *and* on signed lateral offset. Without this, the sim's "drifts right" result could be a sim artifact. Conversely, if real flights also drift right, the sim is validated on the key failure.
- **Real-to-sim replay (dynamics):** feed logged pilot (vx, vy) command sequences open-loop into the sim and compare the sim trajectory against the mocap/Flow-deck state. Report position RMSE over 1-3 s windows and lateral drift per second. Nonzero lateral drift under zero vy command in sim *or* real is a candidate cause of the observed right drift (e.g. trim, estimator bias), separate from the policy.
- **Real-to-sim replay (vision):** render sim images at logged real poses and compare DINOv2 grid features. Report (a) per-frame cosine similarity between real and sim pooled features, (b) policy output difference on paired real/sim frames (vy_real_img - vy_sim_img), and (c) distribution-level gaps such as Frechet distance on pooled features (FID-style), MMD, or a linear domain classifier's accuracy (about 50% means indistinguishable). A systematic sign of vy_real - vy_sim on paired frames would point to a visual-gap cause.
- **Open-loop policy replay on real logs:** run the policy on logged real image sequences and plot predicted vy vs time beside the pilot's vy. Check whether the right bias already appears on real images, which means the cause is not sim-specific.

### Gaps
- No drone-specific source was found that applies MMRV or a sim-real checkpoint correlation to quadrotors. The method transfers directly, but its reliability for small n of real flights is untested.
- FID/MMD/domain-classifier gap metrics are standard ML practice. No specific citation was retrieved in this session.

---

## 4. Shortcut learning / causal confusion detection

### Takeaway
The symptom pattern (same output regardless of layout, chance-level turn agreement) is a classic sign that the policy ignores the task-relevant cue (pole position) and relies on something else: a dataset prior, a background cue, temporal correlation, or a pooled feature that washes out lateral information. Test causality directly with counterfactual inputs (remove, move or mirror poles) and check that the output moves accordingly. Saliency methods are supporting evidence only.

### Cited Findings
- Causal confusion: BC ignores the causal structure between expert and environment and suffers "causal misidentification", where *more* information in the observation can make the policy *worse*. Remedy: targeted interventions (environment interaction or expert queries) to pick the correct causal model — [de Haan, Jayaraman & Levine 2019, NeurIPS](https://arxiv.org/abs/1905.11979)
- Copycat problem: when expert actions are strongly temporally correlated, policies with access to history learn to predict the previous action rather than react to the observation, and fail at rare "keyframes" (e.g. accelerating when a light turns green) — [Wen et al. 2020, NeurIPS, "Fighting Copycat Agents in Behavioral Cloning from Multiple Observations"](https://papers.nips.cc/paper_files/paper/2020/file/1b113258af3968aaf3969ca67e744ff8-Paper.pdf); [Wen et al. 2021, ICML, "Keyframe-Focused Visual Imitation Learning"](https://arxiv.org/abs/2106.06452)
- Keyframe fix: detect changepoints in the action sequence and upweight them in the BC loss — [Wen et al. 2021](https://arxiv.org/abs/2106.06452). Residual action prediction is another copycat fix — [Chuang et al. 2022](https://arxiv.org/abs/2207.09705)
- Shortcut learning in general: models learn decision rules that do well on the standard test distribution but fail under distribution shift; testing on o.o.d. data is recommended — [Geirhos et al. 2020, "Shortcut Learning in Deep Neural Networks"](https://arxiv.org/abs/2004.07780)
- **Counterfactual "shift" test (PilotNet):** NVIDIA identified salient pixels, then built images in which *only* the salient objects were shifted, *only* the non-salient pixels were shifted, or the whole image was shifted, and plotted steering vs pixel shift. Shifting salient objects changed steering similar to shifting the whole image; shifting the rest did little. This test validates whether a saliency method found the causal cue — [Bojarski et al. 2017, "Explaining How a Deep Neural Network Trained with End-to-End Learning Steers a Car"](https://arxiv.org/abs/1704.07911); [NVIDIA blog](https://developer.nvidia.com/blog/explaining-deep-learning-self-driving-car/)
- **DINOv2 artifact tokens:** DINOv2 (without registers) produces high-norm outlier patch tokens (norm > 150) in low-information background regions, emerging around middle layers. These corrupt attention maps and feature maps; registers give smoother maps — [Darcet et al. 2024, "Vision Transformers Need Registers", ICLR](https://arxiv.org/abs/2309.16588)
- ViT attribution methods: attention rollout (multiply attention matrices across layers, with the residual identity added) — [Abnar & Zuidema 2020](https://arxiv.org/abs/2005.00928); gradient-weighted relevance for transformers — [Chefer et al. 2021](https://arxiv.org/abs/2012.09838)

### Inferences (concrete test battery, ordered cheapest-first)
1. **Mirror-symmetry test (1 hour, highest value).** For every validation frame, compute f(x) and f(flip_lr(x)). A physically consistent policy satisfies vy(flip x) ≈ -vy(x) and vx(flip x) ≈ vx(x). Report mean(vy(x) + vy(flip x)), which should be about 0. A positive constant here **directly measures the image-independent right bias**. Also report corr(vy(x), -vy(flip x)). Caveats: the fisheye is presumably symmetric, but check that any crop, principal-point offset or OSD overlay is mirrored consistently. Also check the vy sign convention in the dataset.
2. **Blank/constant-input test.** Feed a gray image, a black image, a pole-free background frame, and the dataset mean image. If vy is about the same rightward value as in flight, the head has learned a prior that is not conditioned on the image.
3. **Feature-ablation test.** Feed the head the dataset-mean grid features (or shuffle grid cells spatially). If outputs barely change, the head ignores spatial layout. Compare the output variance explained by image features vs the bias term.
4. **Counterfactual pole edits (sim makes this easy):** in MuJoCo, render the same pose with (a) the pole removed, (b) the pole moved left↔right by +/-0.3 m, (c) the pole color swapped (blue↔pink, since the data has blue trials 0-68 and pink 69-80), (d) the background changed. Plot vy vs pole lateral position (PilotNet-style shift curve). The expected curve is monotonic: pole on the right gives vy left. A flat curve confirms the policy ignores poles. On real images, SAM masks exist, so inpaint the poles out (or copy-paste them shifted) and run the same test.
5. **Color/session shortcut:** blue vs pink trials are different sessions. Train a linear probe from pooled features to session ID. If session is trivially decodable and sessions differ in mean vy, the policy may key on session cues.
6. **Linear probes on DINOv2 grid features (about half a day):** use the SAM masks to get pole centroid x (and nearest-pole side) per frame, then fit a ridge/logistic probe from (i) full patch tokens, (ii) the 4x8 grid, (iii) the 2x4 grid. If probe accuracy for "nearest pole left/right" is high from features but the policy's turn agreement is 50%, the bottleneck is the head or the data, not the encoder. If the 2x4 pooling destroys pole-side information (low probe accuracy), the pooling is the culprit.
7. **Occlusion sensitivity:** slide a gray patch (one 14-px patch or one grid cell) and record Δvy. This is model-agnostic and gives cleaner evidence than attention maps for a frozen-encoder-plus-head model. Compare the sensitivity maps with the SAM pole masks: report the fraction of total |Δvy| that falls on pole pixels.
8. **Attention rollout / Grad-CAM on the head:** run gradient-based attribution of vy back to the grid cells. Rollout on the frozen DINOv2 only shows what DINOv2 attends to, not what the policy uses. Watch for high-norm artifact tokens (Darcet) dominating maps and average-pooled cells. Consider DINOv2-with-registers (`dinov2_vits14_reg`) as an ablation.
9. **Copycat check:** if any history or previous-action input is used, zero it out and compare. Also compute the per-frame error on keyframes (pilot vy sign changes) vs non-keyframes.

### Gaps
- The full text of de Haan et al. (the PDF did not parse) was not retrieved, so the exact confounded-observation experiments (e.g. a displayed previous action) are not quoted here.
- No source found that specifically studies mirrored-input equivariance tests for drone BC policies. The test is standard practice (cf. flip augmentation in driving) but not cited here.

---

## 5. Data bias audits (lateral command bias, imbalance, per-session differences)

### Takeaway
A constant drift in closed loop that holds regardless of layout is most simply explained by (a) a nonzero mean vy in the training labels, or a long rightward tail, which a weakly image-conditioned head regresses to; (b) a sign/axis convention mismatch between logged labels and sim commands; or (c) a session/color subset with different behavior. Audit the data before changing the model.

### Cited Findings
- Dataset bias and high variance are core limitations of BC. They harm generalization even as data grows, and "high-performing" BC models suffer especially from variance — [Codevilla et al. 2019, ICCV](https://arxiv.org/abs/1904.08980)
- Rare decision moments (keyframes) are underweighted in BC. Upweighting changepoints improves closed-loop behavior — [Wen et al. 2021](https://arxiv.org/abs/2106.06452)
- robomimic found that the quality and source of human demonstrations (e.g. proficient vs multi-human data of varying quality) strongly affect learned policy performance — [robomimic study page](https://robomimic.github.io/study)

### Inferences (concrete audit)
- **Label statistics:** mean, median and histogram of vy over all 22k frames, per trial, per session (blue 0-68 vs pink 69-80), per pilot. Compare the mean training vy (in m/s) with the observed sim drift: over the episode duration, does mean vy x T roughly equal the 13-36 cm right offset? If so, the policy is outputting the data prior.
- **Turn vs straight imbalance:** the fraction of frames with |vy| below the deadband, left vs right counts, and left vs right counts restricted to keyframe windows. If most frames are straight and turns are rare, the head under-fits turns (consistent with "constant-forward beats MAE" and 50% turn agreement).
- **Course-level bias:** does each layout in the dataset require net-right or net-left motion? If most course layouts were flown with a right-side pass, the policy learns "go right" as a layout-independent prior. Mirror augmentation (flip image, negate vy) removes this by construction. After augmenting, re-run the mirror-symmetry test.
- **Pilot bias at zero intent:** the mean vy during frames with no pole in view (use SAM masks to identify them) estimates pilot or stick trim bias.
- **Convention check:** verify that body-frame vy sign, image left/right, and the sim's command frame agree. One sign flip anywhere produces a drift that looks like systematic bias. Use a synthetic test: in sim, command vy = +0.2 m/s for 1 s and confirm the image content moves the expected way.
- **Per-subset evaluation:** report offline and turn-agreement metrics separately per session and color, so a single bad subset cannot hide inside the average.
- **Data-removal sensitivity:** retrain (cheap, frozen encoder) with each session held out, or with the mean vy subtracted, and see whether the drift direction changes.

### Gaps
- No published audit of lateral-command bias in drone teleop datasets was found. The recommendations above are derived from the general BC dataset-bias literature, not a drone-specific source.

---

## 6. Quadrotor / drone-specific IL evaluation practice

### Takeaway
Drone vision-policy papers combine offline regression and classification metrics with closed-loop success-vs-difficulty curves, compare against an oracle or privileged controller, and run real-world zero-shot tests across held-out environments. For Crazyflie-class hardware, also report onboard latency and control rate, because pipeline overheads drastically change closed-loop behavior.

### Cited Findings
- DroNet: an 8-layer ResNet that outputs steering and collision probability. Steering is evaluated offline with explained variance (EVA) and RMSE; collision probability sets forward velocity and steering maps to yaw. The policy was then flown closed loop on several aerial platforms — [Loquercio et al. 2018, DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf); [code](https://github.com/uzh-rpg/rpg_public_dronet); EVA/RMSE usage confirmed in [Loquercio et al. 2019 uncertainty paper](https://arxiv.org/pdf/1907.06890); closed-loop mapping described in [UAV learning survey, arXiv 2402.04418](https://arxiv.org/pdf/2402.04418)
- Learning High-Speed Flight in the Wild: imitation of a privileged expert in simulation. The metric is success rate (goal reached within 5 m without crash) as a function of speed across environments, plus zero-shot real-world tests in forests, snow, derailed trains and collapsed buildings — [Loquercio et al. 2021](https://arxiv.org/abs/2110.05113); [project page](https://rpg.ifi.uzh.ch/AgileAutonomy.html)
- PULP-Frontnet (Crazyflie + AI-deck): onboard CNN at up to 135 fps and < 87 mW. Closed-loop evaluation reported 18 runs at 100% success and compared against a motion-capture oracle, and analyzed how architecture choices affect closed-loop control error — [Palossi et al. 2021](https://arxiv.org/abs/2103.10873)
- Nano-drone closed-loop throughput can drop 33-92% below inference-only throughput because of camera/processing pipelining and Wi-Fi streaming — [NanoCockpit 2026](https://arxiv.org/html/2601.07476)

### Inferences
- Report **success vs difficulty curves** (pole density, lateral gap, forward speed) rather than one number. The right-drift failure should appear as a flat curve vs pole layout but sharply worse on layouts that require left motion.
- Use an **oracle comparison in sim:** a scripted planner with true pole positions gives an upper bound and a "correct vy" label at every *policy-visited* state. This yields a DAgger-style on-policy error metric (policy vy vs oracle vy on the policy's own states), which addresses the compounding-error issue from section 1.
- **Measure the actual closed-loop latency** (image capture to command applied) on the real pipeline, and confirm the sim's 150 ms delay matches it. A latency mismatch changes closed-loop behavior even if offline metrics are identical.

### Gaps
- Specific DroNet numbers (EVA, RMSE, F1) and Deep Drone Racing (Kaufmann et al. 2018) evaluation details were not retrieved in this session.
- No Crazyflie paper using a flow-matching or diffusion BC policy with formal closed-loop statistics was found.

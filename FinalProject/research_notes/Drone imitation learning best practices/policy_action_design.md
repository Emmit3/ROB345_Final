# Action/observation design for generative visuomotor IL policies (diffusion / flow matching), applied to a 20 Hz FPV quadrotor slalom policy

Setup these notes are written for: conditional flow-matching policy, frozen DINOv2-S/14 patch features pooled to 4x8, horizon 1 (one (vx, vy) command per image, no history), 8 Euler steps, noise either fresh per frame or fixed per flight, output EMA (0.7 * previous + 0.3 * new), keyboard labels in {0, +-0.2} m/s per axis, 20 Hz, laptop GPU, analog video link, about 91 real demos (about 25k frames). Only real data can be used for training. Sim is for evaluation only.

## 1. Action chunk length, execution horizon, receding horizon, temporal ensembling

### Takeaway
Every major generative IL method predicts a chunk of future actions, not a single step. Diffusion Policy predicts 16 steps and executes 6-8 at 10 Hz. ACT predicts 100 steps at 50 Hz. pi0 predicts 50 and executes 16-25. Ablations show single-step prediction is much worse: ACT goes from 1% success at k=1 to 44% at k=100, and Diffusion Policy finds an action horizon of about 8 best. Temporal ensembling gives small gains for ACT (+3.3%), but pi0 found it hurt. Theory and experiments (BID) say the best execution horizon shrinks as the environment gets more stochastic.

### Cited Findings
- **Diffusion Policy (Chi et al., RSS 2023) definitions.** Observation horizon To, prediction horizon Tp, execution horizon Ta. Receding-horizon control: predict Tp steps, execute Ta, re-plan. — [Diffusion Policy arXiv HTML](https://arxiv.org/html/2303.04137v5)
- **Diffusion Policy hyperparameters.** CNN-based: To=2, Ta=8, Tp=16 on almost all sim tasks (Lift, Can, Square, Transport, ToolHang, Push-T, Kitchen). Block Push uses To=3, Ta=1, Tp=12. Real Push-T uses To=2, Ta=6, Tp=16. Real Pour/Spread/Mug Flip use To=2, Ta=8, Tp=16. Transformer variant uses Tp=10 on robomimic tasks. — [Diffusion Policy, Tables 7-8](https://arxiv.org/html/2303.04137v5)
- **Diffusion Policy ablation.** "the action horizon of 8 steps to be optimal for most tasks that we tested". Longer horizons slow reaction time. — [Diffusion Policy Sec. 5.3](https://arxiv.org/html/2303.04137v5)
- **Diffusion Policy rates.** Real tasks run the policy at 10 Hz (Push-T commands are linearly interpolated to 125 Hz for the UR5). So Tp=16 is about 1.6 s of plan and Ta=6-8 is 0.6-0.8 s open-loop. — [Diffusion Policy, appendix](https://arxiv.org/html/2303.04137v5)
- **Official real-robot config** (`train_diffusion_unet_real_image_workspace.yaml`): horizon 16, n_obs_steps 2, n_action_steps 8, n_latency_steps 0. — [diffusion_policy GitHub config](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_real_image_workspace.yaml)
- **ACT (Zhao et al., RSS 2023) chunk-size ablation** (sim, no ensembling). Success averaged over 4 settings rises from about 1% at k=1 to 44% at k=100. It tapers slightly at k=200 and 400, which the authors attribute to lost reactivity and the difficulty of modeling long sequences. Adding chunking to the baselines (BC-ConvMLP, VINN) shows the same trend. — [ACT, ar5iv](https://ar5iv.labs.arxiv.org/html/2304.13705)
- **ACT temporal ensembling.** Overlapping chunks are queried every step. Predictions for the same timestep are averaged with weights w_i = exp(-m*i), where w_0 is the oldest prediction and smaller m incorporates new observations faster. Gains: about +3.3% for ACT and about +4% for BC-ConvMLP. VINN gets worse. ACT runs at 50 Hz with chunk size 100 on the real robot. — [ACT, ar5iv](https://ar5iv.labs.arxiv.org/html/2304.13705)
- **ACT on why chunking helps.** Single-step Markovian policies struggle with temporally correlated confounders such as mid-demo pauses, because behavior depends on time as well as state. Chunking mitigates this. The baselines were observed to "pause indefinitely" in some states. — [ACT, ar5iv](https://ar5iv.labs.arxiv.org/html/2304.13705)
- **pi0 (Black et al., 2024)**, a flow-matching VLA.
  - Chunk H=50.
  - Executes open-loop: 16 actions (0.8 s) on 20 Hz robots, 25 actions (0.5 s) on 50 Hz robots.
  - "No temporal ensembling (tried early on, found to hurt performance)."
  - No chunk-length ablation is reported.
  - [pi0 arXiv HTML](https://arxiv.org/html/2410.24164v1)
- **Bidirectional Decoding (BID; Liu, Finn et al., ICLR 2025), theory.** In deterministic environments a longer action horizon is strictly better. In highly stochastic environments a shorter horizon is better. With limited data, extending the context (observation history) tends to hurt, while extending the action horizon gives more robust gains. — [BID arXiv HTML](https://arxiv.org/html/2408.17355v3)
- **BID 1-D diagnostic** (TV distance to expert):
  - Noise 0: horizon 10 is perfect (0.00).
  - Noise 0.4: horizon 1 is best (0.36 vs 1.11 for horizon 10).
  - Noise 0.2: horizon 5 is best, so "a moderate action horizon performs the best" when both idling and noise are present.
  - [BID](https://arxiv.org/html/2408.17355v3)
- **BID method and results.** Sample N=16 candidate chunks (prediction length 16) each step. Pick the one most coherent with the previously committed chunk (backward coherence) and most likely under a strong vs weak policy (forward contrast). Result: about 32% relative improvement over vanilla closed-loop Diffusion Policy across 7 sim tasks, 46% when combined with EMA. More than 26% relative improvement over closed-loop chunking per the abstract. — [BID](https://arxiv.org/html/2408.17355v3); [BID abstract](https://arxiv.org/abs/2408.17355v3)
- **Real-Time Chunking (RTC; Black et al., 2025)** targets pauses and jerks at chunk boundaries caused by inference latency. It generates the next chunk while the current one executes, "freezing" actions guaranteed to execute and "inpainting" the rest. It needs no retraining and works with any diffusion or flow policy. Described as "uniquely robust to inference delay". The abstract gives no numbers. — [RTC arXiv abstract](https://arxiv.org/abs/2506.07339)

### Inferences
- **Recommended chunk for the drone.** The horizon-1 policy is the exact configuration that every ablation above shows to be worst: ACT's k=1 is 1% vs 44%, and Diffusion Policy's single-step baselines overfit to pauses. A natural first change is to predict Tp of about 8-16 future commands (0.4-0.8 s at 20 Hz). This matches Diffusion Policy's Tp=16 at 10 Hz in wall-clock terms only at the low end. A slalom gate passage is roughly a 0.5-1 s maneuver, so Tp=16 at 20 Hz (0.8 s) covers one "decision".
- **Recommended execution horizon.** A small quadrotor over a noisy analog link is a stochastic environment (drift, wind, video dropouts). BID's theory points to a short-to-moderate execution horizon: Ta of about 2-6 steps (0.1-0.3 s). Then re-plan, possibly with ACT-style temporal ensembling or BID-style coherence selection, rather than open-loop execution of the full chunk.
- **Cheap path.** Training with Tp=16 and executing Ta=4 with exponential ensembling over overlapping chunks is a low-risk change. It keeps 20 Hz closed-loop reactivity while gaining the temporal-consistency benefit. For a 2-D action, BID's N=16 batch is nearly free on a laptop GPU.
- **Why pi0's result may not transfer.** pi0's finding that temporal ensembling hurt comes from a 3B-parameter model on very large data. ACT's +3.3% comes from small-data single-task training, which is closer to the drone's regime.

### Gaps
- No published chunk/execution-horizon ablation for quadrotor velocity-command policies from FPV images was found. All numbers above come from manipulation.
- RTC's quantitative results (latency robustness curves, horizons used) were not retrieved. Only the abstract was read.
- ACT's chosen value of m was not stated in the text retrieved.

## 2. Observation history (frame stacking) and proprioception

### Takeaway
Conditioning on history often hurts behavior cloning through causal confusion and the copycat problem. These are especially likely when expert actions are strongly autocorrelated, as keyboard teleop labels are. Diffusion Policy uses only 2 frames and found that vision-based performance degrades with longer observation horizons. ACT and pi0 use only the current frame plus current proprioception. If history is added, keep it short (2 frames), never feed past actions, and consider keyframe upweighting at action changepoints.

### Cited Findings
- **de Haan et al. (NeurIPS 2019), foundational.** In behavior cloning, giving the imitator more information (e.g., including the previous action or extra state) can make performance worse, because the learner latches onto nuisance correlates of the expert action ("causal confusion"). — [Causal Confusion in Imitation Learning, arXiv 1905.11979](https://arxiv.org/abs/1905.11979)
- **Wen et al. (NeurIPS 2020), foundational, the "copycat" problem.** With observation histories and temporally correlated expert actions, "the imitator learns to cheat by predicting the expert's previous action, rather than the next action". Distribution shift makes this worse. Their fix is an adversarial feature representation that removes previous-action information, which "improves performance significantly". — [Fighting Copycat Agents, arXiv 2010.14876](https://arxiv.org/abs/2010.14876)
- **Wen et al. 2021 (Keyframe-Focused Visual IL).** "many seemingly paradoxical results show better performance for policies that only access the most recent observation." Their fix: upweight training samples at expert action changepoints (keyframes). It improves over baselines on image-based MuJoCo and CARLA driving, and is claimed to "resolve a long-standing issue in behavioral cloning for driving". — [arXiv 2106.06452](https://arxiv.org/abs/2106.06452)
- **Diffusion Policy observation-horizon ablation (App. B.1).** State-based policies are insensitive to To. Vision-based policies, especially the CNN variant, get worse as To increases. To=2 "works well for most tasks". — [Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- **BID.** With limited data, extending context length tends to hurt, while extending action horizon helps. — [BID](https://arxiv.org/html/2408.17355v3)
- **ACT inputs.** Current 4 RGB images plus current joint positions (14-DoF). No observation history. — [ACT](https://ar5iv.labs.arxiv.org/html/2304.13705)
- **pi0 inputs.** Single-timestep observation: images, language, and joint angles q_t via a linear projection. No history. — [pi0](https://arxiv.org/html/2410.24164v1)
- **Diffusion Policy proprioception.** End-effector pose (and gripper width) is included. For bimanual tasks both actual and desired values are included. — [Diffusion Policy](https://arxiv.org/html/2303.04137v5)

### Inferences
- **Copycat risk for this dataset.** Keyboard labels are piecewise constant: long runs of identical (vx, vy), punctuated by rare switches. That is the textbook high-autocorrelation regime where copycat appears. Any input that leaks the previous command will be exploited:
  - previous action
  - measured body velocity, which closely tracks the last commanded velocity
  - optical-flow-like differences between stacked frames, which encode recent motion
  
  If you add proprioception, prefer quantities that are not a proxy for the previous command (e.g., height is likely safer than vx/vy velocity). Validate by checking whether the closed-loop policy fails to initiate turns, the copycat signature: it keeps doing what it was doing.
- **If you stack frames, use 2.** Diffusion Policy's default and best is To=2 (at 10 Hz, so 0.1 s apart). At 20 Hz, using frames t and t-2 gives the same spacing. Combine with keyframe upweighting at label changepoints. These are easy to detect in keyboard data: any frame where the label changes.
- **Effective sample count.** With about 91 demos, copycat effects are amplified because the number of switch events is small. Most frames are "continue the same key". Upweighting changepoints (Wen 2021) is likely more valuable than adding history.

### Gaps
- The quantitative numbers in Wen 2020/2021 and de Haan 2019 (single-frame vs history success rates) were not retrieved. Only the abstracts were read.
- No direct evidence was found on including velocity or height state for drone visuomotor IL.

## 3. Multimodality vs. jitter between modes at run time

### Takeaway
Generative policies represent multiple modes. If they are sampled independently each control step, they can alternate between modes and jitter. The literature's main fixes are chunking (commit to one mode for Ta steps), coherence-based sample selection (BID), and inpainting/freezing across chunks (RTC). Naive output averaging (EMA / temporal ensembling) is task-sensitive and can average incompatible modes.

### Cited Findings
- **Diffusion Policy on mode commitment.** "Diffusion Policy learns both modes and commits to only one mode within each rollout". Predicting action sequences prevents consecutive actions from alternating between modes, which would cause jitter. — [Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- **Diffusion Policy on idle actions.** "single-step policies can easily overfit to this pausing behavior". Real Push-T idle actions were not removed, which contributed to baseline overfitting. — [Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- **BID on resampling.** Resampling every step "destroys the consistency preserved within each chunk, potentially leading to oscillations between different strategies".
- **BID on EMA.**
  - EMA is sensitive to its decay rate, and the optimal value "differs significantly" across tasks.
  - Averaging predictions that follow different latent strategies "can introduce adverse effects."
  - EMA was competitive on several tasks but dropped on 2 of 7.
  - "Warmstart" (initializing from the previous plan) degraded 3 of 7 tasks.
  - [BID](https://arxiv.org/html/2408.17355v3)
- **BID with VQ-BeT on Push-T** (closed-loop, success % at noise 0 / 1.0 / 1.5):
  - Vanilla: 48.9 / 38.3 / 29.5
  - EMA: 52.6 / 35.7 / 18.4
  - BID: 54.4 / 45.3 / 31.7
  
  EMA helps at low noise but hurts badly under perturbation. — [BID](https://arxiv.org/html/2408.17355v3)
- **BID cost.** 1 sample: 13.2 ms. 8 samples: 25.2 ms. 32 samples: 26.8 ms (A5000). All steps parallelize. — [BID](https://arxiv.org/html/2408.17355v3)
- **ACT temporal ensembling.** It averages predictions for the same future timestep from different queries, not adjacent timesteps, and gives +3.3%. — [ACT](https://ar5iv.labs.arxiv.org/html/2304.13705)
- **RTC.** Inpainting the next chunk conditioned on the frozen, already-committed actions gives smooth transitions between chunks. — [RTC](https://arxiv.org/abs/2506.07339)

### Inferences
- **Fresh noise per frame with horizon 1** is the configuration BID calls out as causing oscillation between strategies (e.g., pass a pole left vs right).
- **Fixed noise per flight** is a crude form of mode commitment. It makes the noise-to-action map deterministic, so the policy becomes a deterministic function of the image. This removes sampling jitter but not image-noise-driven flips at the decision boundary, and it may bias the whole flight toward one mode.
- **The 0.7 EMA on outputs** is exactly the "average across modes" operation BID warns about. Mixing a "left 0.2" and a "right 0.2" sample yields near-zero or intermediate commands that no demonstrator ever produced. It also adds lag: the time constant is about 1/(1-0.7) ≈ 3.3 frames, or about 0.17 s at 20 Hz.
- **Literature-backed replacement:**
  1. Predict a chunk (Tp of about 16).
  2. Execute Ta of about 2-4.
  3. Select among N parallel samples the one closest (L1/L2) to the remaining part of the previously committed chunk (BID's backward-coherence term alone is a simple version).
  4. Optionally apply ACT-style ensembling over overlapping chunks instead of EMA over single outputs.

### Gaps
- Exact per-task Diffusion Policy numbers for BID vs EMA vs warmstart are in figures not retrieved.
- No study was found that directly compares fixed-noise-per-episode sampling against these alternatives.

## 4. Discrete / quantized teleoperation labels (keyboard 0 / +-v)

### Takeaway
There is no controlled study of keyboard-quantized labels specifically. Recent evidence (2026) says even naive uniform-bin classification heads "can match or even outperform" continuous (regression or flow) heads, and that the main weakness of discrete heads is factorization across dimensions and timesteps, not precision. With a tiny joint action space (3 x 3 = 9 per step), a joint categorical head avoids factorization error entirely. FAST/VQ tokenizers are designed for long, high-frequency continuous chunks and are overkill here.

### Cited Findings
- **"When Do Discrete Actions Make Good Continuous Controllers?" (arXiv 2610.20429, 2026).**
  - "discrete action prediction, even the most naive, uniform-bin quantization, can match or even outperform" continuous policies on success rate.
  - "the challenge to discrete action policies is not action precision, but rather factorization error" from product distributions over timesteps and dimensions.
  - Discrete flows or classifier-free-guidance sharpening make within-chunk action changes more responsive.
  - Geometric priors do not consistently help.
  - [arXiv 2610.20429 abstract](https://arxiv.org/abs/2610.20429)
- **Mixed evidence on bins vs MSE.** A search summary of the same paper reports that 512 uniform bins underperform MSE regression on CALVIN but outperform it on Meta-World. This was not verified in the full text. — [arXiv 2610.20429 (search summary)](https://arxiv.org/pdf/2610.20429)
- **Pearce et al. (ICLR 2023).** Per-dimension binning and k-means binning both have drawbacks for continuous human behavior. With k-means, too few clusters miss actions and too many make learning hard. This motivated diffusion for continuous, multimodal human actions. — [Imitating Human Behaviour with Diffusion Models, arXiv 2301.10677](https://arxiv.org/pdf/2301.10677)
- **FAST (Pertsch et al., 2025).** Per-dimension, per-timestep binning "typically perform[s] poorly when learning dexterous skills from high-frequency robot data". FAST applies a DCT to action chunks for compression. With pi0 it matches diffusion VLAs and trains up to 5x faster. — [FAST, arXiv 2501.09747](https://arxiv.org/abs/2501.09747)
- **ACT, CVAE ablation on multimodality in human data.** Removing the CVAE objective barely matters on deterministic scripted data, but on human data success drops from 35.3% to 2%. Human demos need a multimodal or stochastic head. — [ACT](https://ar5iv.labs.arxiv.org/html/2304.13705)

### Inferences
- **The labels are already a 9-way categorical variable per step** (vx in {-0.2, 0, +0.2} x vy in {-0.2, 0, +0.2}). Options, in rough order of expected value for about 25k frames:
  - **(a) Joint 9-way softmax head** per future step (chunk of Tp categorical outputs) with cross-entropy. This is the simplest. It is inherently multimodal, so a CVAE or flow is unnecessary for per-step multimodality. It avoids the factorization error the 2026 paper identifies, because the 2 dimensions are jointly modeled. Across timesteps it is still factorized, so pair it with coherence selection or ensembling of probabilities.
  - **(b) Keep flow matching but snap or round outputs to the label grid**, or train on smoothed labels.
  - **(c) FAST / VQ-BeT tokenizers.** Their motivation (high-frequency, high-DoF smooth trajectories) does not apply to 2-D ternary data.
- **Label smoothing in time is an untested but plausible option.** Low-pass filter the keyboard sequence, e.g., a short causal or non-causal window, before training a continuous head. Keyboard step changes are not the operator's true intent and imply infinite acceleration. The trade-off is that it blurs the changepoints that carry the most information (Wen 2021). Chunk prediction gets much of the same benefit without altering labels.
- **Continuous heads trained on ternary targets** (flow matching or MSE) will place probability mass between modes where the data is ambiguous. Combined with output EMA, this produces commands like 0.06 m/s that were never demonstrated. A categorical head with argmax or sampling, plus a hysteresis or minimum-dwell rule, matches the demonstrator's action set.

### Gaps
- No paper was found that compares classification vs regression vs flow specifically on keyboard or ternary teleop labels with small data.
- No direct evidence was found on label smoothing (in time or across classes) for IL action labels. The HL-Gauss "classification instead of regression" literature is from value learning in RL and was not verified here.

## 5. Sampling steps vs quality; few-step / 1-step

### Takeaway
Flow and consistency policies work well with very few steps. pi0 uses 10 Euler steps. Consistency Policy's 1-step results are close to 100-step DDPM, at about 10x faster inference on a laptop GPU. For a 2-D action, 8 Euler steps is already generous. 1-4 steps are worth testing, and the saved latency could pay for chunking or multi-sample selection.

### Cited Findings
- **pi0.**
  - 10 forward-Euler integration steps (δ=0.1).
  - Latency on an RTX 4090: 14 ms image encoders, 32 ms observation forward pass, 27 ms for 10 action-expert passes, 73 ms total on-board.
  - τ during training is sampled from a shifted Beta(1.5, 1) emphasizing noisy timesteps, with s=0.999. The authors argue uniform and logit-normal sampling are suboptimal for actions.
  - [pi0](https://arxiv.org/html/2410.24164v1)
- **Diffusion Policy.** 100 training iterations. Real-world DDIM uses 10-16 inference steps. The paper says "DDIM with 100 training iterations and 10 inference iterations enables 0.1s inference latency on a Nvidia 3080 GPU". Appendix tables list 16 eval iterations for real tasks. The public real-image config file lists num_inference_steps 100, which conflicts with the paper's 16. — [Diffusion Policy](https://arxiv.org/html/2303.04137v5); [config](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_real_image_workspace.yaml)
- **Diffusion Policy noise schedule.** Square-cosine (iDDPM) worked best. — [Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- **Consistency Policy (Prasad et al., RSS 2024)** success rates (Lift / Can / Square / ToolHang / Push-T):

  | Policy | NFE | Lift | Can | Square | ToolHang | Push-T |
  |---|---|---|---|---|---|---|
  | DDPM | 27 | 1.00 | .97 | .93 | .79 | .87 |
  | DDIM | 9 | 1.00 | .82 | .85 | .14 | .78 |
  | CP 1-step | 1 | 1.00 | .98 | .92 | .70 | .82 |
  | CP 3-step | 3 | 1.00 | .95 | .96 | .77 | .84 |

  Laptop GPU (RTX 3070 Ti): DDIM about 192 ms vs CP about 21 ms. Real-world success is comparable (e.g., Plug Insertion 0.6 DDIM vs 0.7 CP). — [Consistency Policy HTML](https://arxiv.org/html/2405.07503v2)
- **Other few-step work.** COT-Policy reports high-quality actions in 1-2 steps. E3Flow compares rectified flow at 1 / 5 / 10 steps (about 0.16 s vs 0.51 s inference). One-step distillation of conditional flow-matching teachers is an active area (2025-2026). These are search-snippet-level claims only. — [COT-Policy](https://export.arxiv.org/pdf/2505.01179); [E3Flow](https://arxiv.org/pdf/2603.23227); [arXiv 2603.09415](https://arxiv.org/pdf/2603.09415)

### Inferences
- **8 Euler steps is reasonable.** It is in line with pi0's 10. For a 2-D action with essentially 9 discrete modes, a straight-ish flow likely needs only 2-4 steps. Sweep 1/2/4/8 steps and measure closed-loop flight, not training loss.
- **Spend the latency savings** on N parallel samples for coherence selection (Section 3), not on more steps.

### Gaps
- Exact 1-step vs multi-step success tables for E3Flow and COT-Policy were not retrieved.

## 6. Inference latency, control rate and the analog link

### Takeaway
Diffusion Policy tolerates up to about 4 steps of latency in sim. Velocity control is more latency-sensitive than position control. Chunked policies can compensate for known latency by skipping the first few predicted actions (Diffusion Policy's n_latency_steps) or by RTC-style freezing. Teleop studies show control rate matters: 5 Hz teleop increased task time by 62% vs 50 Hz.

### Cited Findings
- **Diffusion Policy latency.** Peak performance is maintained up to 4 steps of latency in sim. "Diffusion Policy with a position-control action space consistently outperforms Diffusion Policy with velocity control", and velocity control is more affected by latency. — [Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- **Diffusion Policy config** exposes `n_latency_steps` (0 in the real config) to drop the first predicted actions that would already be stale on execution. — [config](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_real_image_workspace.yaml)
- **ACT teleop user study** (6 participants). 5 Hz vs 50 Hz control increased completion time by 62% (zip-tie threading 33 s vs 20 s, cup unstacking 16 s vs 10 s, p<0.001). ACT inference is about 0.01 s. — [ACT](https://ar5iv.labs.arxiv.org/html/2304.13705)
- **RTC** handles inference delay in chunked flow policies by freezing and inpainting. — [RTC](https://arxiv.org/abs/2506.07339)

### Inferences
- **Latency sources in this system:**
  - analog video capture and digitization (typically tens of ms; unmeasured here)
  - DINOv2 forward pass
  - flow sampling
  - radio command latency
  
  Combined, these plausibly exceed one 50 ms control tick. With a chunked policy, measure the end-to-end delay d (in ticks) and execute starting from predicted step d (latency skipping). A horizon-1 policy cannot do this.
- **Velocity commands are the latency-sensitive action type** per Diffusion Policy. Integrating to a position or heading target is an option, but keyboard velocity labels make velocity the natural label space here.

### Gaps
- No measurements of analog FPV link latency were found in this scope.

## 7. Training length, EMA of weights, LR schedule (small datasets)

### Takeaway
Diffusion Policy's real-robot recipe:
- AdamW, lr 1e-4 (betas 0.95/0.999, wd 1e-6)
- cosine schedule with 500 warmup steps
- batch 64
- EMA of weights (power 0.75, max 0.9999)
- 600 epochs (real config); 1000-3000 epochs in the paper

ACT uses lr 1e-5, batch 8, and keeps the best validation-loss checkpoint. Long training with weight EMA is standard. Diffusion Policy evaluates the average of late checkpoints rather than early-stopping on loss.

### Cited Findings
- **Diffusion Policy real-image config.** AdamW lr 1e-4, betas [0.95, 0.999], eps 1e-8, weight_decay 1e-6; cosine LR with 500 warmup steps; batch 64; num_epochs 600; use_ema True with inv_gamma 1.0, power 0.75, min 0.0, max 0.9999; checkpoint every 50 epochs, keeping top-5 by train_loss. — [config](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_real_image_workspace.yaml)
- **Diffusion Policy paper.**
  - Sim image tasks: 3000 epochs. State tasks: 4500 epochs. Results average the last 10 checkpoints (every 50 epochs) over 3 seeds.
  - Real Sauce Pouring/Spreading: 1000 epochs. Real Push-T: fixed 12 h of training.
  - Batch 64 (image) / 256 (state).
  - Warmup 500 (CNN) / 1000 (transformer).
  - Actions min/max normalized to [-1, 1].
  - Fine-tuned pretrained encoders used a 10x lower LR. ResNet-18 trained from scratch with spatial softmax and GroupNorm beat ImageNet/R3M-pretrained encoders on real Push-T.
  - Demo counts: 136 (Push-T), 50 (sauce), 162-284 (bimanual).
  - [Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- **ACT.** lr 1e-5, batch 8, KL weight β=10, dropout 0.1, chunk 100, about 80M params. About 5 h on an RTX 2080 Ti per task. Uses the lowest-validation-loss checkpoint. About 50 demos per task ("10 minutes of demonstrations"). — [ACT](https://ar5iv.labs.arxiv.org/html/2304.13705); [ACT abstract](https://arxiv.org/abs/2304.13705)
- **Consistency Policy.** Dropout 0.2 mattered: removing it at the s→0 steps dropped Square success from .92 to .86. 180 real demos. — [Consistency Policy](https://arxiv.org/html/2405.07503v2)

### Inferences
- **The dataset is in the same size class as these real-robot papers.** About 91 demos and 25k frames is comparable to Diffusion Policy's 136-demo Push-T. The Diffusion Policy recipe (lr 1e-4 cosine, weight EMA up to 0.9999, hundreds to thousands of epochs, batch 64) is a sensible default.
- **Checkpoint selection.** With frozen DINOv2 features, the trainable head is small and can be trained long. Select checkpoints by closed-loop metrics (or the sim evaluator, which is used for evaluation only), not by flow-matching validation loss.
- **Weight EMA is distinct from the output EMA (0.7) currently used.** The former is standard practice. The latter is not used by any of these methods; they use chunking or ensembling instead.

### Gaps
- ACT's number of training steps or epochs was not stated in the retrieved text.
- No retrieved source quantifies the gain from weight EMA in IL policies.
- No retrieved source quantifies how well validation loss correlates with rollout success.

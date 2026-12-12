# Implementation bugs and audit checklist for flow-matching action policies and imitation-learning data pipelines

Project context: a rectified-flow policy (velocity from Gaussian noise to the action chunk, 8 Euler steps) on a frozen DINOv2 ViT-S/14 (bf16 autocast, patch tokens average-pooled to a 2x4 or 4x8 grid, then a linear projection). Actions are planar (vx, vy) divided by the max absolute speed in the training split. A horizontal flip augmentation negates vy, and SAM masks drive pole recoloring. Data is ~20 Hz teleop with a top crop, idle trimming, and windows that end at recording gaps. Observed symptoms: jitter, because every frame draws fresh noise, and a constant rightward drift in closed-loop sim.

## Q1. Flow matching / diffusion policy pitfalls (time convention, normalization, sampling, chunking, ensembling)

### Takeaway
The two observed symptoms correspond to known failure modes.
- **Jitter** is what Diffusion Policy predicts when each step is sampled independently from a multimodal distribution: consecutive actions can come from different modes. The documented remedies are:
  - action chunking with receding-horizon execution (commit to Ta steps, with Ta = 8 best in Chi et al.);
  - temporal ensembling (ACT);
  - warm-starting, RTC, or BID.
- **Time and velocity sign conventions** differ between references. In openpi pi0, t=1 is noise and t=0 is data, and the target is noise minus actions. A mismatch between the training target and the sampler's direction or dt sign is a top-priority bug to rule out.

### Cited Findings
**Time and velocity conventions (verified in code)**
- openpi pi0 training: `time = beta(1.5, 1) * 0.999 + 0.001`; `x_t = t * noise + (1 - t) * actions`; target `u_t = noise - actions`. Sampling starts at t=1.0 from `noise = normal(...)`, uses `dt = -1.0 / num_steps` with default `num_steps = 10`, steps `x_t + dt * v_t`, and loops while `time >= -dt/2` so float error does not drop the final step. — [openpi pi0.py](https://raw.githubusercontent.com/Physical-Intelligence/openpi/main/src/openpi/models/pi0.py)
- Rectified flow learns an ODE that "follow[s] the straight paths connecting the points drawn from π0 and π1" by "solving a straightforward nonlinear least squares optimization problem". Recursive rectification ("reflow") straightens the paths so that "a single Euler discretization step" can be enough. — [Liu et al., Rectified Flow, arXiv 2209.03003](https://arxiv.org/abs/2209.03003)
  - The abstract does not state the interpolation formula. The usual RF / Lipman form (x_t = t·x1 + (1−t)·x0, with x0 = noise, x1 = data, target x1 − x0) is the *opposite* direction to pi0. I did not verify that formula from the fetched text (see Gaps).

**Jitter, multimodality and chunking (Diffusion Policy)**
- If actions are sampled independently from a multimodal distribution, "consecutive actions could be drawn from different modes, resulting in jittery actions". — [Chi et al., Diffusion Policy](https://arxiv.org/html/2303.04137v5)
- Diffusion Policy "commit[s] to the action-sequence prediction produced by a diffusion model for a fixed duration before replanning". It defines horizons To (observation), Tp (prediction) and Ta (execution), and found "the action horizon of 8 steps to be optimal for most tasks". It notes that "too long a horizon reduces performance due to slow reaction time". — [Chi et al.](https://arxiv.org/html/2303.04137v5)
- The same paper warm-starts the next inference with the previous action-sequence prediction to improve receding-horizon control. — [Chi et al.](https://arxiv.org/html/2303.04137v5)
- In Push-T, Diffusion Policy "learns both modes and commits to only one mode within each rollout". — [Chi et al.](https://arxiv.org/html/2303.04137v5)
- Idle actions happen "when a demonstration is paused", and "single-step policies can easily overfit to this pausing behavior". — [Chi et al.](https://arxiv.org/html/2303.04137v5)

**Velocity vs position control and latency (Diffusion Policy)**
- Position control "consistently outperforms" velocity control for Diffusion Policy, and "velocity control is more affected by latency than position control", which the authors attribute to compounding error. — [Chi et al.](https://arxiv.org/html/2303.04137v5)
  - This is relevant because the project's actions are velocities.
- Diffusion Policy keeps peak performance in sim with latency up to 4 steps. Hardware commands are predicted at 10 Hz and interpolated to 125 Hz. — [Chi et al.](https://arxiv.org/html/2303.04137v5)

**Component ablation (Unpacking Diffusion Policy)**
- Action-sequence execution improves performance by 10–20% on most tasks. Removing receding-horizon control costs ~15% on long-horizon tasks. Observation history matters mainly for absolute-control tasks. — [Unpacking the Individual Components of Diffusion Policy, arXiv 2412.00084](https://huggingface.co/papers/2412.00084.md)

**ACT chunking and temporal ensembling**
- ACT predicts k future steps, which "reduces the effective horizon of the task by k-fold, mitigating compounding errors". Chunking "can also help model non-Markovian behavior", such as pauses. — [Zhao et al., ACT](https://arxiv.org/html/2304.13705)
- Naive chunking incorporates new observations "abruptly every k steps and can result in jerky robot motion". ACT's fix is to "query the policy at every timestep" and "aggregate actions predicted for the same timestep" with weights w_i = exp(−m·i). This incurs "no additional training cost, only extra inference-time computation". — [Zhao et al.](https://arxiv.org/html/2304.13705)

**Smoothing across chunk boundaries (RTC, BID)**
- Real-Time Chunking (Black, Galliker, Levine; NeurIPS 2025) generates the next chunk while the current one executes. It freezes the actions that will run during inference delay and inpaints the rest. It applies to any diffusion or flow policy without retraining. — [RTC, arXiv 2506.07339](https://arxiv.org/html/2506.07339v2)
  - A follow-up moves the delay simulation into training time to remove inference overhead. — [arXiv 2512.05964](https://arxiv.org/html/2512.05964v2)
- Bidirectional Decoding (BID) samples several chunks per step and picks one by "backward coherence", which favors samples consistent with previous decisions, plus forward contrast. The authors report a 46% relative improvement when combined with EMA. — [Liu et al., BID, arXiv 2408.17355](https://arxiv.org/abs/2408.17355v3); [project page](https://bid-robot.github.io)

**Noise as the source of stochasticity**
- In flow and DDIM-style policies, the ODE is deterministic and stochasticity comes from sampling the *initial* noise. Some works initialize from the previous action instead of pure Gaussian noise to cut latency. — [L1 Sample Flow, arXiv 2511.17898](https://arxiv.org/html/2511.17898v1); [WarmPrior, arXiv 2605.13959](https://arxiv.org/pdf/2605.13959)
  - The search summary attributes these points to that result set. I did not read each paper fully.

**Normalization**
- Diffusion Policy-style codebases use min-max normalization to [-1, 1] (normalizer.py in reimplementations). — [ngmor/diffusion_policy fork](https://github.com/ngmor/diffusion_policy)
  - Low confidence: this comes from a search snippet, and the primary-repo normalizer code was not fetched.

### Inferences
- **Audit item: time and velocity convention consistency.**
  - Bug: training uses x_t = t·x1 + (1−t)·noise with target x1 − noise (data at t=1), but the sampler starts at t=1 or steps with negative dt (pi0 style), or the reverse. The flow then integrates the wrong way or is evaluated at t values it never saw.
  - Symptom: outputs biased toward a near-constant mean or the wrong scale.
  - Test: (a) Take a training batch, build x_t at t=0.5, and confirm x_t + (1−t)·v̂ ≈ x1 under the training convention. (b) Integrate 8 steps from noise and compare to ground truth on training frames. MSE should approach the training-set noise floor. (c) Print t at each Euler step and check that it covers [0, 1] in the trained direction and that the last step is not dropped (see pi0's `-dt/2` tolerance).
- **Audit item: fresh noise every frame plus executing only the first action = jitter.**
  - This is the independent-sampling failure Chi et al. describe.
  - Fixes, in order of effort:
    1. Execute Ta > 1 actions per inference (receding horizon).
    2. Add ACT-style temporal ensembling.
    3. Use a fixed noise seed per episode, or zero initial noise, for a deterministic mode-mean-like output. This removes multimodality but stops mode flipping.
    4. Warm-start from the shifted previous chunk.
    5. Use RTC-style inpainting.
  - Test: run the sampler K=32 times on one fixed frame and plot the spread of vy. Large spread or bimodality explains the jitter.
- **Audit item: normalization.**
  - Scale-by-max (divide by max |v|) maps 0 to 0, so it is safer for preserving sign than min-max. Min-max with asymmetric data maps zero velocity to a nonzero normalized value, and a stats mismatch then shows up directly as a constant bias (drift).
  - Check that the *same* stored scale is loaded at inference, not recomputed on a different split.
  - Check that outputs are clipped to [-1, 1] *after* the final Euler step, not before the integration ends.
- **Audit item: step count.** 8 Euler steps is fine if the learned flow is near-straight. Test by comparing 1, 4, 8, 16 and 32 steps on training frames. If the MSE changes a lot, the flow is curved or the convention is off.

### Gaps
- I did not fetch the Lipman et al. Flow Matching paper (arXiv 2210.02747) to quote its time convention verbatim. From background knowledge (not verified here), it uses p0 = noise and p1 = data, the opposite of pi0.
- I found no specific Diffusion Policy or LeRobot GitHub issue documenting normalizer-stat mismatch causing jitter or drift. Searches returned papers only.
- The LeRobot ACT docs page fetched did not expose `temporal_ensemble_coeff` or `n_action_steps` text.

## Q2. Data pipeline bugs common in imitation learning (alignment, flip augmentation, preprocessing mismatch, leakage, imbalance)

### Takeaway
The pipeline items with the most leverage are:
- **Label timing:** whether the action at frame t is the command issued after seeing frame t or the one that produced it.
- **The flip-and-negate augmentation:** correct sign, correct axis, and symmetric camera placement.
- **Identical preprocessing at train and inference:** crop, RGB order, resize, normalization.

A practitioner report says sub-frame state/action misalignment degrades policies even when it is invisible in the logs.

### Cited Findings
**Timing and alignment**
- A LeRobot v3 low-cost-arm write-up found that "even sub-frame misalignment between state and action quickly degraded policy performance". It says IL is "unforgiving to temporal noisy labels or causally inconsistent logs". — [Medium: Behind a failed robot learning project](https://medium.com/@hehu2280/behind-a-failed-robot-learning-project-dataset-engineering-training-and-inference-efc1c2bd10e8)
  - This is anecdotal.
- Teleop operators compensate for latency and stiffness, so commanded positions deviate from executed state. Papers compare "future measured joint positions" against "recorded joint commands" as labels. — [Mind the Gap, arXiv 2602.08776](https://arxiv.org/html/2602.08776v1); [Beyond State-as-Action, arXiv 2609.33145](https://arxiv.org/pdf/2609.33145)
- A multi-rate alignment recipe caches recent messages per modality, finds the nearest timestamps, and realigns all modalities to the latest-of-the-nearest time. — [arXiv 2502.05397](https://arxiv.org/abs/2502.05397v2)
  - This is from a search summary.

**Flip augmentation**
- Standard BC driving practice is to flip the image left/right **and negate the steering label**, which doubles the data and balances turn direction. — [navoshta/behavioral-cloning](https://github.com/navoshta/behavioral-cloning); [Labonneguigue/CarND-Behavioral-Cloning](https://github.com/Labonneguigue/CarND-Behavioral-Cloning)
- A 2024 BC reality-check paper flips with p=0.5 and "inverts the steering angle". Its authors note that augmentation is not always beneficial. — [arXiv 2409.07218](https://arxiv.org/pdf/2409.07218)
- Courseware on dataset bias ("right turn trap") uses flipping to turn each right-turn example into a left-turn one. — [Runestone AI Robotics: dataset bias right turn trap](https://runestone.academy/ns/books/published/airobotics200/sec_dataset_bias_right_turn_trap.html)
- Some pipelines flip images without describing any label change. — [arXiv 2006.11670](https://arxiv.org/pdf/2006.11670)
  - Inference: this is a common silent bug.

**Copycat / causal confusion**
- History-conditioned BC can learn to copy the previous expert action (the "copycat" shortcut). This works on training data but fails in deployment. — [Wen et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html)
  - Related follow-up: [Residual Action Prediction, arXiv 2207.09705](https://arxiv.org/pdf/2207.09705.pdf)

**General data-inspection recipe (Karpathy)**
- "Become one with the data": look for duplicates, corrupted labels and imbalances.
- "Visualize just before the net": inspect exactly what enters `y_hat = model(x)`.
- Start with augmentation turned off.
- Use an input-independent baseline: zero the inputs and confirm the real model beats it.
- — [Karpathy, A Recipe for Training Neural Networks (2019)](https://karpathy.github.io/2019/04/25/recipe/)

### Inferences
- **Off-by-one label.** If the action label at frame t is actually the command that produced frame t (lagged), the policy learns to repeat the past. Velocity copying of this kind is closely related to the copycat effect.
  - Test: cross-correlate commanded vy against image optical flow or state-derived velocity over lags −5…+5 frames. The peak lag shows the true latency. Retrain with the label shifted by that lag and compare validation and closed-loop results.
- **Flip sign or axis error.** If vy is defined in a body frame with +y = left, a horizontal image flip should negate vy and leave vx unchanged. Any yaw-rate or heading channel must also be negated.
  - Test: `assert flip(flip(sample)) == sample`. Overlay the action arrow on the image before and after the flip and check visually. Count positive and negative vy in the augmented batches; the mean should be ~0 if flipping is applied with p=0.5 and the base mean is small.
- **Flip asymmetry.** If the camera is mounted off-center, or the top crop is asymmetric, the flipped images are out of distribution. The policy can then learn "flipped-looking image → left" and default to "right" on real frames. Check camera centering.
- **Train/test preprocessing mismatch.** The sim inference path must apply the *same* top crop, RGB order (OpenCV loads BGR), resize interpolation and ImageNet normalization.
  - Test: save the tensor fed to the encoder at train time and at sim inference for the same raw frame, and assert they are near-equal.
  - Encoder features from mismatched preprocessing shift systematically and can produce constant bias.
- **Leakage.** Split train/val by trial or recording, never by random frame. Adjacent 20 Hz frames are near-duplicates, so a random-frame split inflates validation quality.
- **Imbalance.** Report the histogram of vy (and the fraction of |vy| > threshold) per split, with and without flip. Trimming idle periods changes the balance, so recheck after trimming.

### Gaps
- No primary LeRobot doc on label alignment conventions was retrieved.
- No source quantified how much flip augmentation hurts when the camera is asymmetric.

## Q3. Frozen foundation-model encoder pitfalls (DINOv2)

### Takeaway
DINOv2 expects:
- ImageNet mean/std normalization (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225), on RGB input;
- a resolution that is a multiple of the 14-pixel patch.

In HF, `last_hidden_state[:, 0]` is the CLS token and `[:, 1:]` holds the patches, reshaped to (H/14, W/14). Register variants add extra tokens that must be excluded before pooling. Pooling patches to a 2x4 grid keeps only coarse left/right information, so test whether the projection can actually tell left from right.

### Cited Findings
- DINOv2 official constants: `IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)` and `IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)`. The eval transform is Resize(256, BICUBIC) followed by CenterCrop(224). — [dinov2/data/transforms.py](https://raw.githubusercontent.com/facebookresearch/dinov2/main/dinov2/data/transforms.py)
- HF transformers: patch_size defaults to 14. The output is `[B, 1 + num_patches, hidden]`; `cls_token = last_hidden_state[:, 0, :]` and `patch_features = last_hidden_state[:, 1:, :].unflatten(1, (H/14, W/14))`. The processor produces 224×224 by default. — [HF DINOv2 docs](https://huggingface.co/docs/transformers/model_doc/dinov2)
- The same docs note that `torch.jit.trace` produces small mismatches (~1e-4). — [HF DINOv2 docs](https://huggingface.co/docs/transformers/model_doc/dinov2)
  - Inference: small numeric differences between compute paths are expected.
- The registers paper (Darcet et al., ICLR 2024) shows that ViTs, including DINOv2, develop high-norm artifact tokens in patch positions. Adding register tokens fixes this, and the registers are discarded at output. — [Vision Transformers Need Registers, arXiv 2309.16588](https://arxiv.org/html/2309.16588v2)
- A community DINOv2 issue preprocesses at 518×518 (a multiple of 14) with ImageNet mean/std and computes the grid as size / patch_size. — [dinov2 issue #373](https://github.com/facebookresearch/dinov2/issues/373)

### Inferences
- **Normalization and channel order.** Assert that the inputs after normalization have per-channel mean ≈ 0 and std ≈ 1 over a batch. Assert RGB order: feed a pure-red image and check channel 0.
- **Resolution.** If H or W is not a multiple of 14, implementations may silently crop the remainder pixels (often on the right or bottom edge) or interpolate position embeddings. Either is asymmetric. A right-edge crop is a plausible contributor to a left/right asymmetry.
  - Test: assert `H % 14 == 0 and W % 14 == 0` after the top crop and resize.
- **Token slicing.**
  - For `dinov2_vits14_reg` or `Dinov2WithRegisters`, exclude the CLS *and* the 4 register tokens before pooling. Including a register or CLS token in an "average pool" of the grid breaks the spatial layout.
  - When unflattening, confirm row-major (H, W) order and not (W, H). A transposed grid can mix left/right with top/bottom.
  - Test: feed an image with a bright object on the left, then its flip, and check that the pooled 2x4 features swap columns.
- **bf16 autocast.**
  - Precompute features once in fp32 and once in bf16 and compare the cosine similarity of the pooled features. It should be >0.99.
  - Features cached in bf16 at train time but computed in fp32 at inference (or the reverse) give a small systematic shift.
  - Keep the policy head in fp32.
- **eval() mode.** Call `encoder.eval()` and `torch.no_grad()`, and confirm `requires_grad=False` on encoder params. Dropout and drop-path default to 0 in DINOv2 configs, which limits the damage, but verify anyway.
- **Cached features vs augmentation.** If features are precomputed, augmentations (flip, color jitter, SAM recoloring) must be applied *before* encoding. Otherwise flipped labels get paired with unflipped features, which is a classic source of a sign bias. Check that the flip of the image and the negation of vy happen in the same code path.

### Gaps
- The official DINOv2 README text on registers and torch.hub names (`dinov2_vits14_reg`) was not fetched. The 4-register count is from background knowledge.
- I found no source on bf16-specific DINOv2 accuracy loss.

## Q4. Sources of constant lateral drift in BC, and practical unit tests

### Takeaway
A constant rightward drift is a bias, not noise. The ranked suspects:
1. Sign convention mismatch between the dataset's vy and the sim actuator (an inverted axis, or body vs world frame).
2. Flip augmentation that negates the label without flipping the matched features, or the reverse.
3. Normalization offset or stats mismatch.
4. Dataset imbalance, including after idle trimming.
5. Preprocessing asymmetry (crop or 14-px remainder) or a copycat/latency loop.

Karpathy's recipe gives the test order: input-independent baseline, overfit one batch, visualize just-before-the-net, then fixed-batch prediction dynamics.

### Cited Findings
- Karpathy's debugging steps: fix the random seed; disable augmentation first; verify loss at init; run an input-independent baseline (zero the inputs); overfit one batch to ~0 loss; visualize just before the net; visualize prediction dynamics on a fixed batch; use backprop to chart dependencies. — [Karpathy recipe](https://karpathy.github.io/2019/04/25/recipe/)
- Dataset turn imbalance causes directional failure ("performed fairly well on left turns but poorly on sharp right turns"). Flip-and-negate was the remedy. — [Labonneguigue/CarND-Behavioral-Cloning](https://github.com/Labonneguigue/CarND-Behavioral-Cloning); [Runestone right-turn trap](https://runestone.academy/ns/books/published/airobotics200/sec_dataset_bias_right_turn_trap.html)
- Velocity-control policies are more sensitive to latency because of compounding error. — [Chi et al.](https://arxiv.org/html/2303.04137v5)
- Copycat shortcut: repeating previous actions. — [Wen et al. 2020](https://proceedings.neurips.cc/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html)

### Inferences — concrete unit tests and diagnostics
1. **Actuator sign test (sim).** Send constant normalized (vx, vy) = (0, +1)·scale open-loop and confirm the robot moves in the direction the teleop convention calls +vy. Repeat for vx. Also confirm the de-normalization multiplies by the same max speed used in training.
2. **Zero-image / mean-prediction test.** Feed a blank or mean image and a fixed noise seed. The output vy should be ≈ dataset mean vy, which is ≈ 0 with flip. A clearly nonzero value means a bias in head, normalization or convention.
3. **Symmetry (equivariance) test.**
   - For N validation frames, compare E[vy | img] with −E[vy | flip(img)], using the same noise, or an average over 16 noise samples.
   - Report the mean of (vy(img) + vy(flip(img))). It should be ≈ 0.
   - A positive offset means the model is biased right regardless of image content.
4. **Prediction histogram test.** Compare the histograms of predicted vy on training frames (open-loop, noise averaged) against ground-truth vy. Compare means and the sign-fraction.
5. **Overfit one batch.** Use ~8 windows, no augmentation, and train to near-zero flow loss. Then integrate 8 Euler steps from noise and check that the output matches ground truth. If it does not, the bug is in the sampler or time convention, not in the data.
6. **Sampler determinism and spread.** Fix the seed and check that two calls give identical output. Then sweep 32 seeds on one frame and measure the std of vy (this is the jitter source). Also compare the K=8 and K=32 Euler outputs.
7. **Open-loop replay on held-out trials.** Plot predicted vs true vy over time per trial and compute the lag between them via cross-correlation (detects latency or off-by-one).
8. **Train/inference tensor equality.** Run one raw frame through both the dataset pipeline and the sim pipeline and assert the encoder inputs are near-equal (catches crop, BGR, resize and normalization mismatches).
9. **Augmentation pairing test.** In the dataloader, assert that for flipped samples the stored flag matches both the image (compare to `torch.flip`) and the label (vy sign). With cached DINO features, assert the features were computed from the flipped image.
10. **Split audit.** Assert there is no trial id overlap between train and val, and report the vy mean and turning fraction per split.
11. **Normalization round-trip.** Assert `denorm(norm(a)) == a`, that the scale is loaded from the checkpoint and not recomputed, and that clipping is applied only to the final output.

### Gaps
- I found no published case study of rightward drift caused specifically by DINOv2 patch-grid handling. That link is an inference.
- I found no LeRobot or Diffusion Policy GitHub issue directly documenting an "action sign flipped in sim" bug, though it is a well-known practical pitfall.

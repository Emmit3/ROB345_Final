# Learning from inconsistent, multimodal or low-quality human demonstrations, and how to collect and curate demos for consistency

Project context: about 91 keyboard-teleoperated nano-drone demos weaving through coloured poles. Actions are discrete (0 / ±0.2 m/s). In near-identical situations the pilot picked the same side only about 62–68% of the time, and dead-centre poles split 62/38. Frame-only models reach about 76% direction accuracy against an estimated ceiling of about 80–85%. The plan being considered is to re-fly the demos under an explicit rule (decide at a fixed visual cue, pass on the side with more space, use a fixed tie-break, commit, then return to the centre line), with a live on-screen guide.

## Q1: Evidence that demo quality and consistency matter more than quantity in small-data imitation learning

### Takeaway
Several controlled studies show the same thing. Fewer demos from one consistent, proficient operator beat more demos from mixed or inconsistent operators. Adding inconsistent demos to a good base set can actively reduce success. "Quality" mostly means action consistency (low action divergence or conditional entropy at similar states), not state coverage.

### Cited Findings
- **robomimic (Mandlekar et al., CoRL 2021).** The proficient-human (PH) datasets have 200 demos from one operator. The multi-human (MH) datasets have 300 demos from 6 operators of varying skill. Low-dim BC success, PH vs MH: Can 95.3 vs 86.0, Square 78.7 vs 52.7, Transport 17.3 vs 11.3. BC-RNN: Square 84.0 vs 78.0, Transport 71.3 vs 65.3. So 1.5x more data from mixed operators was worse. — [robomimic](https://arxiv.org/html/2108.03298v2)
- robomimic MH subsets (100 demos each). BC on Square: Worse 22.0, Okay 27.3, Better 58.7. BC on Can: 56.7 / 72.0 / 83.3. Mixing Worse+Better (200 demos) gave 46.7 on Square for BC, below Better alone (58.7). Adding weaker data hurt most algorithms. BC-RNN was the exception and "uniformly improve[d] from the added data", but its best MH mixture on Square (74.0) still fell short of PH (84.0). — [robomimic](https://arxiv.org/html/2108.03298v2)
- Lower-quality operators produced longer trajectories, and robomimic uses length as a proxy for quality. — [robomimic](https://arxiv.org/html/2108.03298v2)
- **Belkhale, Cui & Sadigh, "Data Quality in Imitation Learning" (NeurIPS 2023).** The paper frames quality through distribution shift with two properties:
  - *action divergence*: the mismatch between expert and learned-policy actions at the same states, driven by noisy or inconsistent experts;
  - *transition diversity*: system noise that broadens state coverage.
  The paper also finds that state diversity on its own is "not always beneficial". — [Belkhale et al.](https://ar5iv.labs.arxiv.org/html/2306.02437)
- Belkhale et al., PMObstacle with 10 demos. Datasets with expert *policy* noise reached about 78–89% success, while datasets with equivalent *system* noise reached about 88–100%. Adding small transition noise (σs=0.03) to the policy-noise datasets restored about 93–100%. With 1000 demos the action-divergence penalty became small. **Inconsistent actions hurt most in the small-data regime.** — [Belkhale et al.](https://ar5iv.labs.arxiv.org/html/2306.02437)
- Belkhale et al., Square, 200 demos. Moderate transition noise helped, then hurt: σs 0.05 → 55.7%, 0.1 → 69.0%, 0.2 → 82.0%, 0.3 → 50.7%, 0.4 → 44.0%. — [Belkhale et al.](https://ar5iv.labs.arxiv.org/html/2306.02437)
- Belkhale et al., human datasets (their own training setup, so the numbers differ from robomimic's). Square success: PH 58%, Better 36%, Okay 12%, Worse 2%.
  - The "Worse" operator had *low* single-step action variance (0.061) yet the lowest success. The authors attribute this to multimodal behaviour that per-step variance does not capture.
  - State-similarity/coverage did not track success: "Okay" had the highest value but only 12% success.
  — [Belkhale et al.](https://ar5iv.labs.arxiv.org/html/2306.02437)
- **Gandhi, Karamcheti, Liao & Sadigh, "Eliciting Compatible Demonstrations for Multi-Human IL" (CoRL 2022).**
  - Adding 50 demos from different operators to a 50-demo proficient base set on Square Nut changed success from a base of 38.7% to anywhere between 54.3% (compatible operator, +15.6) and 27.3% (incompatible operator, −11.4).
  - On Round Nut, one operator nearly doubled base success and another halved it. "Training on data with incompatible demonstrations can degrade policy performance by seemingly arbitrary amounts."
  - Multimodality here comes from "subconscious, random choices" (e.g., "down, then across" vs "across, then down"), which mirrors the left/right pole choice.
  — [Gandhi et al.](https://arxiv.org/abs/2210.08073)
- Gandhi et al. cite Gopalan et al.: without prompting users with videos or specific subtasks, only about a third of demonstrators provide compatible demonstrations. — [Gandhi et al.](https://arxiv.org/abs/2210.08073)
- **Sakr et al., "Consistency Matters" (THRI).** In two user studies (N=24 on a PR2 button task, N=30 on a UR5 pick-and-place), consistency metrics computed from the demonstration motion predicted 70% and 89% of task-success outcomes respectively. — [Sakr et al.](https://arxiv.org/html/2412.14309v2)
- **Practitioner guidance.** A smaller, consistent dataset can be more useful than a larger noisy one. This is a vendor guide, not a controlled study. — [Trossen Robotics](https://www.trossenrobotics.com/post/robot-data-collection-best-practices-imitation-learning)
- **Closest drone analogue.** Giusti et al. (2016) framed forest-trail following as 3-class image classification (left / straight / right). The CNN reached 85.2% accuracy, against 86.5% and 82% for two human observers on the same task. Inter-human agreement effectively capped achievable accuracy. These figures come from a secondary survey; I did not verify them against the original paper. — [Survey of learning-based multirotor algorithms](https://arxiv.org/pdf/2402.04418)

### Inferences
- The project's 62–68% same-side rate means pass-side labels in ambiguous states are close to coin flips. For any frame-only model, the Bayes-optimal accuracy at such a state is max(p, 1−p) ≈ 0.62–0.68. That is consistent with the estimated 80–85% overall ceiling being set by label noise, not model capacity. More demos under the same inconsistent behaviour cannot raise this ceiling, because it is a property of the conditional label distribution.
- A deterministic rule (more-space side, fixed tie-break) makes the label a function of visible features. The theoretical ceiling then rises towards 100%, limited by perception noise in judging "more space" and by when the decision is made. This is exactly the action-divergence reduction that Belkhale et al. show matters most at small N (10 demos: 78–89% → 88–100%).
- With about 91 demos, the project is firmly in the regime where robomimic and Belkhale show quality dominating quantity.
- Caution: mixing old (inconsistent) and new (rule-consistent) demos recreates the Gandhi incompatible-operator problem. Training on new demos only, or relabelling old ones to the rule, is likely better than pooling.
- Belkhale's transition-diversity result suggests adding controlled variety in start offsets, approach angles and small perturbations while keeping the *decision rule* fixed. Coverage of recovery states helps; inconsistent choices do not.

### Gaps
- I found no study specific to discrete keyboard teleop or to drones that measures demo consistency against downstream success. The Giusti numbers are an analogue only and were not verified at the primary source.
- I could not retrieve robomimic's dataset-size tables (Appendix L, 20/50/100%). The text only says Square and Transport degrade substantially at 20–50% of the data.

## Q2: How multimodality (left vs right) hurts regression/BC, what diffusion/flow, chunking and BID do about it, and whether consistent demos still beat multimodal policies

### Takeaway
MSE-regression BC averages modes: left and right average to "straight into the pole". Expressive generative policies (diffusion/flow) and action chunking can represent and commit to one mode, and BID improves within-rollout consistency. All of this only *models* the human's randomness. It cannot remove it, and the curation literature shows that removing inconsistent modes still improves even diffusion policies.

### Cited Findings
- Diffusion Policy "learns multi-modal behavior and commits to only one mode within each rollout". By contrast, LSTM-GMM and IBC were biased toward one mode, and BET "failed to commit". In the Push-T case study, Diffusion Policy approached from the left or right with equal likelihood. — [Diffusion Policy project page](https://diffusion-policy.cs.columbia.edu/)
- Gandhi et al. note that explicit multimodal models (MDNs, latent plans, implicit BC) "fail in the sequential, interactive imitation learning setting" when new modes are introduced and the policy is retrained. Their real-robot naive-collection policy blended conflicting "sideways tilt" and "vertical plating" demos, moving sideways and forward before failing. — [Gandhi et al.](https://arxiv.org/abs/2210.08073)
- **BID (Bidirectional Decoding, Liu et al.).**
  - Action chunking helps capture temporal dependencies and latent strategy but reduces reactivity.
  - With multimodal demos, consecutive independently sampled chunks can follow different strategies, and temporal ensembling (EMA) can average them "into an implausible action".
  - BID samples N=16 candidates per step and selects for backward coherence (agreement with the previous decision) and forward contrast.
  - Results:
    - Diffusion Policy on 7 sim tasks: +32% relative over vanilla, +46% when combined with EMA.
    - VQ-BeT on Push-T (closed-loop average): vanilla 38.9, EMA 35.6, BID 43.8.
    - Real-world dynamic picking: about 2x baseline success.
  - Inference cost: 13.2 ms with 1 sample vs about 26 ms with 16–32 samples.
  — [BID](https://arxiv.org/html/2408.17355)
- BID's 1D diagnostic: longer action horizons matched the expert best in deterministic settings (TVD 0.00 at horizon 10 with no noise). Under noise, short horizons won (noise 0.4: horizon 1 → 0.36 vs horizon 10 → 1.11). This is the trade-off between commitment and reactivity. — [BID](https://arxiv.org/html/2408.17355)
- DemInf argues that low conditional action entropy H(A|S) makes demos easier to fit because "low-entropy distributions are simpler and have fewer modes". Filtering by this criterion improved diffusion-style policies on robomimic MH by 5–10%, and by over 10% on Can. — [DemInf](https://arxiv.org/html/2502.08623v2)
- CUPID's Transport MH result: curating to under 33% of 300 demos produced a better diffusion policy than the official one trained on all data. Removing data helped even an expressive multimodal policy class. — [CUPID](https://arxiv.org/html/2506.19121v2)

### Inferences
- With discrete actions (0/±0.2), the project's classifier is already a categorical policy, so it does not average modes the way MSE regression does. It still assigns about 62/38 probabilities at ambiguous states. Argmax then gives a consistent but *arbitrary* side, and sampling gives frame-to-frame flip-flopping. The flip-flopping is the drone analogue of BET's failure to commit and of EMA blending.
- Commitment mechanisms for the current data include action chunking, hysteresis on the side decision, and BID-style coherence with the previous choice. These fix *within-pole* dithering but not *which* side is chosen.
- A rule-consistent dataset attacks the root cause. It removes the need for mode commitment, lets a simple classifier work, and raises the accuracy ceiling. A flow or diffusion policy trained on consistent data should, if anything, do better still. I found no source that runs this exact head-to-head (consistent demos with a unimodal policy vs inconsistent demos with a multimodal policy), but robomimic BC-RNN PH 84.0 vs MH-best 74.0 and CUPID's curated-diffusion result point the same way.

### Gaps
- I found no direct experiment comparing "re-collect consistently with simple BC" against "keep inconsistent data with a diffusion/flow policy plus BID" at a fixed demo budget.
- I did not retrieve exact per-method Push-T numbers from the original Diffusion Policy paper. Third-party reruns differ.

## Q3: Collection-time aids (shared autonomy, assistive interfaces, on-screen guides, operator training, protocols) and their effect on downstream policy success

### Takeaway
Guiding operators *during* collection produces large downstream gains at a fixed demo count, and is cheaper than post-hoc filtering. The relevant aids are showing reference demos, giving live compatibility feedback, and giving corrective replays. Assistive copilots make demos more consistent and roughly triple downstream success in one study. Naive, unguided collection often makes the policy worse.

### Cited Findings
- **Gandhi et al. active elicitation.** The interface had three parts:
  1. *prompting*: the operator watches 5 base-policy demos;
  2. *live feedback*: a green/red indicator per state-action pair;
  3. *rejection*: a demo is rejected if more than 5% of its pairs are incompatible, and the operator is shown the 3 most incompatible segments next to a similar-state expert demo.

  Success rates:

  | Task | Base | Naive | Naive+Filtered | Informed |
  |---|---|---|---|---|
  | Round Nut (n=16) | 13.3 | 9.6 | 9.7 | 15.7 |
  | Hammer Placement | 24.7 | 20.8 | 22.0 | 31.8 |
  | Real Franka food plating (n=4, 5 demos each) | 60 | 30 | – | 85 |

  Informed demos beat naive demos from the *same user* for 3 of 4 operators. Users needed "just 1-2 episodes of feedback". Informed demos were also closer in length to the base demonstrator's. — [Gandhi et al.](https://arxiv.org/abs/2210.08073)
- Gandhi et al. note that naive post-hoc filtering of naive demos barely helped (Round Nut 9.6 → 9.7). Fixing the data at collection time beat filtering. — [Gandhi et al.](https://arxiv.org/abs/2210.08073)
- **Residual Copilot (2026 preprint).** This is RL-trained shared autonomy for teleop. A vision-based Diffusion Policy for gear meshing was trained on copilot-assisted vs plain-teleop demos:
  - matched number of successful demos: grasp 19/20 vs 6/20, insert 9/20 vs 0/20;
  - matched attempts: insert 11/20 vs 1/20.

  The authors describe assisted demos as "more consistent in alignment, contact timing, and approach strategy". Plain-teleop successes had "larger corrective motions, abrupt recoveries". This is a single, unreplicated preprint. — [Residual Copilot](https://arxiv.org/html/2603.17016v2)
- **LeRobot official guidance.** Keep cameras fixed, grasp "the same way each time", and keep the object in view. — [LeRobot docs](https://huggingface.co/docs/lerobot/getting_started_real_world_robot)
- Unofficial best-practice guides recommend:
  - a repeatable strategy with deliberate variation in placement and approach;
  - recording 3–5 test episodes and inspecting them before scaling up;
  - a fixed, high-contrast task area;
  - practising teleop without recording first.

  — [Datasets Best Practices (community)](https://barbarika.gitbook.io/untitled-1/robot-fleet/s0101/datasets-best-practices); [Arm learning path](https://learn.arm.com/learning-paths/laptops-and-desktops/finetune-smolvla-lerobot/5-record-pick-and-place-dataset/); [NVIDIA Isaac Teleop docs](https://nvidia.github.io/IsaacTeleop/main/getting_started/lerobot/data_collection_real.html)

### Inferences
- The proposed live on-screen guide is a lightweight version of Gandhi's prompting plus live feedback. The evidence suggests it is the single highest-leverage change, and that short pilot training (a few practice flights with feedback) is enough.
- Protocol details that map directly onto the literature:
  - fixed decision cue (removes timing variance);
  - fixed tie-break for dead-centre poles (removes the 62/38 split);
  - commit with no mid-pass reversals (removes within-pole mode switching);
  - return to the centre line (gives a consistent reset state, and shorter, more efficient trajectories correlate with quality in robomimic and Belkhale);
  - an acceptance check: flag or reject flights where the pilot deviated from the guide, analogous to Gandhi's 5% threshold.
- Risk: if the pilot simply follows the overlay, the "demos" are a distillation of the rule. That is fine and desirable for consistency, but the learned policy can then at most match the rule's decisions. Its added value is in timing, magnitude, and robustness to perception noise. Make sure the overlay is visible only to the pilot and never appears in recorded camera frames.
- Keep some transition diversity (varied start offsets, lateral positions, speeds) so the policy sees off-centre recovery states (Belkhale's σs sweet spot).

### Gaps
- I found no study of on-screen decision guides for drone or vehicle teleop specifically, and none on discrete-key interfaces apart from Gandhi's mention that their method generalises to "discrete keyboard control" in simulation.
- I found no quantitative data from Residual Copilot on consistency metrics for the demos themselves. PATO (policy-assisted teleop) results were not retrieved.

## Q4: Post-hoc filtering of demos (by consistency, heuristics or success) and its measured effects

### Takeaway
Post-hoc curation reliably helps on mixed-quality data, typically by 5–40 points absolute, often while discarding 15–67% of the demos. The methods differ:
- Consistency or mutual-information scores (DemInf, compatibility) need no rollouts, but can favour the easy-to-predict mode over the *better* one.
- Rollout-based methods (Demo-SCORE, CUPID) target what actually causes success, but need a trained policy and evaluation rollouts.

### Cited Findings
- **DemInf (Hejna et al., RSS 2025).** Each demo is scored by its contribution to the mutual information between states and actions, I(S;A), using k-NN estimators on VAE latents. Non-parametric estimators were "more stable with datasets of 50-300 demonstrations". DemInf matched human-annotated quality labels better than baselines, gave a 5–10% improvement on robomimic, and gave over 10% on Can MH. On a real Franka task, training on all data was slightly better than DemInf filtering. Limitation: it can prefer "predictable pauses that don't advance the task". — [DemInf](https://arxiv.org/html/2502.08623v2)
- **Compatibility filtering (Gandhi).** Compatibility uses likelihood under the base policy (−MSE) and novelty (ensemble std). A pair is incompatible if it has low likelihood in a familiar state. Filtering improved every operator: Square Nut operator 1 went 54.3 → 61.0 and operator 4 went 27.3 → 37.3. Incompatible operators "provide more unlikely actions for familiar … states". — [Gandhi et al.](https://arxiv.org/abs/2210.08073)
- **Demo-SCORE (Chen, Lessing, Liu & Finn, RSS 2025).** A policy is trained on all demos, then a classifier trained on its successful vs failed rollouts is used to drop demos resembling failures.
  - Sim, averaged over mixtures: peg insertion 58.3 → 90.8 and square peg 79.9 → 94.4. This beats Auto-IL (79.9 / 88.2) and training-loss filtering (71.3 / 79.2).
  - Filtered 16–67% of demos.
  - Real ALOHA: +15–40 points absolute, about +30 on average.
  - It catches unreliable *strategies* that are "difficult for human demonstrators or annotators to recognize".
  - Caveats: it can reduce state coverage, needs some initial successes, and assumes rollouts represent the demo distribution (which breaks under mode collapse).
  — [Demo-SCORE](https://arxiv.org/html/2503.03707v1)
- **CUPID (Agia et al., CoRL 2025).** Influence functions estimate each demo's effect on closed-loop return from rollouts (100 in sim, 25 on hardware). Rankings stabilise after about 25–100 rollouts.
  - Real Franka:
    - Figure-8 (mixed quality): +38% average;
    - TuckBox (strategy imbalance, 2:1 sliding vs pick-and-place): 0% → 84–88%;
    - Bookshelf (spurious correlation): 44% → 84%.
  - robomimic: matched or beat DemInf. Lift MH needed only about 15% of its data.
  — [CUPID](https://arxiv.org/html/2506.19121v2)
- Critical contrast from CUPID: on TuckBox and Bookshelf, DemInf and quality-style scores *kept the brittle majority/low-variance strategy*, because they treat the higher-variance minority strategy as low quality. "Human-perceived quality doesn't reliably predict policy success." Consistency-based filtering picks the *most common or predictable* mode, not necessarily the best one. — [CUPID](https://arxiv.org/html/2506.19121v2)
- Heuristic proxies: trajectory length or horizon correlates with operator quality (robomimic; Belkhale: Square horizon 150 → 350 steps from PH to Worse). — [robomimic](https://arxiv.org/html/2108.03298v2); [Belkhale et al.](https://ar5iv.labs.arxiv.org/html/2306.02437)
- MI-based scoring measures how the robot moved, not what it achieved. This caveat is stated by the democlean package, a follow-on implementation of DemInf. — [democlean on PyPI](https://pypi.org/project/democlean/0.1.2/)

### Inferences
- For the existing 91 demos there are three cheap options before re-flying:
  1. **Relabel.** Pass side is a discrete, rule-checkable decision, so compute the rule-implied side from pole_features and either drop frames or segments that disagree or relabel them. This is consistency filtering with a known-correct target, so it avoids CUPID's "majority mode" failure.
  2. **Compatibility-style score.** Train an ensemble and flag confident-but-disagreeing frames.
  3. **Rollout-based methods (Demo-SCORE, CUPID).** These need policy rollouts. Under the project's real-data-only training constraint, rollouts used for *scoring* could come from sim evaluation without the sim data being used as training data. Whether that is acceptable is a project-policy judgement, and sim-to-real mismatch could bias the scores.
- Expect filtering 91 demos to leave perhaps 30–60. The literature suggests that can still help (CUPID under 33%, Demo-SCORE dropping up to 67%), but with this little data, coverage loss is a real risk. That argues for re-collection over aggressive filtering.
- Gandhi's result that naive+filtered ≈ naive (9.6 → 9.7), while informed collection → 15.7, supports the planned re-fly over filtering alone.

### Gaps
- Most quantitative curation results are on manipulation (robomimic, ALOHA, Franka). I found none on navigation or drone teleop datasets.
- I found no study specifically on relabelling demos to a known rule, versus filtering them, in imitation learning.
- I did not read CUPID's remaining text past about 100k characters, and its per-task robomimic numbers are only in figures.

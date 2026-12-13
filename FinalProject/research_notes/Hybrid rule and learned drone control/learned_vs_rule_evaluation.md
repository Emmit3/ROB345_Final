# Learned vs Rule-Based / Classical Controllers: Head-to-Head Evidence and Fair Evaluation Protocols

Context: Crazyflie coloured-pole slalom. Three candidates: rule-only (colour mask + odometry heuristic), learned-only (flow-matching imitation trained on real data), and learned + rule safety guard. Evaluation in a calibrated MuJoCo sim (evaluation only, no training) plus about 10 real flights per candidate.

## Head-to-head results: where learned won, where simple rules or classical methods won, and why

### Takeaway
Learned policies win when the classical pipeline's assumptions break: perception latency and noise at high speed (Loquercio 2021), unmodeled dynamics and observation noise (Swift, Song 2023). Simple rule-based planners win when the learned model is trained on a proxy objective that is not closed-loop success. nuPlan's PDM-Closed beat every purely learned planner by a wide margin. The best results usually come from hybrids: a rule-based or classical core with learned parts, or a learned core with classical state estimation and scaffolding.

### Cited Findings
**Loquercio et al. 2021, "Learning High-Speed Flight in the Wild" (Science Robotics)**
- The learned policy maps stereo depth, velocity, attitude and goal to trajectories. It was trained entirely in simulation by imitating a privileged sampling-based expert (about 850 randomized environments, about 90K samples) and deployed zero-shot on hardware with a RealSense D435/T265 — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- Simulated forest, 10 random forests per speed: all baselines (FastPlanner, Reactive, Blind) succeed at 3 m/s and none completes a run at 10 m/s. The learned policy gets 100% up to 5 m/s and 60% at 10 m/s — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- Narrow gap: Blind and Reactive consistently fail. FastPlanner reaches at most 50% at 5 m/s and fails at 7 m/s. The learned policy gets 100% up to 5 m/s and 8/10 at 7 m/s. In the disaster zone, Reactive reaches 90% at 5 m/s and fails 8/10 at 10 m/s, while FastPlanner is below 100% even at 3 m/s — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- The authors claim up to a 10x lower failure rate at high speed. The learned policy averages 70% success at 10 m/s across simulated environments — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- Real world: 56 experiments in total. No crashes at 3–5 m/s in natural environments, 8/10 at 7 m/s and 60% at 10 m/s. A commercial Skydio R1 failed 3/3 narrow-gap trials at about 2.7 m/s — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- Latency: FastPlanner 65.2 ms (49.2 ms of it mapping), Reactive 19.1 ms. The learned policy was about 25x faster than FastPlanner on a desktop GPU, and 41.6 ms onboard a Jetson TX2 — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- Why the classical baselines failed:
  - FastPlanner needs 2–3 observations before an obstacle enters the map, and noisy depth defeats it from 5 m/s. It also commands stops that cause crashes.
  - Reactive picks from a small fixed set of motion primitives and is sensitive to depth noise and state-estimation errors.
  - Both react only when very close to obstacles.
  - The abstract frames the general problem as sequential modules causing "increased processing latency and a compounding of errors" — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113); [arXiv abstract](https://arxiv.org/abs/2110.05113)
- Note: at low speed (3 m/s) the classical baselines matched the learned policy in the forest. The learned advantage appears only near the performance envelope — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)

**Song et al. 2023, "Reaching the Limit in Autonomous Racing: Optimal Control vs Reinforcement Learning" (Science Robotics)**
- An RL neural controller outperformed optimal-control methods, with peak acceleration above 12 g and peak speed of 108 km/h — [arXiv 2310.10943](https://arxiv.org/abs/2310.10943)
- The authors' explanation: RL's advantage is "not that it optimizes its objective better" but that it "optimizes a better objective". Optimal control splits the problem into planning and control through an intermediate trajectory, which limits the behaviours it can express and degrades under unmodeled effects. RL optimizes the task-level objective directly, with domain randomization — [arXiv 2310.10943](https://arxiv.org/abs/2310.10943)

**Kaufmann et al. 2023, Swift (Nature)**
- Swift won 15 of 25 races: 5/9 vs Vanover, 4/7 vs Bitmatta, 6/9 vs Schaepper. It set the fastest race time, about 0.5 s ahead of the best human. Of its 10 losses, 40% were collisions with the opponent, 40% gate collisions and 20% slower flight — [PMC 10468397](https://pmc.ncbi.nlm.nih.gov/articles/10468397)
- Swift is a hybrid. A classical VIO plus a Kalman filter fuse CNN gate-corner detections, and a small MLP policy trained with PPO outputs thrust and body rates. The simulator was fine-tuned with residual models fitted from only about 50 s of real flight (Gaussian-process observation noise, k-NN dynamics residuals) — [PMC 10468397](https://pmc.ncbi.nlm.nih.gov/articles/10468397)
- Against the classical baseline (a time-optimal trajectory tracked by MPC): in idealized simulation the time-optimal baseline had the lowest lap time. Under dynamics or observation shift, the time-optimal, zero-shot and domain-randomization baselines could not finish one lap, while Swift completed every setting — [PMC 10468397](https://pmc.ncbi.nlm.nih.gov/articles/10468397)
- Stated limitations: Swift cannot recover from crashes and assumes the track looks as it did in training, so lighting or appearance changes can break it. It flew a single track — [PMC 10468397](https://pmc.ncbi.nlm.nih.gov/articles/10468397); [The Register](https://www.theregister.com/2023/08/31/ai_drone_racing/)

**Dauner et al. 2023, "Parting with Misconceptions about Learning-based Vehicle Motion Planning" (CoRL; nuPlan)**
- Val14 closed-loop scores (CLS-R / CLS-NR / open-loop OLS):

  | Planner | Type | CLS-R | CLS-NR | OLS |
  |---|---|---|---|---|
  | Urban Driver | learned | 50 | 53 | 82 |
  | GC-PGP | learned | 55 | 59 | 83 |
  | PlanCNN | learned | 72 | 73 | 64 |
  | IDM | rule-based | 77 | 76 | 38 |
  | PDM-Closed | rule-based (centerline + IDM proposals, scored by forecasting) | 92 | 93 | 42 |

  — [arXiv HTML 2306.07962](https://arxiv.org/html/2306.07962)
- Even plain IDM (77 CLS-R) beat every learned planner. Learned planners score high on open-loop imitation (OLS 82–86) but low in closed loop. Their errors accumulate in closed loop: PDM-Open has OLS 86 and drifts off the drivable area. Open-loop metrics are therefore a poor proxy for closed-loop performance — [arXiv HTML 2306.07962](https://arxiv.org/html/2306.07962)
- PDM-Hybrid adds learned offsets to the PDM-Closed waypoints only beyond a 2 s correction horizon. That keeps the rule-based core in control (CLS 92/93) while raising OLS to 84. With the correction horizon at 0 s, i.e. learned corrections applied immediately, CLS-R collapses to 58. PDM-Hybrid won the 2023 nuPlan challenge with a score of 90 vs 87 for the runner-up — [arXiv HTML 2306.07962](https://arxiv.org/html/2306.07962)

**PULP-Dronet family (learned CNN navigation on nano-drones; Crazyflie-class)**
- In a corridor with a 180-degree turn, Tiny-PULP-Dronet v3 reached 100% success where the original PULP-Dronet "consistently fails" despite 168x more parameters. Against a dynamic obstacle at 1.5 m/s, success was 80% for v3 and 40% for Tiny — [arXiv 2407.12675](https://arxiv.org/pdf/2407.12675)
- Fusing PULP-Dronet with a ToF ranging sensor (a geometric/local signal) lifted success to 100% in corridors where v2 alone "never succeeds", colliding in every trial — [arXiv 2403.11661](https://arxiv.org/pdf/2403.11661)

### Inferences
- The pattern across these papers: classical/rule methods match or beat learned ones inside their design envelope (low speed, clean perception, idealized models). Learned methods win when the envelope is stressed (latency, noise, unmodeled dynamics). Purely learned imitators lose badly in closed loop when trained on an open-loop proxy (nuPlan). A flow-matching imitation policy trained on demonstrations is exactly an open-loop-trained imitator, so compounding error is the expected failure mode.
- For a slow Crazyflie slalom with distinctive coloured poles, the rule-based condition (colour segmentation) is close to its design envelope. A strong showing by rule-only would be consistent with the literature, not an anomaly.
- The hybrids that work best (PDM-Hybrid, Swift, PULP-Dronet + ToF) all let a geometric/classical component veto or correct the learned component where errors are costly. That supports "learned + rule safety guard" as a principled design. nuPlan also warns that how authority is split between the parts matters: correction horizon 0 s vs 2 s gave CLS-R 58 vs 92.

### Gaps
- I did not retrieve the original DroNet (Loquercio et al. 2018) baseline numbers. The full Song et al. 2023 numbers (lap times vs MPC) were not retrieved either; only abstract-level claims are cited.
- I found no paper that runs a direct head-to-head on a nano-drone between a hand-coded colour/geometry heuristic and a learned imitation policy for slalom.

## Strong-baseline culture in robot learning

### Takeaway
Several influential papers show that simple non-parametric or rule-based baselines match or beat end-to-end learned policies in low-data regimes. A learned controller should therefore be compared against a well-tuned simple baseline, not a strawman.

### Cited Findings
- VINN (Pari et al. 2021), real-robot door opening, 30 trials, 71 demonstrations:

  | Method | Door opened |
  |---|---|
  | End-to-end behaviour cloning (BC) | 0% |
  | BC on learned representations | 53.3% |
  | ImageNet features + nearest-neighbour | 0% |
  | VINN (self-supervised features + nearest-neighbour regression) | 80% |

  — [ar5iv 2112.01511](https://ar5iv.labs.arxiv.org/html/2112.01511)
- VINN claims "Nearest Neighbor methods are either competitive or better performing in low data settings", with significant gains below 20 demos. End-to-end BC can win with large datasets — [ar5iv 2112.01511](https://ar5iv.labs.arxiv.org/html/2112.01511)
- Under visual perturbation (handle and signs covered), BC-rep fell from 90% to 10% while VINN fell from 80% to 70% (10 trials each). Note that the paper's tables are internally inconsistent: BC-rep baseline 53.3% vs 90% — [ar5iv 2112.01511](https://ar5iv.labs.arxiv.org/html/2112.01511)
- nuPlan: the authors conclude that simple centerline-based rule priors are a strong baseline and that learned planners "overcomplicate" the problem — [arXiv 2306.07962](https://arxiv.org/abs/2306.07962)
- STEP (Snyder et al.) reports policy comparisons with near-equal success rates (0.59 vs 0.68, 0.68 vs 0.76) where no test could reach a decision. The authors estimate about 500 trials would be needed. So small real-robot studies often cannot separate a new policy from its baseline — [arXiv HTML 2503.10966](https://arxiv.org/html/2503.10966)

### Inferences
- The rule-only candidate should get honest tuning effort: thresholds tuned on separate calibration flights, not on the test layouts. Otherwise the comparison overstates the learned policy.
- A cheap extra baseline would be nearest-neighbour lookup over the real demonstration features (pole_features.npy). It would show whether flow matching adds value over a non-parametric policy fit to the same data.

### Gaps
- I did not retrieve a specific paper titled along the lines of "rule-based baselines are underrated" in robotics. The nuPlan paper is the strongest documented instance.

## Evaluation protocol for small-sample closed-loop comparisons

### Takeaway
Best practice (TRI / Kress-Gazit et al. 2024; Snyder et al. STEP):
- Pre-register an unambiguous success definition and sub-goal rubric.
- Match and report initial conditions.
- Run policies blind and interleaved (A/B) in the same session.
- Report raw counts with intervals or sequential tests rather than bare percentages.
- Describe failure modes.

With n of about 10 per arm, only large gaps (roughly 100% vs 50%) are statistically detectable. Sim should carry the large-n statistical load, and real flights should confirm.

### Cited Findings
**Kress-Gazit et al. 2024, "Robot Learning as an Empirical Science: Best Practices for Policy Evaluation" (TRI)**
- Their headline finding: papers often omit the number of runs, the initial conditions and the success criteria. Report these explicitly, use several metrics, apply statistical analysis and describe failure modes — [arXiv 2409.09491](https://arxiv.org/abs/2409.09491)
- Success criteria: write a "clear, detailed, and unambiguous definition of success" before evaluating. Have the designer write the criteria and a different person run the evaluations — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Initial conditions: match them across policies using image overlays or scene markings, and run all policies in the same session. State whether they are in- or out-of-distribution. Re-running fixed initial conditions catches drift: one policy went from 65% to 0/8 after a lab reorganization — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Blind A/B: interleave rollouts of the policies within a session so the evaluator does not know which policy is running. Use the same evaluator for all policies — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Rubrics: binary sub-goal checklists reveal partial competence. A policy with 17% overall success completed the first two sub-goals in every run — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Automated metrics: Signal Temporal Logic specifications give a pass/fail result and a robustness margin, i.e. how close a run came to passing or failing (RTAMT library). SPARC measures smoothness — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Statistics: report counts, not just percentages; 15/18 vs 11/17 is not conclusive. They show a Bayesian analysis with a uniform prior that reports P(policy A better than B) — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Minimum reporting checklist:
  - success and sub-goal definitions
  - number of evaluations per condition
  - timing (A/B or single session, or spread across days)
  - initial conditions and their relation to the training initial conditions

  Release evaluation rollouts too — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)

**Snyder et al. 2025, STEP (Sequential Testing for Efficient Policy Comparison; TRI and Princeton)**
- How it works: a sequential test on paired Bernoulli outcomes. Decision regions are precomputed by a linear program, Type-I error is controlled at a chosen α, and the risk budget is spent uniformly (α/Nmax per step). The test can conclude "better" or "not better" — [arXiv HTML 2503.10966](https://arxiv.org/html/2503.10966)
- Trials needed in practice:
  - 0.28 vs 0.80 success: decided in 8–13 trials
  - 0.56 vs 0.92: decided in 19–23 trials
  - 0.084 vs 0.386 at α=0.01: decided in 36 trials
  - 0.59 vs 0.68: undecided

  STEP needs up to 32% fewer trials than other sequential tests — [arXiv HTML 2503.10966](https://arxiv.org/html/2503.10966); [arXiv abstract](https://arxiv.org/abs/2503.10966)
- Re-running Barnard's batch test as data arrive inflates Type-I error (p-hacking). Under STEP, adding trials is valid because α and Nmax are pre-specified — [arXiv HTML 2503.10966](https://arxiv.org/html/2503.10966)
- Caveats:
  - "Non-significance is not acceptance" of equality.
  - It assumes i.i.d. initial conditions.
  - It handles binary outcomes only.
  - Interleaving and order effects are not analysed.
  - The authors warn against Goodhart's-law gaming of significance.

  — [arXiv HTML 2503.10966](https://arxiv.org/html/2503.10966)

**Sim-to-real correlation and held-out tests**
- nuPlan shows that a cheap proxy metric (open-loop imitation error) can be anti-correlated with the real target (closed-loop success). Any proxy, including a sim, needs a correlation check against the real outcome — [arXiv HTML 2306.07962](https://arxiv.org/html/2306.07962)
- Swift: the classical time-optimal MPC baseline was best in idealized sim but failed under modelled real-world noise and dynamics shift. A ranking in an idealized sim can flip once realistic noise models are added — [PMC 10468397](https://pmc.ncbi.nlm.nih.gov/articles/10468397)
- Loquercio 2021 used out-of-distribution test environments (forest, narrow gap, disaster zone, urban) and reported per-environment, per-speed success with about 10 trials each. That is a model for stress-axis reporting — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)

### Inferences (my own calculations; not taken from the sources)
- Exact binomial 95% confidence intervals at n=10:

  | Successes | Clopper-Pearson | Wilson |
  |---|---|---|
  | 10/10 | about [0.69, 1.00] | about [0.72, 1.00] |
  | 9/10 | about [0.55, 1.00] | about [0.60, 0.98] |
  | 5/10 | about [0.19, 0.81] | about [0.24, 0.76] |

  Ten real flights per candidate therefore give intervals 30–60 points wide.
- Fisher exact test, one-sided:
  - 10/10 vs 5/10: p ≈ 0.016 (two-sided about 0.03), significant.
  - 9/10 vs 5/10: p ≈ 0.07, not significant.

  Real flights can resolve only large gaps. Be prepared to report "inconclusive" for close candidates (cf. STEP's 0.59 vs 0.68 example).
- Recommended protocol for this project:
  1. **Pre-register.** Before flying, write down the success definition (e.g., passes all N poles on the correct side, no contact, lands or holds within X), the sub-goal rubric (poles passed, min clearance, guard interventions), α, and Nmax.
  2. **Run the sim with large n.** Use many randomized pole layouts, including held-out layouts and perception-failure injections (colour dropout, lighting, false blobs), and compute intervals per candidate. Sim is evaluation only, consistent with the project's constraint.
  3. **Fly real flights interleaved by block.** Randomize the order of candidates within each block (e.g., A-B-C, C-A-B, ...) on identical marked start poses and the same layouts. This spreads battery, lighting and drift effects evenly. If possible the evaluator should be blind to which candidate is running.
  4. **Check sim-to-real agreement.** Run the same layouts in sim and real and compare per-layout outcomes and the candidate ranking. If rankings disagree, treat the sim as uncalibrated for that failure mode.
  5. **Report** raw counts with Wilson or Clopper-Pearson intervals, a paired or Fisher/Barnard test (or STEP if stopping early), and a failure-mode taxonomy.

### Gaps
- No source here gives formal guidance on the required level of sim-to-real correlation, e.g. a Spearman-ρ threshold, for using sim as a proxy. That threshold has to be set and justified by the project.
- The STEP paper does not analyse the effect of interleaving or trial order.

## Decision criteria beyond success rate

### Takeaway
The literature weighs success rate alongside:
- failure mode and severity
- partial progress (sub-goals, robustness margins)
- smoothness
- latency and compute
- robustness to perception or model shift
- recoverability

Interpretability and maintainability favour rule-based and hybrid designs, though these are rarely quantified.

### Cited Findings
- TRI recommends reporting failure modes by category with frequencies and videos. Two policies with similar success rates failed in different ways, one at grasping and one at placement — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- STL robustness gives a signed margin for how close a run came to passing or failing. SPARC smoothness ranged from -2.72 to -11.13 among successful runs — [arXiv HTML 2409.09491](https://arxiv.org/html/2409.09491)
- Swift's losses were split 40% opponent collisions, 40% gate collisions and 20% slower flight. It cannot recover after a crash, unlike humans, and it is brittle to appearance and lighting changes. These are robustness and recoverability criteria separate from win rate — [PMC 10468397](https://pmc.ncbi.nlm.nih.gov/articles/10468397)
- Loquercio 2021 reports latency (65.2 vs 19.1 vs 41.6 ms onboard) and degradation modes as decision factors alongside success — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- VINN's perturbation table (BC-rep fell from 90% to 10%, VINN from 80% to 70%) shows that robustness under visual perturbation can reverse a nominal ranking — [ar5iv 2112.01511](https://ar5iv.labs.arxiv.org/html/2112.01511)
- nuPlan: runtime (PDM-Closed 91 ms vs Urban Driver 64 ms) and closed-loop safety are reported side by side. The hybrid keeps the interpretable rule core in control of the executed horizon — [arXiv HTML 2306.07962](https://arxiv.org/html/2306.07962)
- PULP-Dronet + ToF: a simple geometric sensor or guard rescued a learned nano-drone policy from failing every trial. That is evidence for robustness through redundancy — [arXiv 2403.11661](https://arxiv.org/pdf/2403.11661)

### Inferences
- Suggested decision matrix for this project:
  - success rate with confidence interval
  - severity-weighted failures (crash > pole contact > wrong side > timeout)
  - minimum pole clearance
  - number of guard interventions (for the hybrid; a high count means the learned part is doing little)
  - robustness under injected colour-mask failures in sim
  - latency on the Crazyflie pipeline
  - tuning and maintenance effort (number of hand-set thresholds vs retraining needs)
- If the hybrid ties rule-only on success, the tie-breakers should be smoothness, clearance and behaviour under perception failure. If the guard fires on most flights, the honest conclusion is that the rules are doing the work.

### Gaps
- I found no source that quantifies interpretability or maintenance cost for learned vs rule-based drone controllers. These remain qualitative arguments.

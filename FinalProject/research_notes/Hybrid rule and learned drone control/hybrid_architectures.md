# Hybrid Rule-Based + Learned Controllers at Run Time (for a vision-based nano-drone weaving through coloured poles)

Context used for fit judgements: Crazyflie 2.1, a single analog FPV camera, 20 Hz vx/vy commands, HSV pole mask giving a 16-strip coverage/closeness profile, a hand-written dodge rule, and a flow-matching IL policy trained on about 91 real keyboard demos. Constraint: train on real data only, use sim only for evaluation.

Verification level: entries marked "(full text)" were checked against the paper's HTML or ar5iv text. Entries marked "(abstract/snippet)" come only from an abstract page or a search snippet.

## 1. Residual policy learning (a learned correction on top of a hand-designed controller)

### Takeaway
Residual learning reliably beats both the hand-designed base controller and learning from scratch, often by a large margin and with about 10x fewer samples. However, the canonical results (Johannink 2019, Silver 2018, ResiP 2024) all train the residual with **RL**, which needs online interaction in sim or on the real robot. There is little evidence for residuals trained purely from offline demos on top of a *rule-based* base. Drone residual work so far targets low-level control and dynamics, not vision-based obstacle weaving.

### Cited Findings
- **Johannink et al. 2019 (ICRA), "Residual RL for Robot Control"** (full text): the final action is the hand-designed feedback controller output plus an RL residual. Real-robot block insertion with blocks randomly tilted ±20°, **20 trials**: hand-engineered controller **2/20**, residual RL **15/20**. The corrective behaviour emerged after about **8,000 samples (~3 h) of real-world RL training**. Residual RL initialised from a sim-trained policy solved the task in <1,000 timesteps (3 seeds). In sim (10 seeds), the base controller's return dropped as block rotation or control bias grew, while residual RL held steady. Residual RL beat RL-alone in final performance and sample count, but the paper gives no numbers for that comparison. Success was judged manually. — [arXiv 1812.03201 / ar5iv](https://ar5iv.labs.arxiv.org/html/1812.03201)
- **Silver et al. 2018, "Residual Policy Learning"** (full text, figure-read values are approximate): 6 MuJoCo manipulation tasks (sim only), **5 seeds each**. Approximate base→RPL success: Push ~0.5→1.0; PickAndPlace ~0.5→~1.0 with "roughly 10x fewer training samples" than DDPG+HER; NoisyHook ~0.15→~0.8, where learning from scratch fails; ComplexHook ~0.55→just under 0.8, where scratch also fails. Caveats: performance often *drops early* in training because the critic is poorly matched to the initial actor. The exploration benefit depends on the base policy succeeding "with nontrivial frequency". The paper does not test behaviour-cloned base policies. — [arXiv 1812.06298 / ar5iv](https://ar5iv.labs.arxiv.org/html/1812.06298)
- **Residual RL from Demonstrations (2021)**: replaces the hand-engineered base with a BC policy learned from demos, then trains a residual from images with RL. The authors list fully offline residual learning as future work. — [arXiv 2106.08050](https://ar5iv.labs.arxiv.org/html/2106.08050) (snippet)
- **Ankile et al. 2024, "From Imitation to Refinement" (ResiP)**: a diffusion-BC insertion policy's success **plateaus at ~80% even with 100,000 demos**. An RL residual on top fixes the imprecision, but residual training relies heavily on **simulation**. — [arXiv 2407.16677](https://arxiv.org/html/2407.16677v4) (snippet)
- **Compliant Residual DAgger (2025)**: a residual trained by imitation (DAgger-style corrections) on a real robot rather than by RL. The authors note that both RL and IL residuals "require a large number of samples". — [arXiv 2506.16685](https://arxiv.org/pdf/2506.16685v5) (snippet)
- **Drones, residual policy**: ProxFly (Zhang, Zhang, Mueller) puts an RL residual module on top of a cascaded "basic controller" for close-proximity quadcopter flight and evaluates it in real flight against the basic and a model-based controller. I could not retrieve its numbers. — [arXiv 2409.13193](https://arxiv.org/html/2409.13193v2) (snippet)
- **Drones, residual dynamics**: Ren, Zhu, Xing, Scaramuzza (RSS 2026) learn a residual *dynamics model* online in real flight. Peak speed rose from 1.9 to 7.3 m/s in ~100 s of flight, and mission time dropped 42% after 2 min of real-world training. This is low-level agile control, not obstacle avoidance. — [arXiv 2602.10111](https://arxiv.org/pdf/2602.10111) (snippet)
- **nuPlan PDM-Hybrid** (a residual-style hybrid in driving): a learned MLP (PDM-Offset) predicts offsets to the rule-based PDM-Closed waypoints, **applied only beyond a 2 s horizon**. The short-term actions that determine closed-loop behaviour stay rule-based. See Section 3 for the numbers. — [Dauner et al. 2023](https://arxiv.org/html/2306.07962v2) (full text)

### Inferences
- For this project the closest real-data-only analogue is **supervised residual BC**: compute the rule's command for each demo frame, then train the flow-matching model to predict `a_human − a_rule`. At run time, output `a_rule + residual`. This needs no RL and no sim training, and it reuses the existing ~91 demos. Its benefit is unverified in the literature for this kind of setup.
- Silver's caveat carries over: a residual helps most when the base already succeeds sometimes. The hand dodge rule probably qualifies.
- The PDM-Hybrid pattern suggests a further design: keep the *immediate* safety-relevant command rule-dominated and let the learned part shape the longer-horizon or style aspects, such as the weaving line and smoothness.
- RL residual methods (Johannink, ProxFly, ResiP) would need real-flight RL episodes to respect the real-data-only rule. ResiP and BCF-style methods are sim-trained, so they are excluded as-is.

### Gaps
- No paper found that trains a residual *only from offline demos* on top of a *rule-based* base controller and evaluates it on a real robot.
- No residual-policy paper found for vision-based obstacle avoidance on nano-drones.
- ProxFly quantitative results were not retrieved.

## 2. Safety filters, shields and CBFs over learned policies (vision/drone, perception-derived constraints)

### Takeaway
Safety filters are a mature, unified framework (Hsu, Hu, Fisac 2023): a monitor checks the nominal (learned) command and an intervention minimally modifies it. Vision-based drone instances exist, both CBF-based (ViSafe, a CMU outdoor CBF quadrotor) and a safety-shielded RL policy projected onto a safe set. The main practical risks are filter-induced chattering when the policy is unaware of the filter, and model or perception error making "provable" filters unsafe on hardware. I found no paper filtering an *IL* policy on a nano-drone.

### Cited Findings
- **Hsu, Hu, Fisac, "The Safety Filter: A Unified View"** (Annual Review of Control, Robotics, and Autonomous Systems): gives a unified framework and taxonomy of safety filters and a "Universal Safety Filter Theorem" for provably correct filters. — [arXiv 2309.05837](https://arxiv.org/abs/2309.05837v1) (abstract)
- A minimally restrictive filter passes nominal commands through in the interior of the safe set and invokes a safety controller only at the boundary. — [Physical AI survey, arXiv 2610.21171](https://arxiv.org/pdf/2610.21171) (snippet, secondary)
- **Chattering**: if the task policy is unaware of the filter, it "may repeatedly attempt unsafe actions that keep triggering filter overrides, resulting in suboptimal oscillations or chattering". The authors conclude that the policy must be made filter-aware. A least-restrictive, complete filter lets a filter-unaware agent reach the same asymptotic performance. — [IASEAI paper](https://ojs.aaai.org/index.php/IASEAI/article/download/43046/50606/47151) (snippet)
- **ViSafe (2025)**: vision-only collision avoidance for small aircraft using "perceptual input-focused control barrier functions" to enforce safety thresholds at run time. Real tests reached closure rates of up to 144 km/h. This is a CBF on perception outputs, not a filter on a learned policy. — [arXiv 2505.03694](https://arxiv.org/html/2505.03694v2) (snippet)
- **Safety-shielded RL for high-speed vision-based flight in clutter (2026)**: a learned navigation policy whose outputs a real-time safety filter projects onto a provably safe set at deployment. The policy is RL and sim-trained, with real-world experiments validating sim-to-real. — [arXiv 2602.08653](https://arxiv.org/html/2602.08653v1) (snippet)
- **Neural CBF (PNCBF) on quadrotor hardware**: filters an unsafe nominal drone policy. The authors warn that "model errors may cause the learned safety filter to be unsafe on the real system". — [arXiv 2310.15478](https://arxiv.org/pdf/2310.15478) (snippet)
- **CMU, "Provably safe in the wild"**: exponential CBFs on a vision-based quadrotor with onboard compute and visual state estimation, tested outdoors. A 2024 perceptive-CBF safety filter for teleoperated MAVs also ran in real time on onboard sensing. — [CMU RI](https://ri.cmu.edu/publications/provably-safe-in-the-wild-testing-control-barrier-functions-on-a-vision-based-quadrotor-in-an-outdoor-environment); [arXiv 2403.04331](https://arxiv.org/html/2403.04331v1) (snippet)

### Inferences
- A cheap perception-derived "shield" fits this setup well. Treat the 16-strip profile as the constraint source: a strip is "occupied-close" if coverage exceeds a threshold and base height (closeness) exceeds a threshold. If the learned command's lateral or forward component would move toward the occupied central strips, clip it, i.e. a discrete analogue of a CBF on lateral velocity. Override only when a close pole blocks the centre; otherwise pass the IL output through (least-restrictive).
- Because the IL policy is filter-unaware, expect the chattering documented above. Mitigations: hysteresis on thresholds, a minimum dwell time, and smooth blending instead of hard replacement (see Section 4).
- Formal CBF guarantees need a dynamics model and a metric distance. HSV base height is only a proxy for distance on an analog camera with noise and dropouts, so any "guarantee" is only as good as the colour mask.

### Gaps
- No paper found that applies a safety filter or shield to an *imitation-learned* policy on a nano-drone or Crazyflie.
- Quantitative closed-loop numbers (collision rate with vs without filter) for the drone filter papers were not retrieved, only qualitative claims.

## 3. Switching and arbitration between learned and rule-based controllers (uncertainty-gated, ensembles, fallback; nano-drones; driving)

### Takeaway
The strongest quantitative evidence that hybrids beat learned-only comes from (a) nuPlan, where the rule-based PDM-Closed scores 92–93 closed-loop vs 50–73 for learned planners and the hybrid keeps those scores while also reaching 84 open-loop, and (b) the Crazyflie PULP-Dronet + ToF fusion (15/15 fused vs 0% for vision-only with obstacles; n=5 per scenario). Uncertainty-gated fusion (Bayesian Controller Fusion) beats both its components, but its policies are sim-trained.

### Cited Findings
- **Dauner et al. 2023, "Parting with Misconceptions about Learning-based Vehicle Motion Planning"** (CoRL; full text). Val14 benchmark:

  | Method | CLS-R | CLS-NR | OLS | Runtime |
  |---|---|---|---|---|
  | Urban Driver (learned) | 50 | 53 | 82 | 64 ms |
  | GC-PGP (learned) | 55 | 59 | 83 | 100 ms |
  | PlanCNN (learned) | 72 | 73 | 64 | 43 ms |
  | IDM (rule) | 77 | 76 | 38 | 27 ms |
  | PDM-Open (learned MLP, centerline input) | 54 | 50 | 86 | 7 ms |
  | **PDM-Closed (rule)** | **92** | **93** | 42 | 91 ms |
  | **PDM-Hybrid** | **92** | **93** | **84** | 96 ms |

  PDM-Closed generates 15 IDM proposals (5 target speeds × 3 lateral offsets) along a graph-searched centerline. It forecasts other agents at constant velocity, simulates and scores each proposal, picks the best, and emergency-brakes if a collision is predicted within 2 s. In the 2023 nuPlan challenge, PDM-Hybrid* ranked **1st of 25 teams** with score 90 (CLS-R 93, CLS-NR 93, OLS 83). Runners-up were hoplan (87) and pegasus_multi_path (85); Urban Driver scored 75. The authors find that open-loop ego-forecasting and closed-loop planning are "misaligned" and that simple rule-based priors are valuable. — [arXiv 2306.07962](https://arxiv.org/html/2306.07962v2)
- **Lamberti et al. 2024, PULP-Dronet + ToF fusion on a Crazyflie 2.1** (full text). Hardware: AI-deck (GAP8, grey QVGA camera) and a VL53L5CX 8×8 ToF (15 Hz, 0.2–4 m). The CNN runs at 19 FPS and outputs a steering angle and a collision probability. The ToF map is Gaussian-smoothed, and the column of the farthest pixel gives a left/right/none turn cue. **Arbitration is a lookup table** over (discretised CNN steering, ToF free-direction column) giving a yaw-rate command and an agreement flag. Forward speed is **zeroed when the two disagree on direction**, otherwise stepped by the distance from the central ToF pixels. Test: office corridor, 3 scenarios, **5 flights per scenario per pipeline (45 total, 15 fused)**:
  - Vision-only: 0% with obstacles; it collides every time.
  - ToF-only: avoids obstacles but completes 0% of turns because it lacks semantic cues.
  - Fused: 100% (15/15).

  The authors used pre-trained PULP-Dronet weights with no new training. — [arXiv 2403.11661](https://arxiv.org/html/2403.11661v1)
- **PULP-Dronet v3 / Tiny-PULP-Dronet v3** (learned-only, nano-drone): 100% dynamic-obstacle avoidance up to 1 m/s. At 1.5 m/s this fell to 80% (v3) and 40% (tiny). The tiny model completed a whole corridor 60% of the time at 0.5 and 1 m/s. This is the learned-only baseline against which fusion helps. — [arXiv 2312.13086](https://arxiv.org/html/2312.13086v1) (snippet)
- **Bayesian Controller Fusion (Rana et al.)** (full text): fuses a Gaussian from an ensemble of RL policies (uncertainty from ensemble spread) with a Gaussian from a handcrafted controller (variance from Monte Carlo sensor-noise propagation, with a floor) as a **precision-weighted product**. The more confident source dominates, so the system falls back to the handcrafted controller in out-of-distribution states. Real-world zero-shot results:
  - Navigation (GuiaBot, 2 trajectories): SAC alone **failed**; BCF cut actuation time ~50.7% vs the control prior (135 vs 274 s; 117 vs 277 s).
  - Panda reacher (10 goals): success control prior 98.2%, SAC 78.6%, BCF 98.2%, with manipulability +34.9% over the prior.

  Run counts are ambiguous, and **all policies were trained in sim**. The paper criticises earlier hard switches as "abrupt" or producing "noisy control signals". — [arXiv 2112.05299](https://ar5iv.labs.arxiv.org/html/2112.05299)
- **CHEQ**: soft-blends an RL agent with a control prior using a weight adapted from critic-ensemble uncertainty, as a soft alternative to hard switching. — [arXiv 2406.19768](https://arxiv.org/html/2406.19768v1) (snippet)
- **SAFE-CHEM**: a discrete switch to a backup policy when ensemble variance flags more than 2 action components. **TRIAGE (2026)** argues that collapsing uncertainty into one scalar that triggers a uniform conservative response is too crude, and routes different uncertainty types to different interventions. — [arXiv 2608.09303](https://arxiv.org/pdf/2608.09303); [arXiv 2603.08128](https://arxiv.org/html/2603.08128v1) (snippets)
- **Evaluation-time policy switching (offline RL)**: uses epistemic uncertainty to switch between an RL agent and a BC agent at run time. — [arXiv 2503.12222](https://arxiv.org/html/2503.12222v1) (snippet)

### Inferences
- The PULP + ToF result is the closest analogue to this project: the same airframe, a learned vision policy that fails on static obstacles, a simple rule on a coarse 1-D "free-space profile" (8 columns there vs 16 HSV strips here), and arbitration by lookup table with an agreement gate. Its direct lesson is to **slow or stop forward motion when learned and rule outputs disagree on the dodge side**, rather than averaging the two.
- The nuPlan lesson for this task: a simple scored-proposal rule can beat learned policies in closed loop, so a strong baseline is to roll out a few candidate (vx, vy) actions over the strip profile and pick the best. The learned policy is best used for the parts open-loop imitation is good at (human-like weaving line), not for last-moment collision avoidance.
- Uncertainty gating without an ensemble: a flow-matching policy can be sampled N times per step (different noise seeds), and the spread of the sampled actions serves as a disagreement or multimodality signal. A wide spread, e.g. left-vs-right dodge modes, could trigger the rule. This is an inference; it is not validated in the sources found. Ensembles of 3–5 small models trained on the same real demos are the documented alternative (BCF, SAFE-CHEM).
- BCF's precision-weighted fusion transfers *conceptually* to real-data-only training, because the fusion rule itself needs no sim. Only BCF's policy training was sim-based.

### Gaps
- No published closed-loop numbers found for Tesla or Waymo internal hybrid stacks. They are proprietary, so I make no claims.
- I found no follow-up nuPlan work quantifying where PDM-Closed itself fails, e.g. long-tail interPlan-style scenarios. This was not searched in depth.
- Sample sizes in the drone fusion work are small (n=5 per scenario), so 100% vs 0% is a strong signal but has wide confidence intervals.
- The "20%→80% mission success with ToF + vision in a swarm" claim appeared in a snippet without a clearly attributable source, so it is omitted.

## 4. Known failure modes of hybrids

### Takeaway
Documented failure modes include chattering and oscillation at switch or filter boundaries (filter-unaware policy), abrupt or noisy hard switches, conflicting commands (opposite dodge directions), a residual degrading the base early in training, and component-specific blind spots that only fusion covers. Filter over-conservatism and model or perception error breaking "guarantees" are also flagged.

### Cited Findings
- **Chattering** from repeated filter overrides of a filter-unaware policy. — [IASEAI](https://ojs.aaai.org/index.php/IASEAI/article/download/43046/50606/47151)
- **Abrupt or noisy hard switching**: BCF reports that earlier switching approaches were abrupt (García & Fernández) or produced noisy control signals (Rana et al.), which motivates smooth distribution fusion. BCF also notes the policy is unaware of the prior during training, which limits synergy. — [BCF](https://ar5iv.labs.arxiv.org/html/2112.05299)
- **Conflicting commands**: PULP + ToF handles opposite-direction steering by zeroing forward speed. Each single pipeline failed systematically (vision-only on obstacles, ToF-only on turns). — [arXiv 2403.11661](https://arxiv.org/html/2403.11661v1)
- **Residual early-training degradation**: in RPL, performance often drops early because the critic is mismatched to the initial actor. — [Silver et al.](https://ar5iv.labs.arxiv.org/html/1812.06298)
- **Model or perception error**: learned CBF filters may be unsafe on the real system under model errors. — [arXiv 2310.15478](https://arxiv.org/pdf/2310.15478)
- **Uniform conservative fallback is too crude**: TRIAGE argues that mapping all uncertainty to one conservative response is a design flaw. — [arXiv 2603.08128](https://arxiv.org/html/2603.08128v1)
- **Misalignment of objectives**: in nuPlan, the best open-loop (imitation) planner, PDM-Open (OLS 86), was among the worst in closed loop (CLS ~50–54). Imitation metrics do not predict closed-loop safety. — [Dauner et al.](https://arxiv.org/html/2306.07962v2)

### Inferences
- Concrete mitigations for 20 Hz vx/vy:
  - Hysteresis: engage the rule at closeness > T_hi and release at < T_lo.
  - Minimum dwell time: e.g. 5–10 ticks (0.25–0.5 s) before switching back.
  - Low-pass filtering of the blend weight α, with output `a = α·a_rule + (1−α)·a_IL`.
  - Latch the dodge side once chosen, until the pole leaves the central strips, to avoid left/right flip-flopping.
  - Never average opposite-sign lateral commands. Pick one side and reduce vx, as in PULP + ToF.
- Over-conservatism risk: if the closeness threshold is too loose, the rule fires on distant poles and the drone stops weaving. Tune thresholds on recorded real flights by replaying the logged strip profiles offline, so no new training data or sim training is needed.
- Evaluation: compare IL-only, rule-only and hybrid on the same real course with matched trial counts. Report success rate, collisions, and override fraction (how often the rule takes over), as PULP + ToF and nuPlan do. Sim can be used for evaluation only, per the project constraint.

### Gaps
- No quantitative study found that measures chattering frequency or override rate for vision-based drone hybrids.
- The Hsu et al. survey's own treatment of chattering and over-conservatism was not retrieved (abstract only).

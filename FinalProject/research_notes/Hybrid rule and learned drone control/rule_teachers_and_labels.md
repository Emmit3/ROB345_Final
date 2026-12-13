# Rule-based / privileged / programmatic experts as teachers for learned vision policies

Context: a tiny Crazyflie with an analog FPV camera flying a coloured-pole slalom. There are about 91 real keyboard demos (about 25k frames). In similar situations the human's left/right choice is only about 2/3 self-consistent. A rule computed from the colour mask plus odometry gives one deterministic answer per frame. Training must use real data only; sim is for evaluation only.

## Q1. Privileged expert to sensorimotor student distillation (LbC, Loquercio 2021, Deep Drone Acrobatics)

### Takeaway
In all three canonical works a privileged teacher labels states and a sensor-only student imitates it. The student gains in three ways:
- dense supervision on every branch and every state, including the student's own on-policy states;
- robustness to its real, noisy sensor;
- much lower latency.

All three get their privileged state from simulation. But the core mechanism, a teacher that sees something the student does not and labels any frame on demand, carries over to real data. The user's mask+odometry rule is such a teacher, computed offline on real frames.

### Cited Findings
- **Learning by Cheating (Chen et al., CoRL 2019).** The privileged agent sees a ground-truth bird's-eye map (lanes, traffic lights, vehicles, pedestrians). The sensorimotor student sees only an RGB image, speed, and a high-level command. Both predict waypoints that a PID controller tracks. — [arXiv 1912.12294](https://arxiv.org/abs/1912.12294)
- **LbC data.** 100 expert trajectories at 10 fps, about 157K frames (about 4 hours of driving), from a handcrafted autopilot that uses the simulator's internal state. — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **LbC ablation (CoRL2017 navigation, test town and test weather):**

  | Training scheme | Success |
  |---|---|
  | Direct one-stage BC from the autopilot | 20% |
  | Two-stage, plain | 16% |
  | Two-stage + on-policy | 64% |
  | Two-stage + "white-box" (supervise all command branches) | 96% |
  | Two-stage + white-box + on-policy | 100% |

  — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **Why white-box supervision helps.** The authors say it "appears to function as powerful data augmentation that is extremely effective even in the off-policy setting." In ordinary IL the student gets gradients only for the branch the expert took. With white-box supervision it is told what to do for every command, for example "what it would need to do even if it suddenly had to turn right in the middle of a left turn." — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **Teacher augmentation is free.** The privileged agent is trained with offline rotation and shift augmentation of the map, standing in for multi-camera and noise-injection data collection. — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **Student vs teacher on NoCrash (CARLA 0.9.6, test town).** Here the student does not beat the privileged teacher:

  | Condition | LBC student | Privileged agent | Built-in autopilot |
  |---|---|---|---|
  | Empty | 70 | 100 | 100 |
  | Regular | 62 | 93 | 99 |
  | Dense | 39 | 45 | 59 |

  — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **LbC on-policy stage.** The student is trained online with DAgger using the privileged agent as the oracle. DAgger alone, without off-policy pretraining, "works equally well" but is slower. — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **LbC and sim.** The authors say "cheating" by accessing ground-truth state "is difficult in the physical world". The resulting vision-only policy is not tied to sim. — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **Loquercio et al. 2021 "Learning high-speed flight in the wild" (Science Robotics): the teacher.** The expert is a sampling-based planner (Metropolis-Hastings over B-splines) with the full 3D point cloud and exact state. It runs only in sim with unconstrained compute and gives the 3 lowest-cost collision-free trajectories as labels. — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **Loquercio 2021: the student.** Inputs are stereo (SGM) depth, velocity, attitude, and a goal direction. It outputs 3 trajectory hypotheses plus a predicted collision cost, trained with a winner-takes-all loss. — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **Loquercio 2021: data.** About 90K samples from 850 sim environments with DAgger, plus about 10K samples from 100 narrow-gap environments. — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **Loquercio 2021: results.**
  - Sim forest: 100% success up to 5 m/s and 60% at 10 m/s; no baseline finishes at 10 m/s.
  - Real-world natural environments (31 runs): 8/10 at 7 m/s and about 60% at 10 m/s.
  - Total of 56 real experiments, zero-shot from sim.

  — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **Loquercio 2021: what the student gains.**
  - Latency of about 10 ms on CPU, against 65.2 ms for FastPlanner and 19.1 ms for Reactive; 41.6 ms onboard a TX2.
  - Robustness to perception noise: switching from ground-truth to stereo depth costs only about 10% at 10 m/s. Reactive drops about 30% at 7 m/s, and FastPlanner fails from 5 m/s up.
  - The paper credits this robustness to training on the real (simulated-noisy) sensor, including its artifacts and missing values.
  - There is no direct student-vs-expert success comparison, and the expert itself often fails at 10 m/s.

  — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **Deep Drone Acrobatics (Kaufmann et al., RSS 2020).** The student imitates an optimal controller with privileged information. It uses only onboard sensing via "appropriate abstractions of the visual input" (feature tracks), is trained entirely in sim, and is deployed with no real fine-tuning. It flew a Power Loop, Barrel Roll, and Matty Flip at up to 3g. — [arXiv 2006.05768](https://arxiv.org/abs/2006.05768)

### Inferences
- **Sim dependence.** All three need sim for the privileged state (BEV map, full point cloud, true state). For this user, the real-data equivalent is to compute a privileged signal offline on recorded real frames. That can be the colour mask, the pole positions accumulated with odometry, or "future" information (which side the human actually passed each pole on, known from later frames). It then labels every frame. This is privileged hindsight rather than privileged sim state.
- **On-policy relabelling without sim.** The biggest gains in LbC (16% to 64% from on-policy states) need the teacher to label states the student visits. On real hardware this means flying the student, logging frames, and running the mask rule offline on those frames: DAgger with a programmatic expert, so no human relabelling is needed. That works on real data only, provided the rule is computable from logged frames plus odometry.
- **White-box supervision analogue.** A mask rule can produce the answer for every hypothetical choice (for example "if going left around pole k, steer X; if right, steer Y"). This supervises both branches of the user's left/right decision even where the human chose only one. Per the LbC ablation (16% to 96%), this is likely the highest-leverage transfer.
- **Student vs teacher.** The LbC student underperforms its privileged teacher on NoCrash. The student's "win" in these papers is over non-privileged baselines and over deployability (latency, sensor-only), not over the teacher on clean data. The robustness argument (Loquercio) is that the student learns to cope with sensor artifacts that would break a hand-tuned pipeline.

### Gaps
- No exact sample counts or per-trial numbers were verified for Deep Drone Acrobatics (only the abstract was read).
- No paper was found that uses a real-data-only privileged teacher for drone flight in exactly this teacher-student form.

## Q2. Self-supervised / automatic labelling for drone navigation from real data

### Takeaway
DroNet, Gandhi et al., and Giusti et al. all trained useful real-world navigation policies from tens of thousands of automatically or semi-automatically labelled real frames, collected from about 25k to 70k images. Their labels come from simple rules (camera direction, distance-to-crash segmentation, manual far/near tagging) and are noisy by construction, yet the policies flew. The user's ~25k-frame set is in the same size range.

### Cited Findings
- **DroNet (Loquercio et al., RA-L 2018): data and labels.**
  - Steering is learned from the public Udacity car dataset: over 70,000 images across 6 experiments, using only the forward camera and its steering angle.
  - Collision data: about 32,000 images in 137 sequences from a GoPro on a bicycle in Zurich.
  - Collision labels are set by manually annotating each sequence: frames far from the obstacle = 0, frames very close = 1.

  — [DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf); [rpg_public_dronet](https://github.com/uzh-rpg/rpg_public_dronet)
- **DroNet: training trick.** It uses hard-negative mining: only the k highest-loss samples per epoch, with k decreasing over training. — [DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf)
- **DroNet: offline accuracy.**
  - Steering: RMSE 0.109, EVA 0.737.
  - Collision: 95.4% accuracy, F1 0.901, from a ResNet-8 with 3.2×10^5 parameters at 20 fps.
  - The Giusti et al. network on the same task: 91.2% accuracy, F1 0.823.

  — [DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf)
- **DroNet: distance flown before stopping.** DroNet beat the Gandhi et al. collision-only policy in outdoor tests (52/68/245 m vs 38/42/75 m). Gandhi's policy won in an indoor corridor (31 m vs 27 m). — [DroNet paper](https://rpg.ifi.uzh.ch/dronet/dronet_paper.pdf)
- **Gandhi et al. 2017 "Learning to fly by crashing": data collection.**
  - 11,500 collision trajectories in 20 indoor environments, over 40 drone flight hours.
  - Fully autonomous collection: random direction, fly straight until the accelerometer detects a crash, then backtrack with PTAM.

  — [arXiv 1704.05588](https://arxiv.org/abs/1704.05588); [paper PDF](https://arxiv.org/pdf/1704.05588)
- **Gandhi et al.: labels.** The accelerometer segments each trajectory at the crash. The first N+ frames are labelled positive (keep going), the last N- frames negative, and the middle is discarded. The labels are heuristic and fully automatic. — [paper PDF](https://arxiv.org/pdf/1704.05588)
- **Gandhi et al.: policy.** An ImageNet-pretrained AlexNet is run on left, centre, and right crops. It flies forward if P(straight) > α and yaws in proportion to P(R) − P(L). — [paper PDF](https://arxiv.org/pdf/1704.05588)
- **Gandhi et al.: results.** Average distance before collision for the learned policy vs a monocular-depth baseline:

  | Environment | Learned policy | Depth baseline |
  |---|---|---|
  | Glass door | 27.9 m | 3.1 m |
  | NSH 4th floor | 54.0 m | 14.0 m |
  | Hallway | 115.2 m | 24.9 m |

  It beat the human joystick pilots in Hallway (115.2 vs 95.7 m) and Hallway-with-chairs (86.9 vs 69.3 m). Humans were better elsewhere. — [paper PDF](https://arxiv.org/pdf/1704.05588)
- **Giusti et al. 2016 (RA-L) forest trails: data.** A hiker wore three head-mounted GoPros (left, centre, right). The camera direction gives the label automatically (turn left / go straight / turn right). About 8 hours of alpine trails yielded 24,747 images. — [Virtual-to-Real trails paper, ar5iv 1901.05599](https://ar5iv.labs.arxiv.org/html/1901.05599); [IDSIA project page](https://people.idsia.ch/~giusti/forest/web/)
- **Giusti et al.: accuracy.** The DNN reached 85.2% on the 3-class task, which the original abstract calls "comparable to the accuracy of humans" on the same task. A secondary source gives the human figure as 86.5%; I did not verify it in the original. — [scitepress 2018](https://www.scitepress.org/Papers/2018/68323/68323.pdf); [ar5iv 1901.05599](https://ar5iv.labs.arxiv.org/html/1901.05599); [EPFL record](https://infoscience.epfl.ch/record/218621)
- **Self-supervised traversability (near-to-far).** Hadsell et al. 2009 (JFR, LAGR robot) trained a long-range classifier on labels from short-range stereo. It classified terrain from 5 m to over 100 m, far beyond stereo's ~12 m range, and produced smoother, more far-sighted driving. — [Google Research page](https://research.google/pubs/learning-longrange-vision-for-autonomous-offroad-driving); [DTIC thesis](https://apps.dtic.mil/sti/html/tr/ADA537359/index.html)
- **Learning long-range perception from short-range sensors and odometry (arXiv 1809.07207).** The same near-to-far idea, using odometry to associate later short-range readings with earlier camera frames. — [ar5iv 1809.07207](https://ar5iv.labs.arxiv.org/html/1809.07207)

### Inferences
- The Giusti setup is the closest analogue to the user's slalom: three discrete directions, labels derived geometrically rather than from human intent, about 25k frames, and about 85% accuracy. A mask rule labelling left/right per frame is the same idea.
- Gandhi et al. and Hadsell show how to use odometry/hindsight labelling. A frame can be labelled with an outcome observed later, such as which side of the pole the drone ended up passing, or whether it collided. This is computed offline from real logs, with no sim.
- None of these needed sim. All are real-data-only and so compatible with the user's constraint.

### Gaps
- I did not confirm whether TrailNet (Smolyanskiy et al. 2017) used extra automatic labels or how much data it used.
- I did not find a quantitative estimate of label noise rates for the DroNet or Gandhi heuristic labels.

## Q3. Weak supervision / programmatic labelling (Snorkel-style) and combining noisy human labels with rule labels

### Takeaway
Snorkel-style data programming turns many noisy rule-based labelling functions, plus noisy human labels as just another source, into probabilistic labels. It then trains a discriminative model that matches large hand-labelled sets to within a few percent. Separately, deep nets are empirically robust to large amounts of random label noise if there is enough data. I found no robotics-control paper that applies Snorkel directly.

### Cited Findings
- **Snorkel (Ratner et al., VLDB 2018): mechanism.** Labelling functions are code snippets that encode heuristics, patterns, external resources, crowd labels, or weak classifiers. A generative model estimates their accuracies and correlations without ground truth and outputs probabilistic labels for a discriminative end model. — [arXiv 1711.10160](https://arxiv.org/abs/1711.10160); [Stanford AI blog](https://ai.stanford.edu/blog/weak-supervision/)
- **Snorkel: results.**
  - 2.8x faster model building than seven hours of hand labelling, with 45.5% average higher predictive performance in a user study.
  - 132% average improvement over prior heuristic approaches.
  - Within an average 3.60% of large hand-curated training sets.

  — [arXiv 1711.10160](https://arxiv.org/abs/1711.10160)
- **Robustness to label noise (Rolnick et al. 2017).** On MNIST, test accuracy stays above 90% even with 100 randomly labelled examples per clean example. This holds across noise patterns, including noise biased toward confusing classes. Heavier noise needs a larger dataset and effectively reduces batch size. — [arXiv 1705.10694](https://arxiv.org/abs/1705.10694)
- **No robotics source found.** A search for Snorkel/labelling functions in robotics found only general weak-supervision literature. — [search results incl. Snorkel DryBell arXiv 1812.00417](https://arxiv.org/pdf/1812.00417)

### Inferences
- **Mapping to the user's data.** The mask rule is one labelling function. Other cheap functions could be:
  - pole centroid side relative to the image centre;
  - odometry-based "which side did we actually pass on";
  - the human keypress;
  - perhaps a "next pole colour determines side" rule if the slalom alternates.

  A Snorkel-style label model (or a simple weighted vote with per-source accuracy estimated on a small hand-checked subset) would give soft labels. Where the rule abstains, for example on glitch frames with no valid mask, the human label can fill in.
- **The Rolnick result cuts both ways.** It suggests random inconsistency such as the human's 1/3 flips can be averaged out with enough data. But it applies to classification with argmax. A regression or flow-matching policy trained on bimodal left/right targets learns the mixture, not the majority. So relabelling or conditioning on the side choice matters more for generative or continuous-action policies. (This mode-averaging point is my reasoning; it was not stated in the sources.)

### Gaps
- I found no paper applying Snorkel-style labelling functions to robot policy learning or drone control.
- I found no study that quantitatively compares training on (a) human labels, (b) rule labels, and (c) fused labels for a vision control policy.

## Q4. Can a student surpass its rule/privileged teacher? Evidence

### Takeaway
There is real, if mostly indirect, evidence that a learned student can exceed the supervising signal, in three ways:
- **Range/coverage:** near-to-far self-supervision lets the student see farther than its stereo teacher.
- **Robustness:** a student trained on the real noisy sensor degrades less than hand-built pipelines when perception is imperfect.
- **Beating hand pipelines:** students trained from cheap heuristic labels beat explicit depth-based pipelines and sometimes humans.

On clean in-distribution data, though, students usually do not beat their privileged teacher (LbC NoCrash).

### Cited Findings
- **Range and coverage.** Hadsell et al.'s classifier, trained only from stereo labels up to about 12 m, classifies terrain out to 100+ m, so the student generalises beyond the teacher's perceptual range. — [Google Research](https://research.google/pubs/learning-longrange-vision-for-autonomous-offroad-driving); [DTIC](https://apps.dtic.mil/sti/html/tr/ADA537359/index.html)
- **Robustness to perception noise.** Loquercio et al.'s student loses only about 10% at 10 m/s when switching from perfect to stereo depth, while the hand-engineered FastPlanner fails from 5 m/s. — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **Beats a hand-built perception pipeline.** Gandhi et al.'s heuristic-labelled crash classifier flew 27.9 m vs 3.1 m for a monocular-depth pipeline at a glass door. Their stated reason: depth methods fail on glass and untextured walls, while the learned classifier "may have latched onto features" that avoid glass. It also beat human pilots in 2 of 6 environments. — [paper PDF](https://arxiv.org/pdf/1704.05588)
- **Counter-evidence (student below teacher).** The LbC student scores below its privileged teacher on NoCrash (Empty 70 vs 100, Regular 62 vs 93, Dense 39 vs 45). — [LbC paper](https://arxiv.org/pdf/1912.12294)
- **Not shown in Loquercio.** The paper does not directly compare student and expert, and the expert itself often fails at 10 m/s. — [ar5iv 2110.05113](https://ar5iv.labs.arxiv.org/html/2110.05113)
- **LbC's own framing.** The authors list going beyond the teacher (combining with RL to "exceed the capabilities of the expert") as future work, so distillation alone was not claimed to surpass it. — [LbC paper](https://arxiv.org/pdf/1912.12294)

### Inferences
- **How the student can beat the mask rule.** A student trained on mask-rule labels can plausibly beat the rule on glitchy analog-FPV frames (tearing, colour bleed, dropped frames) by the near-to-far mechanism:
  1. Generate labels only on frames where the rule is confident (clean mask, consistent with odometry).
  2. Drop or abstain on glitch frames.
  3. Train with heavy glitch augmentation applied to the clean labelled frames (synthetic tearing, noise, colour shifts).

  The student then sees glitchy inputs paired with correct labels, which the rule itself can never produce at run time. A further option is temporal hindsight labelling: label a glitched frame with the rule output from neighbouring clean frames, propagated by odometry.
- **Measuring the gain.** Expect the student's advantage to show up as robustness and smoothness, not as higher accuracy than the rule on clean frames. Evaluate on a held-out set of real glitch frames whose labels are recovered by temporal propagation.

### Gaps
- I found no paper that explicitly measures a vision student beating a colour-threshold or rule-based perception teacher on corrupted frames. This is a plausible claim but unverified in the literature I found.

## Q5. Using a rule or metric to filter/relabel inconsistent human demonstrations

### Takeaway
Mixing demonstrators or strategies demonstrably hurts imitation policies. Filtering demos that disagree with a reference policy recovers part of the loss, but fixing consistency at collection time recovers more. The user's 2/3-consistent left/right choices are exactly this "incompatibility" problem, and the mask rule can serve as the reference.

### Cited Findings
- **Gandhi, Karamcheti et al. 2022 "Eliciting Compatible Demonstrations for Multi-Human Imitation Learning" (CoRL): the problem.** Heterogeneous human strategies ("demonstrator incompatibility") can make added demos hurt performance. — [arXiv 2210.08073](https://arxiv.org/abs/2210.08073)
- **Their compatibility metric.** Two scores per state-action pair:
  - **likelihood:** negative MSE between the base policy's action and the demo action;
  - **novelty:** standard deviation across an ensemble's predictions.

  A pair is incompatible if novelty < η (the base policy is confident) and the squared error > λ. A whole demo is rejected if more than 5% of its pairs are incompatible. — [arXiv HTML](https://arxiv.org/html/2210.08073v1)
- **Filtering results, success rates in sim (naive → filtered):**

  | Task | Operator | Naive | Filtered |
  |---|---|---|---|
  | Square Nut | Operator 4 | 27.3% | 37.3% |
  | Square Nut | Operator 1 | 54.3% | 61.0% |
  | Round Nut | Operator 1 | 26.7% | 32.0% |

  The gains are small or zero for some operators (for example Hammer, Operator 4: 4.0 → 4.0). — [arXiv HTML](https://arxiv.org/html/2210.08073v1)
- **Data sizes.** 25–50 base demos plus 5–50 demos per operator. — [arXiv HTML](https://arxiv.org/html/2210.08073v1)
- **User studies.**
  - Naive extra demos dropped success below the base policy: Round Nut 13.3 → 9.6, Hammer 24.7 → 20.8, real Franka food plating 60 → 30.
  - Post-hoc filtering barely recovered (9.6 → 9.7).
  - Informed collection with live compatibility feedback reached 15.7, 31.8, and 85.0 respectively.

  — [arXiv HTML](https://arxiv.org/html/2210.08073v1)
- **Stated limitation.** The method assumes the base dataset reflects the desired behaviour, so it does not suit users with conflicting preferences. — [arXiv HTML](https://arxiv.org/html/2210.08073v1)

### Inferences
- **A deterministic reference.** A deterministic mask rule can replace the learned base policy as the "compatibility reference". Frames where the human's left/right disagrees with a confident rule are candidates to relabel (overwrite the side choice and keep the human's magnitude/timing) or to drop.
- **Relabel vs drop.** With about 25k frames, dropping the inconsistent third would still leave about 16k frames, comparable to the Giusti and DroNet scales. Relabelling keeps all frames but imports the rule's biases.
- **A per-segment option.** Rather than per-frame, decide the side per pole-pass segment (the human's keypress pattern over one pole) and keep only segments whose side matches the rule. This avoids mid-manoeuvre label flips that would teach jitter.
- **Change collection rather than filter.** The paper's strongest result is that changing collection beats post-hoc filtering. For new real demos, show the pilot the rule's suggested side (an informed-collection analogue) to raise consistency at the source.
- **Conditioning instead of relabelling.** An alternative is to make the side an explicit conditioning variable, as LbC conditions on a command. Train with the human's side (or the rule's) as the command, and at run time pick the side with the rule. This keeps the human's motion style while removing the inconsistent decision from what the network must learn.

### Gaps
- I did not retrieve newer data-curation papers (for example DemInf, CUPID, Demo-SCORE, robomimic's multi-human vs proficient-human comparison) within the tool budget. Their numbers are unverified here and worth a follow-up search.
- I found no drone- or navigation-specific paper on rule-based relabelling of inconsistent human demos.

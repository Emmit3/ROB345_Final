# Vision Encoder Choice and Image Augmentation for Small-Data Visuomotor IL (Quadrotor Pole Slalom, Single Forward Analog FPV Camera)

Context: ~91 real demos (~25k frames at 20 Hz), 140x252 crop, fisheye with prop guards visible, analog RF glitches. Current encoder: frozen DINOv2-S/14 (no registers), patch tokens average-pooled to a 4x8 grid and then projected. Training augmentations: pole recolour via HSV mask (p=1.0), horizontal flip with mirrored lateral action (p=0.5), photometric augs, blur, noise, JPEG, ±4° roll, small hue shift. Test poles may be a colour not seen in training. Sim is for evaluation only.

## Q1. Frozen vs fine-tuned vs partially fine-tuned pretrained encoders: which wins and when?

### Takeaway
Across the literature, end-to-end fine-tuning of a pretrained encoder with a small learning rate (about 10x below the policy) **plus augmentation** usually beats a frozen encoder in-distribution, sometimes by a lot (77% to 97% on LIBERO with DINOv2 ViT-S). Frozen features beat training from scratch only at very low data, and fine-tuning *without* augmentation can be worse than staying frozen. Frozen encoders retain more of their pretrained robustness to visual shift. At ~25k frames with a strong augmentation stack, a partial fine-tune (last 1–4 blocks, or LoRA) is the evidence-supported next experiment. It must be checked against the colour-shift held-out set, because fine-tuning can erode the colour invariance the frozen model gives you.

### Cited Findings
- **Diffusion Policy (Chi et al. 2023), robomimic Square ablation (simulation):** ResNet-18 (ImageNet-21k) scored 0.94 from scratch, 0.58 frozen and 0.92 fine-tuned. ResNet-34 scored 0.92 / 0.40 / 0.94. CLIP ViT-B/16 scored 0.22 from scratch, 0.70 frozen and **0.98 fine-tuned**. Fine-tuning used a 10x lower LR than the policy network, and ViT from scratch was hard to train with limited data. On real Push-T, R3M scored 0.80 and ImageNet 0.15, against 0.95 for end-to-end training. — [Diffusion Policy, arXiv 2303.04137](https://arxiv.org/html/2303.04137)
- **"Compact Robot Policies Need Fine-Grained Visual Representations" (2026, LIBERO):** a fine-tuned DINOv2 ViT-S/14 reached **97.0%** average success. Frozen, it fell to **77.2%**, no better than a randomly initialised ViT-S trained end-to-end (78.1%). The setup is the same model family and size as the user's encoder. — [arXiv 2610.08183](https://arxiv.org/html/2610.08183)
- **DSPv2 (2025):** on Cart Pushing, full fine-tuning and LoRA tuning of DINOv2 both reached 90% success, against 70% with DINOv2 frozen. LoRA matched full fine-tuning. — [DSPv2, arXiv 2509.16063](https://arxiv.org/pdf/2509.16063)
- **Hansen et al. 2022/23, "Revisiting a Learning-from-Scratch baseline":** a shallow ConvNet with augmentation (LfS) was competitive with frozen PVR/MVP/R3M.
  - BC results: Adroit Relocate 51.4 for LfS+aug vs 47.5 for best frozen. Real Pick 55% for LfS+aug vs 35% for best frozen.
  - Without augmentation LfS collapsed: Adroit Pen 22.0 vs 74.8 with aug.
  - Fine-tuning on Adroit:
    - R3M: 64.0 frozen; 55.5 fine-tuned **without** aug; **80.5** fine-tuned with aug.
    - PVR: 52.9 frozen; 50.5 without aug; 65.0 with aug.
    - MVP (ViT): 44.0 frozen; 18.7 without aug; 31.1 with aug. The ViT got worse when fine-tuned, which the authors attribute to ViT optimisation difficulty.
  - Pretrained representations were "marginally better" at 10 demos, and LfS was generally better at 100 demos. — [arXiv 2212.05749](https://arxiv.org/html/2212.05749)
- **Dasari et al. 2023, "An Unbiased Look at Datasets for Visuo-Motor Pre-Training" (CoRL):** the whole policy, encoder included, is fine-tuned end-to-end. Training uses random crop and random blur, taken from Hansen et al.
  - Real-world average success over 3 tasks: ImageNet-MAE 41%, Kinetics 44%, Ego4D 28%, VC-1 33%, MVP 25%, scratch 0%.
  - Policy dropout of 0.2 raised a robustness task from 10% to 24%.
  - Simulation predicts real performance poorly (R² = 32%).
  - Image distribution matters more than dataset size, and ImageNet is "surprisingly competitive". — [arXiv 2310.09289](https://arxiv.org/html/2310.09289)
- **Burns et al. 2023, "What makes pre-trained visual representations successful for robust manipulation?"** compared 15 frozen encoders with a 2-layer MLP BC head trained on 10 demos.
  - Models designed for manipulation (R3M, MVP, VIP) did not generalise better OOD; the best of them ranked 7th.
  - Six of the seven best OOD models were ViTs. DINO ViT-S beat R3M/MVP/VIP under visual shift.
  - **Emergent segmentation (Jaccard) of ViT attention predicts OOD success** better than ImageNet accuracy or shape bias.
  - **DINOv2 ViT-S did worse in- and out-of-domain than expected.**
  - Real ALOHA (ACT, 50 demos): MoCo-v3 40% vs MVP 0%.
  - A fine-tuning experiment (FrankaKitchen, 25 demos) kept the general-purpose models ahead. — [arXiv 2312.12444](https://arxiv.org/html/2312.12444)
- **Large-policy encoder choices:**
  - OpenVLA fuses DINOv2 + SigLIP features and found that fine-tuning the vision encoder gives significantly higher success than freezing it. — [OpenVLA, arXiv 2406.09246](https://arxiv.org/pdf/2406.09246)
  - Octo uses a lightweight convolutional patch stem trained from scratch rather than a large pretrained ViT. — [Octo, arXiv 2405.12213](https://arxiv.org/abs/2405.12213)
- **Theia (distilled CLIP+DINOv2+ViT into DeiT-S/B), CortexBench with frozen encoders:** Theia-B scored 79.79, MVP-L (spatial) 77.42, R3M 76.51, E-RADIO 73.50, VIP 71.18, VC-1-L (spatial) 69.56. Naively concatenating CLIP+ViT+DINOv2 features did worse than any one of them. Feature-norm entropy correlated with policy performance at R = 0.943. — [Theia, arXiv 2407.20179](https://arxiv.org/html/2407.20179v2)
- **Tactile analogue (real robot, diffusion policy):** Sparsh-DINOv2 scored 38.8% from scratch, 65.3% frozen and 81.7% fine-tuned. This is the same pattern in another modality. — [arXiv 2611.00957](https://arxiv.org/pdf/2611.00957)

### Inferences
- With ~25k highly correlated frames from 91 trajectories, the user's data is closer to the "tens of demos" regime than to large-data IL. Frozen features protect against overfitting. Still, the literature consistently shows a sizeable in-distribution gap that fine-tuning closes: about 20 points on LIBERO for the same DINOv2-S, and LoRA ≈ full fine-tuning in DSPv2.
- Recommended ablation ladder:
  1. Frozen (current baseline).
  2. LoRA or unfreeze the last 2 blocks, at LR ≈ 0.1x the head and with the full augmentation stack on.
  3. Full fine-tune at 0.1x LR with EMA.
- Hansen's MVP result shows ViT fine-tuning can *hurt* if the LR is too high or augmentation is missing.
- Fine-tuning risks unlearning colour invariance. Pole recolour at p=1.0 counters this to some degree, because the gradient then never rewards using pole hue. Even so, evaluate on a held-out recolour set and in sim with novel colours. Sim is fine for evaluation.
- Swapping encoder families is lower priority than tuning how the current one is used. Burns found DINOv2-S underwhelming relative to DINO/MoCo-v3 ViTs under frozen evaluation, but that was 10-demo manipulation in sim. The linear-probe result (pole positions decodable) is direct evidence that the features are adequate for this task.
- ResNet-18 from scratch with spatial softmax and strong augmentation (the Diffusion Policy default) is a credible, cheap baseline at this data size. On robomimic it matched fine-tuned ImageNet ResNets.

### Gaps
- No found paper directly compares frozen vs LoRA vs full fine-tuning for a *drone* visuomotor policy, or for any policy using analog/fisheye video.
- No numbers found on how fine-tuning affects colour-shift robustness specifically (frozen-OOD vs fine-tuned-OOD), beyond Burns' FrankaKitchen figure, whose values are only in the plot.
- SigLIP and VC-1 have no controlled comparison against DINOv2-S at small data in the sources reached. VC-1 appears only in Dasari (33% real) and Theia (69.56 CortexBench).
- RADIO (AM-RADIO, arXiv 2312.06709) was not fetched in detail. The only number found is E-RADIO's CortexBench score of 73.50 via Theia.

## Q2. DINOv2 registers: does dinov2_vits14_reg matter for spatial control features?

### Takeaway
Probably very little for ViT-S. The registers paper reports that the high-norm artifact tokens appear only in ViT-L and larger DINOv2 models, and only after substantial training. The large dense-task gains it reports are for ViT-L. Trying `dinov2_vits14_reg` is cheap (a drop-in swap) and harmless. Do not expect a big change, though average pooling to a 4x8 grid would anyway dilute isolated artifact tokens.

### Cited Findings
- High-norm outlier tokens are about 2% of tokens (2.37% above norm 150). They sit in low-information, background-like patches that resemble their neighbours, and lean toward the image border. They hold less local or positional information and more global information. — [Darcet et al., "Vision Transformers Need Registers", arXiv 2309.16588](https://arxiv.org/html/2309.16588)
- **The artifacts appear only "with models larger than and including ViT-Large"** (the three largest), after about 1/3 of training. Tiny, Small and Base do not show them. — [arXiv 2309.16588](https://arxiv.org/html/2309.16588)
- DINOv2 (ViT-L) without vs with registers:
  - ImageNet linear probe: 84.3 vs 84.8.
  - ADE20k mIoU: 46.6 vs 47.9.
  - NYUd RMSE: 0.378 vs 0.366.
  - LOST object discovery on VOC07: 35.3 vs **55.4**. COCO: 26.9 vs 42.0. — [arXiv 2309.16588](https://arxiv.org/html/2309.16588)
- "Compact Robot Policies…" discards the CLS and register tokens and passes only patch tokens to the policy. It reports no register ablation. — [arXiv 2610.08183](https://arxiv.org/html/2610.08183)

### Inferences
- The user's frames have large uniform regions (sky/ceiling, floor), which is where artifacts concentrate in large models. ViT-S reportedly lacks them, so the frozen-feature quality issue is likely minor.
- If the user ever moves to ViT-B/L, use the `_reg` variant.
- Prop-guard regions at the frame edges are static. Consider masking or zeroing those grid cells, or letting the projection learn to ignore them. This matters more than registers.

### Gaps
- No robot-control ablation of registers vs no registers was found.
- The paper does not tabulate dense-task numbers for ViT-S with registers.

## Q3. Pooling and aggregation of patch tokens: spatial resolution, spatial softmax, attention pooling vs grid average-pooling

### Takeaway
Keep spatial tokens. CLS or global-mean pooling consistently loses to spatial features for control. Among spatial aggregators, learned-query attention pooling (a Perceiver-style resampler) has the strongest recent ablation evidence: 97.0% vs 83.2% with all raw tokens, for DINOv2-S. Spatial softmax is the standard for CNNs (Diffusion Policy, Levine et al.) but lacks an isolated ablation in the sources found. A 4x8 average grid is a reasonable middle ground. The lateral resolution it gives (8 columns over a wide fisheye) is the main thing to check against how precisely pole positions must be located.

### Cited Findings
- **Spatial tokens beat CLS** for every transformer model tested, both off-the-shelf VFMs and MVP/VC-1, and the gap grows with scale when CLS is used. Theia's protocol compresses spatial tokens with a 3-layer CNN before the MLP head. — [Theia, arXiv 2407.20179](https://arxiv.org/html/2407.20179v2)
- **Attention pooling (DINOv2 ViT-S/14, 224px, 16x16 = 256 tokens per view):**
  - Feeding all 256 projected patch tokens: 83.2% LIBERO success.
  - Learned-query cross-attention resampler down to 48 tokens: **97.0%**.
  - Adding a variational information bottleneck dropped performance to 75.9% (resampler) and 77.8% (all tokens).
  - Pooled grids were not tested. — [arXiv 2610.08183](https://arxiv.org/html/2610.08183)
- **Spatial softmax:** Diffusion Policy replaces global average pooling in ResNet-18 with spatial softmax "to maintain spatial information" and uses GroupNorm instead of BatchNorm, for stability with EMA. It reports no isolated ablation. — [arXiv 2303.04137](https://arxiv.org/html/2303.04137)
- Spatial softmax as feature-point extraction (expected 2D keypoint per channel) originates in end-to-end visuomotor policies. — [Levine et al., "End-to-End Training of Deep Visuomotor Policies", arXiv 1504.00702](https://arxiv.org/abs/1504.00702)

### Inferences
- For the user's 140x252 input, a 14px patch gives a 10x18 token grid. Pooling to 4x8 means each cell covers about 2.5x2.25 patches, about 35x31 px.
  - Lateral pole position is then quantised to 8 bins, interpolated by the soft content of each cell. The linear probe shows this is decodable, but finer lateral resolution may help near-field precision.
  - Cheap ablations: (a) the full 10x18 grid with a small conv or attention-pool head; (b) attention pooling with 16–48 learned queries; (c) spatial-softmax keypoints computed on the DINOv2 patch-feature map, after a 1x1 conv down to K channels.
- Attention pooling also lets the model learn to ignore the static prop-guard cells and RF-glitch artifacts. Fixed average pooling cannot.
- FiLM conditioning (e.g. on drone state or a course-phase token) can be added to the conv/attention head. No ablation was found for this use case.

### Gaps
- No direct ablation was found comparing grid average-pooling vs spatial softmax vs attention pooling on frozen ViT features for control.
- No source quantifies the spatial resolution needed for lateral obstacle localisation in drone IL.
- FiLM-specific evidence for single-task visuomotor drone control was not found.

## Q4. Which augmentations matter for IL? (random shift/crop, colour jitter, flip+mirror, mask-based recolour or distractors, colour robustness)

### Takeaway
Random shift/crop is the single most reliably helpful augmentation for pixel-based control, and it is standard in DrQ, RAD, Hansen's LfS, Dasari and Diffusion Policy. Augmentation is what makes small-data training work: Hansen's LfS went from 22 to 75 on Adroit Pen. For appearance shifts (colour or background), targeted appearance augmentation beats frozen pretrained features: colour jitter gave 53.1 vs 37.2 for the best pretrained encoder on random colours. Mask-based compositing (GreenAug) beats generic CV augmentation by 29% and generative augmentation by 21%. The user's HSV-mask pole recolour is the same kind of method as GreenAug or CACTI-style visual augmentation, and is the right tool for the novel-pole-colour risk.

### Cited Findings
- **Hansen et al.:**
  - Augmentation was the dominant factor for LfS: Adroit Pen went from 22.0 to 74.8, Relocate from 16.9 to 51.4, and Real Pick from 25% to 55%.
  - DMControl generalisation under random colours: LfS with colour jitter scored 53.1, LfS with random overlay 39.3, best pretrained 37.2.
  - Under video backgrounds: colour jitter 33.0, random overlay 46.6, best pretrained 9.2. — [arXiv 2212.05749](https://arxiv.org/html/2212.05749)
- **Dasari et al.** use random crop plus random blur during end-to-end training. — [arXiv 2310.09289](https://arxiv.org/html/2310.09289)
- **RAD (Laskin et al. 2020):** simple augmentations, chiefly random crop/translate, made pixel-based RL competitive with state-based RL on DMControl. — [RAD, arXiv 2004.14990](https://arxiv.org/abs/2004.14990)
- **DrQ (Kostrikov et al. 2020):** random-shift image augmentation (pad and random crop) regularises value learning from pixels. — [DrQ, arXiv 2004.13649](https://arxiv.org/abs/2004.13649)
- **GreenAug (2024):** chroma-key the green-screened background and composite random textures, generative inpaints or a learned mask. Over 850 training demos and 8.2k evaluation episodes. It beat no augmentation by 65%, standard CV augmentation by 29% and generative augmentation by 21%. — [GreenAug, arXiv 2407.07868](https://arxiv.org/html/2407.07868v2); [project page](https://greenaug.github.io)
- **GenAug:** text-to-image edits change object textures and shapes and add distractors and backgrounds. It reports a 40% improvement in generalisation to novel scenes and objects on real manipulation. — [GenAug, arXiv 2302.06671](https://arxiv.org/pdf/2302.06671)
- **ROSIE:** localises regions, then inpaints with Imagen Editor to make semantically new data for RT-1. It improved OOD robustness. — [ROSIE, arXiv 2302.11550](https://arxiv.org/pdf/2302.11550)
- **CACTI:** separates "visual" augmentation (object texture, lighting) from "semantic" augmentation (layout, added objects). It uses diffusion inpainting with manually provided masks. — [CACTI, arXiv 2212.05711](https://arxiv.org/pdf/2212.05711)
- **Augmentation strength matters at the pretraining level too:** Burns et al. found that DINO's and MoCo's extensive augmentations, not the pretraining data domain, drove OOD robustness. — [arXiv 2312.12444](https://arxiv.org/html/2312.12444)
- **Horizontal flip with action mirroring:** a common practice in driving BC (flip the frame and negate steering) to balance turn directions. One 2024 driving BC study found augmentation did not help and collected more data instead. — [Behavioral Cloning Models Reality Check, arXiv 2409.07218](https://arxiv.org/pdf/2409.07218); [navoshta/behavioral-cloning](https://github.com/navoshta/behavioral-cloning)

### Inferences
- **Missing from the user's stack: random shift/crop.** The current stack has roll but no translation. The evidence base (RAD, DrQ, Hansen, Dasari, Diffusion Policy) says random shift (e.g. pad 4–8 px then crop, or a 90% random crop resized back) is the highest-value generic augmentation. It is also cheap on GPU.
  - Caveat: for a fixed forward camera, horizontal shift changes the apparent bearing of poles. Keep shifts small (a few pixels, or ≤ 1 patch), or apply only vertical shift plus scale jitter.
- **Pole recolour at p=1.0:** this forces the policy never to rely on pole hue, which is what you want for an unknown test colour.
  - Risks: masks that leak (backgrounds partly recoloured) or miss (pole edges keep their original hue).
  - Fix: sample the recolour hue across the full wheel, including achromatic white, black and grey. A white or grey pole has low saturation, so hue rotation alone will not cover it.
  - Also randomise saturation and value of the pole, and occasionally texture it with stripes or tape.
- **Generative augmentation (GenAug/ROSIE style)** costs a diffusion inpaint per frame; 25k frames at roughly 1–5 s per frame on a consumer GPU means hours to days. The user already has HSV masks, so the cheaper and arguably better path is GreenAug-style compositing: random textures or colours inside the pole masks, plus random textures in the *background* outside the masks. This needs no generative model.
- **RF glitch frames:** add a synthetic analog-glitch augmentation at low probability (horizontal tearing, line dropout, colour-burst loss, snow). Alternatively, detect and drop glitch frames at inference by holding the last action chunk. Either is arguably more relevant than JPEG for analog video.

### Gaps
- No ablation numbers were found for Diffusion Policy's exact crop parameters; they are in its Appendix A.3, which was not read.
- No source reports quantitative robustness to *novel target-object colours* specifically, as opposed to background or distractor colour, for IL.
- No drone-specific augmentation ablations were found.

## Q5. Risks: flip on asymmetric scenes, over-augmentation on small data, test-time augmentation

### Takeaway
Flip with action mirroring is valid only if the scene, the dynamics and the camera mounting are left-right symmetric and the *task* is mirror-invariant. A slalom course with a fixed handedness ("pass the first pole on its left") breaks the last condition unless the policy is told which side to take, or the course itself is mirrored. Over-augmentation is a documented risk at small data. Augmentation without matching capacity or LR can hurt, and simulation metrics do not reliably reveal it. Test-time augmentation is not standard in visuomotor IL, and no found evidence supports it.

### Cited Findings
- Fine-tuning *without* augmentation dropped performance below frozen (MVP 44.0 to 18.7; R3M 64.0 to 55.5). Augmentation recovered it for ResNets but not for the ViT (MVP 31.1). Augmentation and optimisation interact. — [arXiv 2212.05749](https://arxiv.org/html/2212.05749)
- Policy dropout helped real-world robustness but often hurt simulation scores. Sim vs real R² was only 32%, so sim cannot be trusted to tune regularisation strength. — [arXiv 2310.09289](https://arxiv.org/html/2310.09289)
- Adding a variational information bottleneck (a stronger regulariser) hurt DINOv2-S policies, 97.0% to 75.9%. — [arXiv 2610.08183](https://arxiv.org/html/2610.08183)
- Driving BC flips and negates steering to balance left and right turns. Its benefit was not universal; one study removed augmentation and collected more data instead. — [arXiv 2409.07218](https://arxiv.org/pdf/2409.07218)

### Inferences
- **Flip-specific risks for this setup:**
  1. **Slalom handedness.** If demos always weave in a given order (e.g. first pole passed on the left), mirrored frames teach the opposite choice for the same scene. The policy then sees conflicting labels, or learns a 50/50 multimodal action, which flow matching can represent but which may cause dithering. Mitigation: give a "next pass side" conditioning token (flipped together with the image), or verify that the demos already contain both handednesses.
  2. **Camera and prop-guard asymmetry.** If the FPV camera is mounted off-centre, or the prop guards appear asymmetrically, a flipped frame shows a geometry that never occurs at test time. Cropping or masking the guards reduces this.
  3. **Action mirroring must be complete.** Negate lateral velocity or roll, yaw rate, and any lateral-position state input. Keep forward, thrust and pitch unchanged. Any IMU or state inputs must be mirrored consistently.
  4. **Fisheye distortion is symmetric**, so it is fine, provided the optical centre is centred in the crop.
- **Over-augmentation:** with p=1.0 recolour, plus flip, photometric, blur, noise and JPEG all on, the effective training distribution may diverge from the clean test distribution. Run an ablation removing one augmentation family at a time, evaluated on held-out *real* trials, not just sim, given the R²=32% finding.
  - A common heuristic (unverified in the sources found) is to apply each augmentation with p < 1 so that some clean frames remain, except when the invariance is required (pole colour).
- **Test-time augmentation:** not recommended for closed-loop 20 Hz control, because of latency and possible action averaging across modes. No supporting evidence was found.

### Gaps
- No paper found quantifies flip-with-mirroring for drones or slalom-type tasks.
- No systematic "over-augmentation curve" was found for IL at ~25k frames.
- Test-time augmentation for visuomotor IL was not found in the literature searched.

# Pole map and extra data: simulator results (2026-12-17)

Three new checkpoints were compared with the old pole-flow model. All training used real recorded flights only;
the simulator was used for evaluation only.

| Checkpoint | Trained on |
|---|---|
| `checkpoints/pole-flow` (old, unchanged) | 80 of our flights |
| `checkpoints/pole-flow-extra-data` | 80 of ours + 14 shared flights (`trial_255_shared`–`trial_268_shared`), same augmentation |
| `checkpoints/pole-flow-extra-data-map` | the same 94, and the model also gets the 3 nearest remembered poles (`pole_map.py`), including ones out of view |

## Recorded held-out flights (3 trainings each, all 14 shared flights included)

| | Without map | With map |
|---|---|---|
| Command error (m/s) | 0.0748–0.0759 | 0.0736–0.0742 |
| Direction correct when the pilot pressed | 75.4–77.0% | 77.1–78.6% |
| Full-strength dodges | 17.5–18.3% | 18.0–19.2% |

The shared flights alone added about 1–2 points of direction; the map added about 1–2 more.

## Simulator, 20 new flights each (seeds 100–104, 10 cm safety filter)

| In goal | Pole-map model | Old model | Rule |
|---|---|---|---|
| No poles | 5/5 | 5/5 | 5/5 |
| Centre pole | 5/5 | 5/5 | 5/5 |
| Slalom | **0/5** | **0/5** | 5/5 |
| Mirrored slalom | 4/5 | 4/5 | 5/5 |
| Total | 14/20 | 14/20 | **20/20** |
| Average distance off centre at landing (courses with poles) | 18 cm | 24 cm | 2 cm |

No flight touched a pole or timed out. An earlier 12-flight run (seeds 0–2) gave the pole-map model 11/12;
the 20-flight run shows most of that lead was luck.

![Where each flight landed](sim_slalom_landings.png)

![Pole-map model on the slalom, from its own camera](sim_slalom_video_frames.jpg)

On the slalom, the learned models swing wide around the first poles (the pole-map model reached 0.69 m
right of centre at 1.6 m forward) and do not come back far enough before landing (27–38 cm off centre; the
goal edge is at 25 cm). The rule steers back to the centre line after each pole.

## Recommendation

- Next real flight: the rule with the safety filter (32/32 in the simulator across both runs).
- To keep a learned flight: let the model fly the passes and the rule bring the drone back to the centre
  once the path is clear. That needs no new data or training.

Videos of the pole-map model (seed 100, one per course, with the safety filter): `sim_videos_pole_map/`.
Per-flight results: `runs/simulation/pole-map-eval/` (git-ignored).

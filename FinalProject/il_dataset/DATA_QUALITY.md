# Dataset quality

**Status (2026-12-12):** all **91** trials in `il_dataset/` are clean. Trials **69–91** are new
**red-pole** demos recorded on 2026-12-12 (crop 110, receiver on its normal video screen). They
**reuse the numbers 69–80** of the deleted pink-pole trials described below; they are different
flights. [`quarantine.json`](quarantine.json) was regenerated over all 91 trials and quarantines none.

- Train with [`split_clean91.json`](split_clean91.json): the `split_clean68.json` assignments for
  trials 1–68, plus red trials 72, 80, 88 in val, 75, 83, 91 in test and the other 17 in train
  (71 train, 10 val, 10 test).
- Red-pole masks for 69–91 come from the HSV `red` preset in `augmentation/augment.py`
  (`python augment.py masks <trial dirs> --color red`), not from SAM. They were checked by eye on
  sample frames, including close-up, pink-tinted and shaded poles.
- `check_overlay.py` flags 0–11 frames per red trial. These are close-ups of the lime/yellow end
  wall during landing and single-frame analog glitches, not the receiver overlay. They stay in.

## Shared trials 255-268 (`trial_NNN_shared`, added 2026-12-17)

14 demos (5,172 frames) from `share.zip`, recorded by someone else in a different room (white end wall,
dark blue wall base). Folder number = original number + 200 (`trial_55` -> `trial_255_shared`), because
55-68 are already our own trials. `metadata.json` is unchanged and still holds the recorder's own number.

- Crop 110, about 17 Hz, same speeds and action format as ours. No frequency-scan overlay.
- **Courses mix blue and red/pink poles.** A single-colour mask misses real poles, so `masks/` and
  `pole_features.npy` come from `python mixed_masks.py il_dataset/trial_*_shared` (one wide blue-to-red
  range; only tall shapes that reach the top of the image are kept). `pole_color.txt` says `mixed`.
- A few frames with analog colour glitches still have wrong masks (for example 257 frame 72).
- **Trial 264:** yaw was about 115 deg for the whole flight, so its logged x/y are rotated relative to
  the course. The log is unchanged; `pole_map.track_positions` turns the positions back when loading
  (correlation of sideways speed with the commands: -0.46 before, 0.86 after).

## Old pink-pole trials 69–80 (deleted 2026-12-09)

Trials **69–80** from commit `061d0e43` were **deleted** from `il_dataset/`. To inspect them, restore
them with `git checkout 798644a1 -- il_dataset/trial_69` (and so on). Don't train on them. Restoring
them now would overwrite the new red trials with the same numbers.

## What was wrong with the old trials 69–80

The 12 pink-pole flights added in commit `061d0e43` ("New Videos", 2026-12-05) were recorded
while the 5.8 GHz receiver was on its **frequency-scan / band-calibration screen**. The receiver
burned that screen's graphics into **every frame (3,477 of 3,477)**:

- a yellow spectrum histogram with a horizontal baseline across the lower half of the image,
- a magenta channel marker,
- a yellow `100%  5691MHz  100%` header in the top rows.

These trials also have a stronger green colour cast than trials 01–68: green minus mean red/blue
is about 28 against about 15.

The overlay sits in nearly the same pixels in all 12 trials (IoU ≈ 0.99 against trial 69). It
covers about 11% of each image and reaches row 300 of 400. The existing 110-row training crop
does **not** remove it.

| Trials | Source | Crop | Overlay frames | Use for training |
| --- | --- | ---: | ---: | --- |
| 01–38 | staff import, blue poles | 110 | 0 | yes |
| 39–68 | team, blue poles | 80 | 0 | yes |
| 69–80 | team, pink poles (`061d0e43`) | 80 | **all** | **no** |

The detector does not flag trials 38 or 39. Trial 39 is where the recording crop changes from 110
to 80. The data loader already handles that change by cropping every trial to 110.

## Why it matters

- These are the **only pink-pole demos**. The overlay is perfectly correlated with pink poles, so
  the model can learn "yellow histogram → pink-pole behaviour" instead of looking at the poles.
  On demo day the different-colour flight will have no overlay.
- In flight, the policy never sees the histogram, so these frames are off-distribution input.
- `checkpoints/flow-real80` used them: trials 69–74, 76, 77, 79 and 80 are in its **train**
  split, 78 is in **val** and 75 is in **test**. Its README results include trial 75. Treat
  `flow-real80` and anything trained with `--split checkpoints/flow-real80/split.json` as
  contaminated. The earlier `flow-setup` and `flow-dinov2` checkpoints used only trials 1–68,
  so they are unaffected.
- The SAM pink-pole masks for 69–80 (commit `798644a1`) were computed on overlaid frames. Check
  them before reusing them.

## How to train on the clean data

Use [`split_clean68.json`](split_clean68.json), which keeps the `flow-real80` assignments for
trials 1–68 (54 train, 7 val, 7 test):

```sh
python train.py --split il_dataset/split_clean68.json --encoder dinov2 --epochs 6 --workers 2 --out runs/flow-clean68
```

Do not use `checkpoints/flow-real80/split.json`: its trials 69–80 are the old pink flights, and
those numbers now load the new red trials instead.

Before you copy a new demo into `il_dataset/`, run `python check_overlay.py <demo folder> --no-write`,
then cache its pole masks.

## Minor: isolated analog glitch frames (kept)

The detector flags 1–2 frames in trials 04, 05, 07, 09, 10, 12, 20, 58 and 62. These are
single-frame analog RF dropouts with scrambled colours. The same dropouts happen during live
flight, so these trials stay in the training set. Trial 68's flagged frame is a false positive on
the lime end wall.

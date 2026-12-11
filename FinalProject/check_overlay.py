"""Flag demo frames that contain the receiver's frequency-scan overlay.

When the 5.8 GHz receiver is left on its band-scan screen, it burns a yellow
spectrum histogram, a magenta channel marker and a `100%  5691MHz  100%` header
into every frame it outputs. Those frames show the course through a large,
static yellow graphic that never appears in flight. Trials 69-80 were recorded
this way (see il_dataset/DATA_QUALITY.md).

    python check_overlay.py                      # scan il_dataset/, write il_dataset/quarantine.json
    python check_overlay.py imitation_data/trial_81 --no-write   # check one new demo
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# A frame is flagged when this share of its pixels is overlay yellow. Clean
# frames from trials 01-68 measure 0.000 at the median and at most 0.003 at the
# 95th percentile, while the scan overlay measures 0.112 on every frame.
YELLOW_THRESHOLD = 0.03
# A trial is quarantined when this share of its frames is flagged.
TRIAL_THRESHOLD = 0.05


def overlay_fraction(path):
    image = cv2.imread(str(path))
    if image is None:
        return None
    image = cv2.resize(image, (160, image.shape[0] // 4), interpolation=cv2.INTER_NEAREST).astype(int)
    b, g, r = image[..., 0], image[..., 1], image[..., 2]
    yellow = (b < 90) & (g > 200) & (r > 200) & (np.abs(g - r) < 45)
    return float(yellow.mean())


def check_trial(trial_dir):
    frames = sorted((trial_dir / "images").glob("*.jpg"))
    fractions = [overlay_fraction(f) for f in frames]
    unreadable = [f.name for f, x in zip(frames, fractions) if x is None]
    flagged = [f.name for f, x in zip(frames, fractions) if x is not None and x > YELLOW_THRESHOLD]
    share = len(flagged) / max(len(frames), 1)
    return {
        "trial": trial_dir.name,
        "frames": len(frames),
        "flagged_frames": len(flagged),
        "flagged_share": round(share, 4),
        "unreadable_frames": unreadable,
        "first_flagged": flagged[0] if flagged else None,
        "quarantine": share > TRIAL_THRESHOLD or bool(unreadable),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default="il_dataset",
                        help="a dataset folder of trial_XX/ demos, or one trial folder")
    parser.add_argument("--no-write", action="store_true", help="print only, don't write quarantine.json")
    args = parser.parse_args()

    root = Path(args.path)
    trials = [root] if (root / "images").is_dir() else sorted(p for p in root.glob("trial_*") if p.is_dir())
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(check_trial, trials))

    for row in rows:
        mark = "QUARANTINE" if row["quarantine"] else "ok"
        print(f"{row['trial']}: {row['flagged_frames']}/{row['frames']} overlay frames  {mark}")
    bad = [int(r["trial"].split("_")[1]) for r in rows if r["quarantine"]]
    print(f"\nQuarantined trials: {bad or 'none'}")

    if not args.no_write and not (root / "images").is_dir():
        out = root / "quarantine.json"
        out.write_text(json.dumps({
            "reason": "receiver frequency-scan overlay burned into the camera frames; see DATA_QUALITY.md",
            "yellow_threshold": YELLOW_THRESHOLD,
            "trial_threshold": TRIAL_THRESHOLD,
            "quarantined_trials": bad,
            "per_trial": rows,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()

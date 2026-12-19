"""Why does the RGB student crash where the teacher does not? Fly the 'center' and 'slalom'
layouts with the STUDENT in control and record, every tick, the teacher's action for the
same state, the student's action, and the camera image. Saves a strip of images with both
actions written on them, plus the per-tick numbers.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python sim2real/diag_student.py --student runs/rgb-student/student_9.pt
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import render as Rn  # noqa: E402
from distill_rgb import RGBWorlds, Student  # noqa: E402
from train_smw import Policy  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="runs/smw-depth/ckpt_03000.pt")
    ap.add_argument("--student", required=True)
    ap.add_argument("--no-hist", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    Student.no_hist = args.no_hist
    teacher = Policy().to(dev).eval()
    teacher.load_state_dict(torch.load(args.teacher, map_location=dev)["policy"])
    student = Student().to(dev).eval()
    student.load_state_dict(torch.load(args.student, map_location=dev)["student"])
    R = Rn.Renderer(4, device_id=1)
    out = Path("sim2real/diag")
    out.mkdir(exist_ok=True)
    report = {}
    for layout in ("center", "slalom"):
        w = RGBWorlds(1, dev, 7, R, layout)
        w.looks["pole"][:] = (0.08, 0.20, 0.82)          # the course's blue poles, plain lighting
        w.looks["light"][:] = 0.8
        rows, tiles = [], []
        with torch.no_grad():
            for t in range(220):
                obs, img, prop = w.observe()
                a_t, a_s = teacher(obs)[0], student(img, prop)[0]
                ev = w.env.sim.step(a_s[None])
                p = w.env.sim.pos[0]
                rows.append(dict(t=t, x=float(p[0]), y=float(p[1]), teacher=a_t.tolist(), student=a_s.tolist(),
                                 hit=bool(ev["hit_pole"][0] | ev["hit_wall"][0])))
                if t % 10 == 0:
                    tile = cv2.resize(img[0].cpu().numpy(), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)[..., ::-1].copy()
                    cv2.putText(tile, f"x {p[0]:.2f} y {p[1]:+.2f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1)
                    cv2.putText(tile, f"T vy {a_t[1]:+.2f}  S vy {a_s[1]:+.2f}", (3, 140), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 0), 1)
                    tiles.append(tile)
                if rows[-1]["hit"] or p[0] > 2.5:
                    break
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0)
        cv2.imwrite(str(out / f"{layout}.png"), grid)
        report[layout] = rows
        print(layout, "end", rows[-1])
        for r in rows[::5]:
            print(f"  t {r['t']:3d} x {r['x']:.2f} y {r['y']:+.3f}  teacher vy {r['teacher'][1]:+.3f}  student vy {r['student'][1]:+.3f}")
    (out / "rows.json").write_text(json.dumps(report))
    R.close()


if __name__ == "__main__":
    main()

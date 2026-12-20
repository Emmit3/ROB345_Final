"""Sim demonstration generation (sim_training/generate.py `fly_one`) into a temp dir, and loading the
result with pole_flow's loader. Nothing is written to sim_training/data or il_dataset.

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_generate -v
"""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim_training.tests._pool import pmap

ROOT = Path(__file__).resolve().parents[2]
# (trial index, seed): seeds of trials 1 and 2 of the default `--seed 100000` run, plus 100008 whose
# layout is "empty" (no poles)
FLIGHTS = ((1, 100000), (2, 100001), (3, 100008))
EMPTY_INDEX = 3
LOG_KEYS = {"timestep", "timestamp", "image_path", "state", "action"}
STATE_KEYS = {"x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw"}


def _fly(args):
    from sim_training.generate import fly_one
    return fly_one(args)


def _strict_json(text):
    def bad(c):
        raise ValueError(f"non-standard JSON constant {c}")
    return json.loads(text, parse_constant=bad)


class TestGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="sim_generate_test_"))
        jobs = [(i, s, str(cls.tmp), None, False) for i, s in FLIGHTS]
        cls.returns = pmap(_fly, jobs)
        cls.dirs = {i: cls.tmp / f"trial_{i:02d}" for i, _ in FLIGHTS}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def load(self, i):
        d = self.dirs[i]
        log = json.loads((d / "data_log.json").read_text())
        feats = np.load(d / "pole_features.npy")
        meta = json.loads((d / "metadata.json").read_text())
        return log, feats, meta

    def test_files_exist(self):
        for i, d in self.dirs.items():
            for f in ("data_log.json", "pole_features.npy", "metadata.json"):
                self.assertTrue((d / f).is_file(), f"{d.name}/{f}")
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), [f"trial_{i:02d}" for i, _ in FLIGHTS])

    def test_return_value(self):
        for (i, _), (ri, outcome, n) in zip(FLIGHTS, self.returns):
            self.assertFalse(str(outcome).startswith("error"), f"fly_one swallowed an exception: {outcome}")
            log, _, meta = self.load(i)
            self.assertEqual(ri, i)
            self.assertEqual(outcome, meta["outcome"])
            self.assertEqual(n, len(log))

    def test_features_shape_dtype_finite(self):
        for i in self.dirs:
            log, feats, meta = self.load(i)
            with self.subTest(trial=i):
                self.assertEqual(feats.dtype, np.float32)
                self.assertEqual(feats.shape, (len(log), 32))
                self.assertTrue(np.isfinite(feats).all())
                self.assertGreaterEqual(feats.min(), 0.0)
                self.assertLessEqual(feats.max(), 1.0)
                self.assertEqual(meta["frames"], len(log))
                self.assertGreater(len(log), 50)

    def test_features_see_poles(self):
        for i in self.dirs:
            _, feats, meta = self.load(i)
            if meta["layout"]:
                self.assertGreater((feats[:, :16].sum(1) > 0).mean(), 0.1)

    def test_data_log_fields_match_il_dataset(self):
        ref_keys, ref_state = LOG_KEYS, STATE_KEYS
        real = ROOT / "il_dataset" / "trial_100" / "data_log.json"
        if real.exists():                                    # read-only reference from a real demo
            e = json.loads(real.read_text())[0]
            ref_keys, ref_state = set(e), set(e["state"])
        for i in self.dirs:
            log, _, _ = self.load(i)
            with self.subTest(trial=i):
                for k, e in enumerate(log):
                    self.assertEqual(set(e), ref_keys)
                    self.assertEqual(set(e["state"]), ref_state)
                    self.assertEqual(e["timestep"], k)
                    self.assertEqual(len(e["action"]), 4)
                    self.assertTrue(all(math.isfinite(v) for v in e["state"].values()))
                ts = [e["timestamp"] for e in log]
                self.assertTrue(all(b > a for a, b in zip(ts, ts[1:])))
                self.assertEqual(log[0]["state"]["x"], 0.0)
                self.assertEqual(log[0]["state"]["y"], 0.0)

    def test_actions_are_keyboard_commands(self):
        keys = {(vx, vy) for vx in (0.0, 0.2) for vy in (0.0, 0.2, -0.2)}
        for i in self.dirs:
            log, _, _ = self.load(i)
            self.assertTrue({(e["action"][0], e["action"][1]) for e in log} <= keys)
            self.assertTrue(all(e["action"][2:] == [0.0, 0.0] for e in log))

    def test_outcomes(self):
        for i in self.dirs:
            _, _, meta = self.load(i)
            self.assertIn(meta["outcome"], ("in_goal", "outside_goal"), f"trial {i}")
            self.assertEqual(meta["crop_top"], 110)
            self.assertEqual(meta["source"], "sim_training")

    def test_loads_with_pole_flow(self):
        import torch
        import pole_flow as pf
        trials = pf.all_trials(self.tmp)
        self.assertEqual(trials, [i for i, _ in FLIGHTS])
        hist, y, side, act, pole_map = pf.load_split(trials, self.tmp)
        n = hist.shape[0]
        self.assertGreater(n, 100)
        self.assertEqual(tuple(hist.shape), (n, len(pf.HISTORY) * 32))
        self.assertEqual(tuple(act.shape), (n, pf.HORIZON, 2))
        self.assertEqual(tuple(y.shape), (n,))
        self.assertEqual(tuple(side.shape), (n,))
        self.assertEqual(pole_map.shape[0], n)
        for t in (hist, y, act):
            self.assertTrue(torch.isfinite(t).all())
        self.assertLessEqual(float(act.abs().max()), 1.0 + 1e-6)
        self.assertAlmostEqual(float(act[..., 0].max()), 1.0, places=6)        # 0.2 m/s -> 1
        self.assertTrue(set(side.unique().tolist()) <= {-1, 0, 1})
        # each trial loads on its own too (pole_flow.load_trial)
        for i in trials:
            self.assertTrue(pf.load_trial(i, self.tmp))

    def test_metadata_is_strict_json(self):
        """metadata.json should be standard JSON (no Infinity/NaN), including courses with no poles."""
        for i in self.dirs:
            text = (self.dirs[i] / "metadata.json").read_text()
            meta = json.loads(text)
            with self.subTest(trial=i, layout=meta["motif"]):
                try:
                    _strict_json(text)
                except ValueError as e:
                    self.fail(f"{e}; min_clearance={meta['min_clearance']!r}, layout={meta['layout']}")

    def test_flow_scale_not_replaying_layout_stream(self):
        """fly_one seeds its own rng (flow scale, mask noise) with the same seed as SimCourse's rng, so
        the flow scale equals FLOW_SCALE mapped through the same uniform draw that picked the motif."""
        from sim_training.generate import FLOW_SCALE
        same = []
        for i, seed in FLIGHTS:
            _, _, meta = self.load(i)
            u_motif = np.random.default_rng(seed).random()       # random_layout's first draw picks the motif
            same.append(bool(np.isclose(meta["flow_scale"], FLOW_SCALE[0] + (FLOW_SCALE[1] - FLOW_SCALE[0]) * u_motif)))
        self.assertFalse(all(same), "flow_scale is a deterministic function of the layout-motif draw for every "
                                    f"flight {list(zip(FLIGHTS, same))}")


if __name__ == "__main__":
    unittest.main()

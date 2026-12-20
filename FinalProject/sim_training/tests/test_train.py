"""Real-trial split used by sim_training/train.py.

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_train -v
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import pole_flow as pf
from sim_training.train import real_trials

ROOT = Path(__file__).resolve().parents[2]


def fake_dataset(root, names):
    for n in names:
        d = Path(root) / n
        d.mkdir(parents=True)
        np.save(d / "pole_features.npy", np.zeros((1, 32), np.float32))


class TestRealTrials(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="train_split_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def check(self, data_dir):
        all_t = pf.all_trials(data_dir)
        train, val, test = real_trials(data_dir)
        held = set(pf.SPLIT["val"]) | set(pf.SPLIT["test"])
        self.assertEqual(set(train) & held, set(), "val/test trial in the train list")
        self.assertEqual(set(train) & set(val), set())
        self.assertEqual(set(train) & set(test), set())
        self.assertEqual(set(val) & set(test), set())
        self.assertEqual(val, [t for t in pf.SPLIT["val"] if t in all_t])
        self.assertEqual(test, [t for t in pf.SPLIT["test"] if t in all_t])
        self.assertEqual(sorted(train + val + test), sorted(all_t))
        return train, val, test

    def test_split_disjoint_on_synthetic_dataset(self):
        names = [f"trial_{i:02d}" for i in range(1, 106)] + ["trial_255_shared", "trial_256_shared"]
        fake_dataset(self.tmp, names)
        (self.tmp / "trial_200").mkdir()                     # no features -> not a trial
        (self.tmp / "notes").mkdir()
        train, val, test = self.check(self.tmp)
        self.assertNotIn(200, train)
        self.assertIn(255, train)
        self.assertEqual(len(val), len(set(pf.SPLIT["val"])))
        self.assertEqual(len(test), len(set(pf.SPLIT["test"])))

    def test_split_disjoint_on_partial_dataset(self):
        fake_dataset(self.tmp, ["trial_01", "trial_02", "trial_13", "trial_50", "trial_104"])
        train, val, test = self.check(self.tmp)
        self.assertEqual(train, [2, 50])
        self.assertEqual(val, [1])
        self.assertEqual(test, [13, 104])

    def test_shared_trial_with_held_out_number_stays_held_out(self):
        """A labelled folder (trial_14_shared) is trial 14 to pole_flow, a val trial: never trained on."""
        fake_dataset(self.tmp, ["trial_14_shared", "trial_20"])
        train, val, _ = real_trials(self.tmp)
        self.assertEqual(train, [20])
        self.assertEqual(val, [14])

    def test_split_lists_themselves_disjoint(self):
        self.assertEqual(set(pf.SPLIT["val"]) & set(pf.SPLIT["test"]), set())

    @unittest.skipUnless((ROOT / "il_dataset").is_dir(), "il_dataset not present")
    def test_split_disjoint_on_real_il_dataset(self):
        """Read-only: only lists folders of il_dataset."""
        train, val, test = self.check(ROOT / "il_dataset")
        self.assertGreater(len(train), 0)


if __name__ == "__main__":
    unittest.main()

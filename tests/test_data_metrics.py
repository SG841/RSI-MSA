import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis.paired import confusion_counts, paired_counts, scores_from_counts
from rsi.config import load_config
from rsi.data import _extract, _normalize, feature_dims, load_splits, make_synthetic, split_dir
from rsi.diagnostics import ablation_report, make_subsets, subset_report
from rsi.metrics import msa_metrics, objective


class MetricsTests(unittest.TestCase):
    def test_hand_computed(self):
        m = msa_metrics([0, 0, 1, -7], [-1, 0, 1, 2])
        self.assertAlmostEqual(m["mae"], 2.5)
        self.assertAlmostEqual(m["acc2_non0"], 2 / 3)
        self.assertAlmostEqual(m["f1_non0"], 2 / 3)
        self.assertAlmostEqual(m["acc2_has0"], 1 / 2)
        self.assertAlmostEqual(m["f1_has0"], 0.5)
        self.assertEqual(m["acc5"], 0.5)
        self.assertEqual(m["acc7"], 0.5)
        self.assertAlmostEqual(objective(m, "acc2_f1"), 200 / 3)
        self.assertEqual(objective(m, "neg_mae"), -250)
        self.assertEqual(objective(m, "corr"), 100 * m["corr"])

    def test_ties_and_clipping(self):
        m = msa_metrics([0.5, 1.5, 7, -7], [0, 2, 2, -3])
        self.assertEqual(m["acc5"], 1)
        self.assertEqual(m["acc7"], 0.75)
        self.assertAlmostEqual(msa_metrics([1, 1], [1, 2])["corr"], 0)
        self.assertEqual(msa_metrics([0, 1], [0, 0])["f1_non0"], 0)
        with self.assertRaises(FloatingPointError):
            msa_metrics([np.inf], [1])
        with self.assertRaises(ValueError):
            msa_metrics([1], [])

    def test_cluster_estimator_matches_sklearn(self):
        y = np.array([-2, -1, 0, 2, -3, 1, 1, 0.2, 1])
        pred = np.array([np.zeros(9), np.arange(9) - 4, y, np.ones(9)])
        group = [1, 1, 1, 2, 3, 3, 4, 4, 4]
        cells = confusion_counts(y, pred, group)
        expected = [objective(msa_metrics(p, y)) for p in pred]
        np.testing.assert_allclose(scores_from_counts(cells.sum(axis=0)), expected)
        self.assertEqual(paired_counts(cells, cells, 100)["high"], 0)
        pair = paired_counts(cells[:, 0:1], cells[:, 2:3], 2000)
        self.assertAlmostEqual(pair["delta"], expected[2] - expected[0])
        self.assertGreaterEqual(pair["low"], 0)


class DataTests(unittest.TestCase):
    def test_splits_are_physical(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.pkl"
            make_synthetic(path, small=True)
            # Even the very first search evaluation must work with both removed.
            path.rename(path.with_suffix(".unavailable"))
            test = split_dir(path) / "test.npz"
            test.rename(test.with_suffix(".unavailable"))
            with patch(
                "rsi.data.pickle.load", side_effect=AssertionError("No unpickle during search")
            ):
                data = load_splits(path)
            self.assertEqual(list(data), ["train", "valid"])
            self.assertEqual(
                feature_dims(data), {"text": 48, "audio": 5, "vision": 20, "seq_len": 12}
            )
            with (split_dir(path) / "valid.npz").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_splits(path)

    def test_mask_and_nonfinite_cleaning(self):
        a = np.array([[[0.0], [2.0], [0.0]], [[np.nan], [np.inf], [-np.inf]]])
        raw = {k: a for k in ("audio", "text", "vision")}
        raw.update(regression_labels=np.array([1, np.nan]), id=["abc$_$1", "abc$_$5"])
        part = _extract(raw)
        np.testing.assert_array_equal(part["mask"], [[1, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(part["group"], [0, 0])
        for key in ["audio", "text", "vision", "label"]:
            self.assertTrue(np.isfinite(part[key]).all())
        raw["text_bert"] = np.zeros((2, 3, 3))
        raw["text_bert"][1, 1, 2] = 1
        np.testing.assert_array_equal(_extract(raw)["mask"], [[1, 0, 0], [1, 0, 1]])

    def test_train_only_normalization(self):
        def part(x):
            return {
                k: np.array([x], dtype=float)[..., None] for k in ("audio", "vision", "text")
            } | {"mask": np.array([[1, 1, 0]])}

        data = _normalize({"train": part([0, 2, 999]), "valid": part([2, 100, -300])})
        np.testing.assert_allclose(data["valid"]["audio"].ravel(), [1 / 1.000001, 10, -10])
        np.testing.assert_array_equal(data["valid"]["text"].ravel(), [2, 100, -300])

    def test_subsets_and_ablation(self):
        y = np.array([-1, 1, 0, 2, -2, 0.5, -0.1])
        subsets = make_subsets({"label": y}, {"text": -y, "nonverbal": y})
        self.assertEqual(subsets["text_misleading"].sum(), 6)
        self.assertNotIn("weak_|y|<1", subset_report(y, y, subsets))
        report = ablation_report(y, {"text": -y}, y)
        self.assertEqual(report["drop_text"]["delta_acc2"], 1)
        self.assertGreater(report["drop_text"]["delta_mae"], 0)

    def test_invalid_config(self):
        for arg in (
            "exp_name=../escape",
            "eval.seeds=[0,0]",
            "loop.parent_tau=0",
            "meta.every=0",
            "meta.stale_decay=1.1",
            "meta.enabled=typo",
            "eval.seeds=[]",
            "loop.nonesuch=1",
        ):
            with self.subTest(arg=arg), self.assertRaises((KeyError, ValueError)):
                load_config(overrides=[arg])
        cfg = load_config(
            overrides=["eval.seeds=[21,22]", "loop.accept_k=1e-3", "llm.extra_body.top_p=0.8"]
        )
        self.assertEqual(cfg["loop"]["accept_k"], 0.001)
        self.assertEqual(cfg["llm"]["extra_body"]["top_p"], 0.8)


if __name__ == "__main__":
    unittest.main()

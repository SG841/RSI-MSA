"""The paper's short verification path, including failures on altered evidence."""

import json
import unittest

from scripts.verify_loop import PROBE, RUN, digest, gate, records, score, verify


class Scores(unittest.TestCase):
    def test_weighted_f1_excludes_neutral_clips_and_deletes_whole_videos(self):
        y = [0, 1, 1, 1, -1]
        p = [-1, 1, 1, -1, -1]
        g = [0, 0, 1, 2, 3]
        expected = 50 * (3 / 4 + (3 * 4 / 5 + 2 / 3) / 4)
        self.assertAlmostEqual(score(y, p, g), expected)
        self.assertEqual(score(y, p, g, omit=2), 100)
        self.assertEqual(score([0], [-1], [0]), 0)

    def test_strict_gate_and_repeated_predictions(self):
        y = [-0.5, 0.5, -1, 1]
        cfg = dict(
            accept_k=0.65,
            accept_min_delta=0.2,
            pilot_size=1,
            max_mae_increase=0.05,
            min_weak_net=-3,
            min_video_fraction=0.8,
        )

        def trial(sign):
            return dict(
                loaded_splits=["train", "valid"],
                seeds=[1, 2],
                source_sha256="example",
                valid_labels=y,
                valid_groups=[1, 1, 2, 2],
                per_seed=[dict(seed=i, valid_pred=[sign * v for v in y]) for i in (1, 2)],
            )

        a, b = trial(-1), trial(1)
        self.assertEqual(gate(a, b, [], cfg)["status"], "accepted")
        self.assertEqual(gate(a, b, [[y, y]], cfg)["status"], "rejected")
        self.assertEqual(gate(a, b, [], cfg | {"accept_min_delta": 100})["status"], "rejected")


class RecordedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = records()

    def test_real_window_is_verified_from_archive(self):
        output = "\n".join(verify(self.files))
        for text in (
            "#15 ← #3",
            "#16 ← #1",
            "84.975 → 85.357",
            "门槛 0.200  accepted",
            "#17 ← #16",
            "E12 83.486",
            "E46 84.771",
            "+1.284",
        ):
            self.assertIn(text, output)

    def test_altered_prediction_artifact_is_rejected(self):
        key = RUN + "nodes/0016/eval.json"
        with self.assertRaisesRegex(ValueError, "#16 eval.json"):
            verify(self.files | {key: b"{}"})

    def test_strategy_cannot_be_replaced_by_the_initial_text(self):
        files = self.files | {RUN + "strategies/v3.md": self.files[RUN + "strategies/v0.md"]}
        with self.assertRaisesRegex(ValueError, "rewritten policy"):
            verify(files)

    def test_paired_request_cannot_change_the_seed_even_with_a_matching_hash(self):
        key = PROBE + "requests/s3_16_initial.json"
        req = json.loads(self.files[key])
        req["seed"] += 1
        new = json.dumps(req).encode()
        report = PROBE + "report.json"
        updated = self.files[report].replace(digest(self.files[key]).encode(), digest(new).encode())
        with self.assertRaisesRegex(ValueError, "only policy may differ"):
            verify(self.files | {key: new, report: updated})

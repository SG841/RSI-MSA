"""对同一条实测轨迹做正向复核和反向检查。"""

import json
import unittest

from scripts import proposal, scoring
from scripts.strategy import strategies
from scripts.verify_loop import records, replay, terminal


class LoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = next(files for seed, files in records() if seed == 1)
        cls.nodes, cls.path = replay(1, cls.files)

    def test_lineage(self):
        self.assertEqual(self.path, [0, 1, 4, 7])
        self.assertEqual(self.nodes[8]["parent_id"], 7)
        self.assertEqual(self.nodes[9]["feedback"]["blocked"], ["weak"])
        start, end = terminal(self.files, self.path[-1])
        self.assertAlmostEqual(end - start, 3.643643, places=6)

    def test_altered_decision(self):
        nodes = [dict(n) for n in self.nodes]
        nodes[5]["status"] = "accepted"
        with self.assertRaises(ValueError):
            list(strategies(self.files, nodes))

    def test_old_policy_cannot_explain_new_request(self):
        data = json.loads(self.files["nodes/0004/eval.json"])
        messages = json.loads(self.files["nodes/0007/exchanges.json"])
        old = self.files["strategies/v0.md"].decode()
        with self.assertRaises(ValueError):
            proposal.propose(
                self.nodes[4], data, self.nodes[1:7], old, data["recipe_config"], messages
            )

    def test_changed_prediction(self):
        data = json.loads(self.files["nodes/0007/eval.json"])
        i = next(i for i, y in enumerate(data["valid_labels"]) if y)
        row = data["per_seed"][0]["valid_pred"]
        row[i] = -1 if row[i] > 0 else 1
        with self.assertRaises(ValueError):
            scoring.validate(data)

    def test_unselected_endpoint(self):
        with self.assertRaises(ValueError):
            terminal(self.files, 4)


if __name__ == "__main__":
    unittest.main()

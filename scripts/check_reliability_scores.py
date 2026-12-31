"""Check raw test pairs directly, without using the project's scoring or bootstrap code."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def accuracy_f1(predictions, labels, weights):
    """Resample actual clips and reconstruct F1 from weighted precision and recall."""
    n = weights.sum(axis=1, keepdims=True)
    correct = weights @ (predictions == labels).T
    pos = weights @ labels[:, None]
    negatives = n - pos
    positive_predictions = weights @ predictions.T
    tp = weights @ (predictions & labels).T
    tn = correct - tp

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)

    def harmonic(a, b):
        return div(2 * a * b, a + b)

    f1_pos = harmonic(div(tp, positive_predictions), div(tp, pos))
    f1_neg = harmonic(div(tn, n - positive_predictions), div(tn, negatives))
    return 50 * (correct + f1_pos * pos + f1_neg * negatives) / n


def check(root, out):
    primary = read(out / "primary.json")
    expected = list(range(2000, 2020)) + list(range(100, 105))
    models = {}
    checked = 0
    labels = groups = None
    for folder in sorted(root.glob("*_s[0-5]")):
        plan = read(folder / "selection.json")
        if plan["seeds"] != expected:
            raise ValueError("Unexpected final seeds")
        for i in plan["nodes"]:
            ev = read(folder / f"final/{i:04d}/eval.json")
            y = np.asarray(ev["test_labels"])
            nz = y != 0
            if labels is None:
                labels, groups = y, np.asarray(ev["test_groups"])
            np.testing.assert_array_equal(y, labels)
            np.testing.assert_array_equal(ev["test_groups"], groups)
            pred = np.array([r["test_pred"] for r in ev["per_seed"]])[:, nz] > 0
            scores = []
            for p, item, s in zip(pred, ev["per_seed"], expected, strict=True):
                if item["seed"] != s:
                    raise ValueError("Unexpected per-seed order")
                target = y[nz] > 0
                score = 50 * ((p == target).mean() + f1_score(target, p, average="weighted"))
                np.testing.assert_allclose(score, item["test_score"], rtol=0, atol=1e-11)
                scores.append(score)
                checked += 1
            if i == 0:
                if "root" in models:
                    np.testing.assert_array_equal(pred[:20], models["root"][0])
                models["root"] = pred[:20], np.array(scores[:20])
            if i == plan["nodes"][-1]:
                models[folder.name] = pred[:20], np.array(scores[:20])
    if not checked:
        raise ValueError("No sealed evaluations")
    print(f"Recomputed {checked} terminal scores from raw predictions.")
    rng = np.random.default_rng(20261230)
    weights = rng.multinomial(31, [1 / 31] * 31, size=10000)
    sw = rng.multinomial(6, [1 / 6] * 6, size=10000)
    tw = rng.multinomial(20, [1 / 20] * 20, size=10000)
    nonzero = labels != 0
    _, video_id = np.unique(groups[nonzero], return_inverse=True)
    weight = weights[:, video_id].astype(float)
    truth = labels[nonzero] > 0
    root_preds, root_scores = models["root"]
    base = accuracy_f1(root_preds, truth, weight)
    for k in ["legacy", "more", "robust", "memory"]:
        values = (
            read(out / "memory.json")["primary"]["contrasts"]["root"]
            if k == "memory"
            else primary["contrasts"][k + "-root"]
        )
        draws = np.zeros(10000)
        paired = []
        for s in range(6):
            p, scores = models[f"{k}_s{s}"]
            paired.append(scores - root_scores)
            if np.array_equal(p, root_preds):
                continue
            diff = accuracy_f1(p, truth, weight) - base
            draws += sw[:, s] * np.sum(tw * diff, axis=1) / 120
        np.testing.assert_allclose(np.mean(paired), values["delta"], rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            np.quantile(draws, [0.025, 0.975]), values["crossed"], rtol=0, atol=1e-11
        )
        print(k, "matched paired mean and interval")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/_reliability_verified"))
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability"))
    args = p.parse_args()
    check(args.root, args.out)

"""Independent numerical check of all paired contrasts, directly weighting the test clips."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from scripts.check_reliability_scores import accuracy_f1, read

METHODS = ("v2", "gate", "edit", "v3", "uniform", "frozen")
SEEDS = list(range(4000, 4020)) + list(range(2000, 2020))


def gather(root):
    records = {}
    total = 0
    labels = videos = None
    for a in METHODS:
        for seed in range(6):
            path = root / f"{a}_s{seed}"
            selection = read(path / "selection.json")
            if selection["seeds"] != SEEDS:
                raise ValueError("Expected the two locked panels")
            for node in selection["nodes"]:
                raw = read(path / f"final/{node:04d}/eval.json")
                if labels is None:
                    labels = np.asarray(raw["test_labels"])
                    videos = np.asarray(raw["test_groups"])
                np.testing.assert_array_equal(labels, raw["test_labels"])
                np.testing.assert_array_equal(videos, raw["test_groups"])
                nonzero = labels != 0
                truth = labels[nonzero] > 0
                predictions = []
                values = []
                for t, record in zip(SEEDS, raw["per_seed"], strict=True):
                    if t != record["seed"]:
                        raise ValueError("Misaligned test seeds")
                    pos = np.asarray(record["test_pred"])[nonzero] > 0
                    value = 50 * ((pos == truth).mean() + f1_score(truth, pos, average="weighted"))
                    np.testing.assert_allclose(record["test_score"], value, rtol=0, atol=1e-11)
                    values.append(value)
                    predictions.append(pos)
                    total += 1
                scores = np.array(values)
                pred = np.array(predictions)
                if node == 0:
                    if ("root", seed) in records:
                        np.testing.assert_array_equal(pred, records["root", seed][0])
                    records["root", seed] = pred, scores
                if node == selection["nodes"][-1]:
                    records[a, seed] = pred, scores
    print("Recomputed", total, "test scores on", len(records) - 6, "searches", flush=True)
    return records, truth, videos[nonzero]


def compare(root, out):
    records, truth, groups = gather(root)
    rng = np.random.default_rng(20261230)
    vw = rng.multinomial(31, [1 / 31] * 31, size=10000)
    sw = rng.multinomial(6, [1 / 6] * 6, size=10000)
    tw = rng.multinomial(20, [1 / 20] * 20, size=10000)
    _, ids = np.unique(groups, return_inverse=True)
    weights = vw[:, ids].astype(float)
    for offset, panel in [(0, "primary"), (20, "bridge")]:
        cache = {}
        expected = read(out / f"{panel}.json")

        def scores(key, start=offset, cache=cache):
            x = records[key][0][start : start + 20]
            index = x.tobytes()
            if index not in cache:
                cache[index] = accuracy_f1(x, truth, weights)
            return cache[index]

        for k, v in expected["contrasts"].items():
            a, b = k.split("-")
            draws = np.zeros(10000)
            clips = np.zeros(10000)
            raw = []
            for s in range(6):
                diff = scores((a, s)) - scores((b, s))
                draws += sw[:, s] * (tw * diff).sum(axis=1) / 120
                clips += diff.sum(axis=1) / 120
                raw.append(
                    records[a, s][1][offset : offset + 20] - records[b, s][1][offset : offset + 20]
                )
            raw = np.asarray(raw)
            for field, value in {
                "by_search": raw.mean(1),
                "by_train": raw.mean(0),
                "delta": raw.mean(),
                "crossed": np.quantile(draws, [0.025, 0.975]),
                "video_only": np.quantile(clips, [0.025, 0.975]),
            }.items():
                np.testing.assert_allclose(v[field], value, rtol=0, atol=1e-11)
        print(
            panel,
            len(expected["contrasts"]),
            "matched means, seed contrasts and both intervals",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/_verified_proposals"))
    p.add_argument("--out", type=Path, default=Path("analysis/output/proposals"))
    a = p.parse_args()
    compare(a.root, a.out)

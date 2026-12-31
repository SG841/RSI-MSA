"""Paired video-cluster bootstrap of Acc2/F1 differences, conditional on trained models."""

import numpy as np


def confusion_counts(y, pred, groups):
    """Output [group, training seed, cell] where cells are TN, FP, FN, TP."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    _, ids = np.unique(groups, return_inverse=True)
    if y.ndim != 1 or y.shape != groups.shape or pred.ndim != 2 or pred.shape[1] != len(y):
        raise ValueError("Mismatched labels, groups or predictions")
    valid = y != 0
    code = 2 * (y[valid] > 0).astype(int) + (pred[:, valid] > 0)
    bins = 4 * (ids.max() + 1)
    return np.stack(
        [np.bincount(ids[valid] * 4 + row, minlength=bins).reshape(-1, 4) for row in code], axis=1
    )


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def scores_from_counts(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    n = tp + tn + fp + fn
    f1 = ratio(2 * tp, 2 * tp + fp + fn) * (tp + fn) + ratio(2 * tn, 2 * tn + fp + fn) * (tn + fp)
    return 50 * ratio(tn + tp + f1, n)


def test_counts(ev):
    return confusion_counts(
        ev["test_labels"], [s["test_pred"] for s in ev["per_seed"]], ev["test_groups"]
    )


def paired_bootstrap(base, candidate, reps=10000, seed=2026):
    for key in ("seeds", "test_labels", "test_groups", "source_sha256"):
        if base[key] != candidate[key]:
            raise ValueError(f"Mismatch: {key}")
    a, b = test_counts(base), test_counts(candidate)
    return paired_counts(a, b, reps, seed)


def paired_counts(a, b, reps=10000, seed=2026):
    if a.shape != b.shape:
        raise ValueError("Unpaired predictions")
    n = a.shape[0]
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(n, np.full(n, 1 / n), size=reps)

    def sample(cells):
        boot = (multiplicities @ cells.reshape(n, -1)).reshape(reps, -1, 4)
        return scores_from_counts(boot).mean(axis=1)

    draws = sample(b) - sample(a)
    diff = scores_from_counts(b.sum(axis=0)) - scores_from_counts(a.sum(axis=0))
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "n_groups": n,
        "reps": reps,
        "seed": seed,
        "delta": float(diff.mean()),
        "by_seed": diff.tolist(),
        "low": float(low),
        "high": float(high),
    }

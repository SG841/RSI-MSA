"""Paired contrasts for a crossed design: video, search seed and training seed."""

from __future__ import annotations

import numpy as np

from analysis.paired import confusion_counts, scores_from_counts

BOOT_SEED = 20261230
REPS = 10000


def counts(y, pred, groups):
    """Return [video, search, training seed, TN/FP/FN/TP] counts."""
    pred = np.asarray(pred)
    if pred.ndim != 3:
        raise ValueError("Expected [search seed, training seed, example] predictions")
    s, t, n = pred.shape
    return confusion_counts(y, pred.reshape(-1, n), groups).reshape(-1, s, t, 4)


def bootstrap(a, b, reps=REPS, seed=BOOT_SEED):
    """Compute b minus a. Keep all within-video clips and use paired multiplicities.

    Resample each axis globally: each draw of training seeds is shared by all search
    seeds and both methods. Identical predictions remain identical in every draw.
    """
    if a.shape != b.shape or a.ndim != 4 or a.shape[-1] != 4:
        raise ValueError("Unpaired confusion cells")
    videos, searches, trains, _ = a.shape
    rng = np.random.default_rng(seed)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=reps)

    video, search, train = weights(videos), weights(searches), weights(trains)
    paired, conditional = [], []
    for i in range(0, reps, 256):
        sl = slice(i, i + 256)

        def scores(cells, indices=sl):
            weighted = video[indices] @ cells.reshape(videos, -1)
            return scores_from_counts(weighted.reshape(-1, searches, trains, 4))

        diff = scores(b) - scores(a)
        conditional.extend(diff.mean(axis=(1, 2)))
        paired.extend(np.einsum("bi,bij,bj->b", search[sl], diff, train[sl]) / (searches * trains))
    return {
        "reps": reps,
        "seed": seed,
        "crossed": np.quantile(paired, [0.025, 0.975]).tolist(),
        "video_only": np.quantile(conditional, [0.025, 0.975]).tolist(),
    }


def stability(by_search, by_train, lower):
    if (len(by_search), len(by_train)) != (6, 20):
        raise ValueError("Use the preregistered 6 x 20 design")
    criteria = {
        "search": sum(d > 0 for d in by_search) >= 4,
        "training": sum(d > 0 for d in by_train) >= 14,
        "interval": lower > 0,
    }
    return {"criteria": criteria, "stable": all(criteria.values())}


def transitions(y, left, right):
    y = np.asarray(y)
    out = {}
    for key, mask in {
        "all": y != 0,
        "weak": (y != 0) & (np.abs(y) < 1),
        "other": np.abs(y) >= 1,
    }.items():
        a = (left[:, :, mask] > 0) == (y[mask] > 0)
        b = (right[:, :, mask] > 0) == (y[mask] > 0)
        fixed, broken = int((b & ~a).sum()), int((a & ~b).sum())
        out[key] = {
            "count_per_model": int(mask.sum()),
            "fixed": fixed,
            "broken": broken,
            "net": fixed - broken,
            "pp": 100 * (fixed - broken) / a.size if a.size else None,
        }
    return out


def summarize(y, predictions, cells):
    weak = (y != 0) & (np.abs(y) < 1)
    scores = scores_from_counts(cells.sum(axis=0))
    return {
        "score": float(scores.mean()),
        "by_search": scores.mean(axis=1).tolist(),
        "by_train": scores.mean(axis=0).tolist(),
        "mae": float(np.abs(predictions - y).mean()),
        "weak_acc": float(((predictions[:, :, weak] > 0) == (y[weak] > 0)).mean()),
    }


def contrast(y, left, right, a, b, primary, reps=REPS):
    """Return right minus left. Only the primary 6 x 20 design gets a verdict."""
    diff = scores_from_counts(b.sum(axis=0)) - scores_from_counts(a.sum(axis=0))
    search, train = diff.mean(axis=1).tolist(), diff.mean(axis=0).tolist()
    interval = bootstrap(a, b, reps=reps)
    return {
        "delta": float(diff.mean()),
        "by_search": search,
        "by_train": train,
        "search_wins": sum(x > 0 for x in search),
        "training_wins": sum(x > 0 for x in train),
        "flips": transitions(y, left, right),
        "mae_delta": float(np.mean(np.abs(right - y) - np.abs(left - y))),
        **interval,
        **(stability(search, train, interval["crossed"][0]) if primary else {}),
    }

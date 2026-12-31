"""MMSA-compatible regression and polarity metrics. Fractions unless scored."""

import numpy as np
from sklearn.metrics import f1_score


def _binary(pred, label):
    if not label.size:
        return 0.0, 0.0
    return float(np.mean(pred == label)), float(
        f1_score(label, pred, average="weighted", zero_division=0)
    )


def msa_metrics(pred, y):
    pred, y = [np.asarray(a, dtype=np.float64).reshape(-1) for a in (pred, y)]
    if not len(y) or pred.shape != y.shape:
        raise ValueError("Empty or misaligned predictions")
    if not np.isfinite(pred).all() or not np.isfinite(y).all():
        raise FloatingPointError("Nonfinite prediction or label")
    nz = y != 0
    acc2, f1 = _binary(pred[nz] > 0, y[nz] > 0)
    acc0, f10 = _binary(pred >= 0, y >= 0)
    corr = 0.0 if min(pred.std(), y.std()) < 1e-8 else float(np.corrcoef(pred, y)[0, 1])

    def ordinal(k):
        return float(np.mean(np.rint(np.clip(pred, -k, k)) == np.rint(np.clip(y, -k, k))))

    return {
        "mae": float(np.abs(pred - y).mean()),
        "corr": corr,
        "acc2_non0": acc2,
        "f1_non0": f1,
        "acc2_has0": acc0,
        "f1_has0": f10,
        "acc7": ordinal(3),
        "acc5": ordinal(2),
    }


def objective(m, name="acc2_f1"):
    if name == "acc2_f1":
        return 100.0 * (m["acc2_non0"] + m["f1_non0"]) / 2
    if name == "neg_mae":
        return -100.0 * m["mae"]
    if name == "corr":
        return 100.0 * m["corr"]
    raise ValueError(f"Unknown objective {name}")


def aggregate(rows, stat=np.mean):
    return {key: float(stat([row[key] for row in rows])) for key in rows[0]}

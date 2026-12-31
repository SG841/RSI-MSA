"""Train-only probes and validation-only feedback. Never called on holdout labels."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import MODALITIES
from .metrics import aggregate, msa_metrics


def _features(part):
    mask = part["mask"]
    means = {
        k: np.einsum("ntd,nt->nd", part[k], mask) / mask.sum(1, keepdims=True) for k in MODALITIES
    }
    means["nonverbal"] = np.hstack([means["audio"], means["vision"]])
    return means


def fit_probes(train, valid):
    xs, vs = _features(train), _features(valid)
    return {
        name: make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        .fit(x, train["label"])
        .predict(vs[name])
        for name, x in xs.items()
    }


def make_subsets(valid, probes):
    y = valid["label"]
    text = np.sign(probes["text"])
    correct = text == np.sign(y)
    return {
        "all": np.ones_like(y, dtype=bool),
        "text_misleading": (y != 0) & ~correct,
        "text_reliable": (y != 0) & correct,
        "tv_conflict": text != np.sign(probes["nonverbal"]),
        "weak_|y|<1": np.abs(y) < 1,
        "strong_|y|>=2": np.abs(y) >= 2,
    }


def subset_report(pred, y, subsets):
    report = {}
    for name, mask in subsets.items():
        n = int(mask.sum())
        if n >= 5:
            m = msa_metrics(pred[mask], y[mask])
            report[name] = {"n": n, "acc2_non0": m["acc2_non0"], "mae": m["mae"]}
    return report


def ablation_report(pred, drops, y):
    base = msa_metrics(pred, y)
    report = {}
    for mod, without in drops.items():
        m = msa_metrics(without, y)
        # Positive deltas denote degradation for BOTH metrics.
        report["drop_" + mod] = {
            "delta_acc2": base["acc2_non0"] - m["acc2_non0"],
            "delta_mae": m["mae"] - base["mae"],
            "mean_abs_pred_change": float(np.mean(np.abs(without - pred))),
        }
    return report


def worst_examples(valid, pred, drops, k=5):
    y = valid["label"]
    return [
        {
            "index": int(i),
            "text": str(valid["raw_text"][i])[:200],
            "label": float(y[i]),
            "pred": float(pred[i]),
            **{"pred_without_" + mod: float(p[i]) for mod, p in drops.items()},
        }
        for i in np.argsort(-np.abs(pred - y), kind="stable")[:k]
    ]


def train_val_gap(train, valid):
    return {
        "train_acc2": train["acc2_non0"],
        "valid_acc2": valid["acc2_non0"],
        "train_mae": train["mae"],
        "valid_mae": valid["mae"],
        "acc2_gap": train["acc2_non0"] - valid["acc2_non0"],
    }


def summarize(train, valid, results, predictions):
    probes = fit_probes(train, valid)
    y = valid["label"]
    subsets = make_subsets(valid, probes)
    by_seed = [subset_report(p, y, subsets) for p, _ in predictions]
    ablations = [ablation_report(p, d, y) for p, d in predictions]
    return {
        "train_valid_gap": aggregate([train_val_gap(r["train"], r["valid"]) for r in results]),
        "best_epochs": [r["best_epoch"] for r in results],
        "epochs_run": [r["epochs_run"] for r in results],
        "modality_ablation": {k: aggregate([a[k] for a in ablations]) for k in ablations[0]},
        "subsets": {
            k: aggregate([s[k] for s in by_seed]) | {"n": by_seed[0][k]["n"]} for k in by_seed[0]
        },
        "linear_probe_acc2": {k: msa_metrics(p, y)["acc2_non0"] for k, p in probes.items()},
        "worst_examples_seed": results[0]["seed"],
        "worst_examples": worst_examples(valid, *predictions[0]),
    }

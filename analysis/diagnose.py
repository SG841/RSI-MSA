"""Compact per-edge audit table and the fixed loss-case figure."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.analyze import INK, PALETTE, RED, plt
from analysis.loss_case import examine
from audit import audit
from rsi.archive import Archive
from rsi.config import read_json, write_json


def signature(path):
    try:
        tree = ast.parse(path.read_text())
    except (ValueError, SyntaxError):
        return None
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def details(run):
    audit(run)
    archive = Archive(run)
    fingerprints = {}
    predictions = {}
    best = archive.nodes[0]["score"]
    for n in archive.nodes:
        i = n["id"]
        folder = archive.folder(i)
        ev = read_json(folder / "eval.json")
        token = signature(folder / "recipe.py")
        if n["status"] == "accepted":
            best = max(best, n["score"])
        row = {
            "run": run.name,
            **{
                k: n[k]
                for k in (
                    "id",
                    "parent_id",
                    "strategy_version",
                    "status",
                    "category",
                    "parent_score",
                    "score",
                    "score_std",
                    "delta",
                    "se",
                    "threshold",
                    "n_repairs",
                    "error_type",
                    "epochs",
                )
            },
            "best_so_far": best,
            "ast_repeat_of": fingerprints.get(token),
            "recipe_sha256": n["artifacts"]["recipe.py"],
        }
        if token is not None:
            fingerprints.setdefault(token, i)
        if ev["status"] == "ok":
            seen = ev["diagnostics"]
            predictions[i] = np.asarray([r["valid_pred"] for r in ev["per_seed"]])
            row["prediction_sha256"] = hashlib.sha256(
                predictions[i].astype("<f8").tobytes()
            ).hexdigest()
            if i:
                parent = predictions[n["parent_id"]]
                row["changed_predictions"] = int(np.count_nonzero(predictions[i] != parent))
                row["max_abs_change"] = float(np.max(np.abs(predictions[i] - parent)))
            row["prediction_repeat_of"] = next(
                (k for k, v in predictions.items() if k < i and np.array_equal(v, predictions[i])),
                None,
            )
            row.update(
                acc2_pct=ev["valid_mean"]["acc2_non0"] * 100,
                mae=ev["valid_mean"]["mae"],
                corr=ev["valid_mean"]["corr"],
                n_params=ev["n_params"],
                gap_pp=n["acc2_gap"] * 100,
                max_abs_prediction=max(np.abs(s["valid_pred"]).max() for s in ev["per_seed"]),
                seed_mae_above_6=sum(s["valid"]["mae"] > 6 for s in ev["per_seed"]),
                min_training_loss=min(t["loss"] for s in ev["per_seed"] for t in s["trace"]),
            )
            for k in ("text", "audio", "vision"):
                row["drop_" + k + "_pp"] = (
                    100 * seen["modality_ablation"]["drop_" + k]["delta_acc2"]
                )
            for k in ("text_reliable", "text_misleading", "tv_conflict"):
                if k in seen["subsets"]:
                    row[k + "_pct"] = 100 * seen["subsets"][k]["acc2_non0"]
        yield row


def collect(runs, out):
    records = [row for run in runs for row in details(run)]
    fields = list(dict.fromkeys(key for row in records for key in row))
    with (out / "edges.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    diagnostics = {}
    for run in runs:
        part = [r for r in records if r["run"] == run.name and r["id"]]
        diagnostics[run.name] = {
            "successful_repairs": [
                r["id"] for r in part if r["n_repairs"] and r["status"] != "invalid"
            ],
            "same_predictions_as_parent": [
                r["id"] for r in part if r.get("changed_predictions") == 0
            ],
            "same_predictions_as_earlier": [
                r["id"] for r in part if r.get("prediction_repeat_of") is not None
            ],
            "large_mae": [r["id"] for r in part if r.get("seed_mae_above_6")],
            "same_as_earlier_ast": [r["id"] for r in part if r["ast_repeat_of"] is not None],
            "final_errors": dict(Counter(r["error_type"] for r in part if r["error_type"])),
        }
    write_json(out / "diagnostics.json", diagnostics)
    counts = []
    arm = {r.name: re.sub(r"_s[0-9]+$", "", r.name) for r in runs}
    for name in dict.fromkeys(arm.values()):
        part = [r for r in records if r["id"] and arm[r["run"]] == name]
        valid = [r for r in part if r["status"] != "invalid"]
        accepted = [r for r in part if r["status"] == "accepted"]
        counts.append(
            {
                "arm": name,
                "trials": len(part),
                "valid": len(valid),
                "accepted": len(accepted),
                "accepted_code": len({r["recipe_sha256"] for r in accepted}),
                "accepted_predictions": len({r["prediction_sha256"] for r in accepted}),
                "distinct_predictions": len({r["prediction_sha256"] for r in valid}),
                "same_as_parent": sum(r["changed_predictions"] == 0 for r in valid),
                "repairs": sum(r["n_repairs"] for r in part),
                "recovered_trials": sum(r["n_repairs"] > 0 for r in valid),
                "invalid": len(part) - len(valid),
                "mae_alerts": sum(r["seed_mae_above_6"] > 0 for r in valid),
            }
        )
    with (out / "arm_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=counts[0].keys())
        writer.writeheader()
        writer.writerows(counts)


def plot_loss(source, out):
    case = examine(source, source.parent / "_loss_probe" / source.name, verify=True)
    labels = {
        "root": "L1 baseline",
        "sign_high": "Sign · 1.00",
        "binary_high": "Binary · 1.00",
        "sign_low": "Sign · 0.05",
        "binary_low": "Binary · 0.05",
    }
    fig, axs = plt.subplots(1, 2, figsize=(9.7, 4.05), layout="constrained", sharey=True)
    for j, (metric, title) in enumerate(
        [("score", "Validation Acc2/F1"), ("mae", "Validation MAE  ·  log scale")]
    ):
        ax = axs[j]
        ax.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=12, pad=11)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=INK)
        ax.xaxis.grid(True, color="#DEE7ED", lw=0.7)
        for k, arm in enumerate(labels):
            ys = np.array([r[metric] for r in case["arms"][arm]["rows"]])
            color = RED if arm == "sign_high" else PALETTE[0]
            ax.scatter(
                ys, k + np.linspace(-0.20, 0.20, len(ys)), s=18, color=color, alpha=0.52, zorder=3
            )
            ax.plot(np.median(ys), k, "D", ms=7, color=color, zorder=4)
        ax.set_yticks(range(len(labels)), list(labels.values()))
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.minorticks_off()
        ax.margins(x=0.09)
        if j:
            ax.set_xscale("log")
            ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
            ax.minorticks_off()
    fig.savefig(out / "fig_loss_case.png", dpi=175, bbox_inches="tight")
    plt.close(fig)
    write_json(out / "loss_case.json", case)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--loss-case", type=Path)
    p.add_argument("--out", type=Path, default=Path("analysis/output"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.runs:
        collect(args.runs, args.out)
    if args.loss_case:
        plot_loss(args.loss_case, args.out)

"""Describe each already selected change, without re-ranking or accessing new candidates."""

import argparse
from pathlib import Path

from reliability.analyze import read_final
from reliability.diagnose import save_table
from reliability.estimates import contrast, counts
from reliability.holdout import complete_roster
from reliability.memory import memory_roster
from reliability.study import DEFAULT_ROOT, FINAL, PRIMARY
from rsi.config import sha256_file


def breakdown(run):
    best, root, child = read_final(run)
    if best == 0:
        return None
    y, group = root["y"], root["groups"]
    index = [FINAL.index(s) for s in PRIMARY]
    a, b = [r["pred"][None, index] for r in (root, child)]
    result = contrast(y, a, b, counts(y, a, group), counts(y, b, group), False)
    return {
        "run": run.name,
        "endpoint": best,
        "validation": float((child["valid"][index] - root["valid"][index]).mean()),
        "test": float(child["scores"][index].mean()),
        "delta": result["delta"],
        "train_wins": result["training_wins"],
        "low": result["crossed"][0],
        "high": result["crossed"][1],
        "mae_change": result["mae_delta"],
        **{
            f"{k}_{f}": result["flips"][k][f]
            for k in ("all", "weak")
            for f in ("fixed", "broken", "net")
        },
        "source": sha256_file(run / f"nodes/{best:04d}/recipe.py"),
        "positive_net": int(((b > 0).astype(int) - (a > 0).astype(int))[:, :, y > 0].sum()),
        "negative_net": int(((b <= 0).astype(int) - (a <= 0).astype(int))[:, :, y < 0].sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability/endpoints.csv"))
    args = p.parse_args()
    selected = [breakdown(r) for _, _, r in complete_roster(args.root) + memory_roster(args.root)]
    save_table(args.out, [r for r in selected if r is not None])

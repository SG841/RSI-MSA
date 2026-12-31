"""Matched full factorial on the actual repaired full_s2 #10, for attribution only."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from audit import check_evaluation, require
from rsi.archive import Archive
from rsi.config import load_config, read_json, sha256_file, write_json, write_text
from rsi.sandbox import protected_hashes, run_evaluator, static_check

SOURCE = "2e8e25fb6a8d3bbc1d7486c25df880b254a2daa6360fa533011c5c45b8bfafc3"


def variants(source):
    for drop, loss, sched in product("01", repeat=3):
        code = source
        if drop == "0":
            old = "            nn.Linear(total_hidden_dim, h_dim),\n            nn.ReLU(),\n            nn.Dropout(p_drop),"
            new = "            nn.Dropout(p_drop),\n            nn.Linear(total_hidden_dim, h_dim),\n            nn.ReLU(),"
            require(old in code, "dropout block")
            code = code.replace(old, new, 1)
        if loss == "0":
            left = code.index("def compute_loss(")
            right = code.index("def build_optimizer(")
            code = (
                code[:left]
                + 'def compute_loss(out, label, cfg, epoch):\n    return F.l1_loss(out["pred"], label)\n\n\n'
                + code[right:]
            )
        if sched == "0":
            code = code[: code.index("def build_scheduler(")].rstrip() + "\n"
        require(static_check(code)[0], "static guard")
        yield drop + loss + sched, code


def effects(values):
    def diff(x, y):
        return [a - b for a, b in zip(values[x], values[y], strict=True)]

    def stats(d):
        return {"mean": mean(d), "sample_sd": stdev(d), "positive": sum(x > 0 for x in d)}

    result = {"joint": stats(diff("111", "000"))}
    for k, name in enumerate("DLS"):

        def without(key, idx=k):
            return key[:idx] + "0" + key[idx + 1 :]

        columns = [diff(key, without(key)) for key in values if key[k] == "1"]
        marginal = [mean(x) for x in zip(*columns, strict=True)]
        result[name] = {
            "marginal": stats(marginal),
            "with_other_two_on": stats(diff("111", without("111"))),
            "by_context": {key: mean(diff(key, without(key))) for key in values if key[k] == "1"},
        }
    return result


def decompose(run, out, verify=False):
    cfg = load_config(run / "config.yaml")
    arch = Archive(run)
    for i in [0, 10]:
        arch.verify_node(i)
    require(
        arch.nodes[10]["artifacts"]["recipe.py"] == SOURCE and arch.nodes[10]["parent_id"] == 0,
        "expected repaired #10 and baseline parent",
    )
    source = (arch.folder(10) / "recipe.py").read_text()
    lock = read_json(run / "protected_hashes.json")
    require(lock == protected_hashes(), "source code changed")
    files = {}
    rows = {}
    for key, code in variants(source):
        recipe = out / key / "recipe.py"
        if not verify and not recipe.exists():
            write_text(recipe, code)
        require(recipe.read_text() == code, "probe code")
        files[str(recipe.relative_to(out))] = sha256_file(recipe)
        rows[key] = {"search": [], "fresh": [], "fresh_mae": [], "epochs": 0}
    for start in [0, 500, 503, 506, 509]:
        seeds = list(range(start, start + 3))
        for key in ("000", "111", "001", "010", "011", "100", "101", "110"):
            dst = out / key / f"{start}.json"
            recipe = dst.with_name("recipe.py")
            if dst.exists() or verify:
                ev = read_json(dst)
            else:
                require(lock == protected_hashes(), "evaluation drift")
                ev = run_evaluator(
                    recipe, run / "config.yaml", dst, seeds=seeds, timeout=cfg["eval"]["timeout"]
                )
            check_evaluation(ev, cfg["eval"], seeds, sha256_file(recipe))
            if start == 0 and key in ("000", "111"):
                archived = read_json(arch.folder(0 if key == "000" else 10) / "eval.json")
                require(
                    [r["valid_pred"] for r in ev["per_seed"]]
                    == [r["valid_pred"] for r in archived["per_seed"]],
                    "endpoints differ from search",
                )
            files[str(dst.relative_to(out))] = sha256_file(dst)
            rows[key]["search" if start == 0 else "fresh"].extend(ev["scores"])
            rows[key]["epochs"] += sum(ev["diagnostics"]["epochs_run"])
            if start:
                rows[key]["fresh_mae"].extend(s["valid"]["mae"] for s in ev["per_seed"])
            if not verify:
                print(key, seeds, round(ev["score_mean"], 4), flush=True)
    result = {
        "source": SOURCE,
        "arms": rows,
        "files": files,
        **{kind: effects({k: v[kind] for k, v in rows.items()}) for kind in ("search", "fresh")},
    }
    if verify:
        require(result == read_json(out / "results.json"), "component results")
    else:
        write_json(out / "results.json", result)
    return result


def plot(results, out):
    from analysis.analyze import INK, PALETTE, plt

    keys = ["100", "010", "001", "110", "101", "011", "111"]
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#728496", ls=":", lw=1.4)
    ax.xaxis.grid(True, color="#E0E8EE", linewidth=0.85)
    ax.set_title(
        "Contribution relative to the same baseline",
        loc="left",
        fontsize=14,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax.set_xlabel("Validation score difference  (points)", labelpad=6, color=INK)
    ax.set_yticks(range(len(keys)), ["D", "L", "S", "D + L", "D + S", "L + S", "D + L + S"])
    ax.set_ylim(len(keys) - 0.4, -0.6)
    ax.tick_params(length=0, pad=8, labelcolor=INK)
    arms = results["arms"]
    for i, k in enumerate(keys):
        pair = [mean(arms[k][t]) - mean(arms["000"][t]) for t in ("search", "fresh")]
        ax.plot(pair, [i, i], lw=2.3, color="#B9C8D2", zorder=2)
        for j, (label, marker) in enumerate(
            [("Search seeds 0–2", "o"), ("Additional seeds 500–511", "D")]
        ):
            ax.plot(
                pair[j],
                i,
                marker=marker,
                color=PALETTE[j],
                ms=7.5,
                zorder=4,
                label=label if i == 0 else None,
            )
            offset = 9 if pair[j] > pair[1 - j] else -9
            ax.annotate(
                f"{pair[j]:+.3f}",
                xy=(pair[j], i),
                xytext=(offset, 0),
                textcoords="offset points",
                color=PALETTE[j],
                ha="left" if offset > 0 else "right",
                va="center",
                fontsize=9,
            )
    ax.margins(x=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, frameon=False, fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    result = decompose(args.run, args.run.parent / "_components" / args.run.name, args.verify)
    if args.plot:
        plot(result, args.plot)
    for key, arm in result["arms"].items():
        print(
            key,
            round(mean(arm["search"]), 3),
            round(mean(arm["fresh"]), 3),
            round(mean(arm["fresh_mae"]), 3),
        )

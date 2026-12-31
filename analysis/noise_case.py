"""Matched random-number consumption for the score_only_s1 vision noise proposal."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

from audit import check_evaluation, require
from final_test import verify_run
from rsi.archive import decision
from rsi.config import read_json, sha256_file, write_json, write_text
from rsi.sandbox import protected_hashes, run_evaluator

SOURCE = "e1ba4bb418ba004393f507700477bf3435df58aefafdd1fd4f616f787763ea4a"
CONTRASTS = (("draw", "root"), ("noise", "draw"), ("noise", "root"))


def run_case(run, out, verify=False):
    cfg, _, a = verify_run(run)
    require(
        a.nodes[11]["parent_id"] == 0 and a.nodes[11]["artifacts"]["recipe.py"] == SOURCE,
        "wrong case for matched noise experiment",
    )
    root = (a.folder(0) / "recipe.py").read_text()
    noise = (a.folder(11) / "recipe.py").read_text()
    require(noise.count("vision = vision + noise") == 1, "unexpected noise operation")
    draw = noise.replace("vision = vision + noise", "vision = vision + 0.0 * noise")
    hashes = {}
    outcomes = {}
    for name, code in (("root", root), ("draw", draw), ("noise", noise)):
        recipe = out / name / "recipe.py"
        if not verify and not recipe.exists():
            write_text(recipe, code)
        require(recipe.read_text() == code, "case source")
        hashes[str(recipe.relative_to(out))] = sha256_file(recipe)
    lock = read_json(run / "protected_hashes.json")
    for start in [0, *range(400, 424, 3)]:
        seeds = list(range(start, start + 3))
        evs = {}
        for name in ("root", "draw", "noise"):
            dst = out / name / f"{start}.json"
            recipe = dst.with_name("recipe.py")
            if verify or dst.exists():
                ev = read_json(dst)
            else:
                require(protected_hashes() == lock, "evaluation code changed")
                ev = run_evaluator(
                    recipe, run / "config.yaml", dst, seeds=seeds, timeout=cfg["eval"]["timeout"]
                )
            check_evaluation(ev, cfg["eval"], seeds, sha256_file(recipe))
            if start == 0 and name != "draw":
                original = read_json(a.folder(0 if name == "root" else 11) / "eval.json")
                require(ev["scores"] == original["scores"], "search scores not reproduced")
            hashes[str(dst.relative_to(out))] = sha256_file(dst)
            evs[name] = ev
        parent = {"score": evs["root"]["score_mean"], "score_std": evs["root"]["score_std"]}
        record = {"seeds": seeds}
        for key, ev in evs.items():
            record[key] = {
                "scores": ev["scores"],
                "score": ev["score_mean"],
                "mae": ev["valid_mean"]["mae"],
                "epochs": sum(ev["diagnostics"]["epochs_run"]),
            }
            if key != "root":
                record[key]["decision"] = decision(parent, ev, cfg["loop"])
        outcomes[str(start)] = record
        print(seeds, {k: round(r["score_mean"], 4) for k, r in evs.items()}, flush=True)
    contrasts = {}
    for left, right in CONTRASTS:
        diffs = [
            x - y
            for key, b in outcomes.items()
            if key != "0"
            for x, y in zip(b[left]["scores"], b[right]["scores"], strict=True)
        ]
        contrasts[left + "-" + right] = {
            "delta": mean(diffs),
            "sample_sd": stdev(diffs),
            "positive": sum(x > 0 for x in diffs),
            "ties": sum(x == 0 for x in diffs),
        }
    result = {"source": SOURCE, "blocks": outcomes, "fresh": contrasts, "files": hashes}
    if verify:
        require(result == read_json(out / "results.json"), "noise probe report")
    else:
        write_json(out / "results.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(
        run_case(args.run, args.run.parent / "_noise_probe" / args.run.name, args.verify)["fresh"]
    )

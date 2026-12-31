"""从实际记录重建 6 条搜索。搜索完成后才读取终测预测。"""

import argparse
import hashlib
import json
import math
import random
import tarfile
from collections import Counter
from itertools import groupby
from statistics import fmean

from . import proposal, scoring
from .strategy import strategies

ARCHIVE = proposal.ROOT / "evidence/edit.tar.xz"
SHA256 = "3462deb134318274d569a81fe159308cc69d60cf9477c0faa93eecd3725050ea"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records():
    """只在内存中读取，按搜索逐个处理。"""
    check(digest(ARCHIVE.read_bytes()) == SHA256, "实验归档摘要不一致")
    with tarfile.open(ARCHIVE, "r|xz") as archive:
        groups = groupby(archive, lambda m: m.name.split("/", 1)[0])
        for seed, (name, members) in zip(range(6), groups, strict=True):
            check(name == f"edit_s{seed}", "搜索编号有误")
            files = {}
            for m in members:
                key = m.name.partition("/")[2]
                check(m.isfile() and key and key not in files, m.name)
                files[key] = archive.extractfile(m).read()
            yield seed, files


def compare(actual, expected, key):
    if isinstance(expected, dict):
        for k, v in expected.items():
            compare(actual[k], v, f"{key}.{k}")
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            compare(a, b, key)
    elif isinstance(expected, float):
        check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9), key)
    else:
        check(actual == expected, key)


def choose(rng, accepted, attempts):
    """以验证分优先，已经多次分支的节点适当降低抽样权重。"""
    top = max(accepted.values())
    weights = [math.exp(s - top) / (1 + attempts[i]) for i, s in accepted.items()]
    return rng.choices(list(accepted), weights=weights)[0]


def replay(seed, files):
    summary = json.loads(files["summary.json"])
    for path, h in summary["sealed"].items():
        check(digest(files[path]) == h, path)
    nodes = list(map(json.loads, files["archive.jsonl"].splitlines()))
    policies = strategies(files, nodes)
    policy = next(policies)
    states, evaluations, accepted = {}, {}, {}
    rng, attempts = random.Random(seed), Counter()
    for i, node in enumerate(nodes):
        folder = f"nodes/{i:04d}/"
        check(node["id"] == i and json.loads(files[folder + "node.json"]) == node, folder)
        for path, h in node["artifacts"].items():
            check(digest(files[folder + path]) == h, folder + path)
        ev = json.loads(files[folder + "eval.json"])
        if i == 0:
            state = proposal.INITIAL
            verdict = dict(score=scoring.validate(ev), status="accepted", parent_id=None)
        else:
            if i > 1 and (i - 1) % 5 == 0:
                policy = next(policies)
            pid = choose(rng, accepted, attempts)
            attempts[pid] += 1
            version = (i - 1) // 5
            parent = nodes[pid]
            messages = json.loads(files[folder + "exchanges.json"])
            compare(
                node,
                dict(
                    parent_id=pid,
                    parent_score=accepted[pid],
                    strategy_version=version,
                    n_repairs=len(messages) - 1,
                ),
                folder,
            )
            op, why, state = proposal.propose(
                parent, evaluations[pid], nodes[1:i], policy, states[pid], messages
            )
            if state is None:
                check(
                    ev.get("error_type") == "ParseError"
                    and ev["status"] == "error"
                    and not node.get("op")
                    and not files[folder + "recipe.py"],
                    folder,
                )
                compare(node, dict(status="invalid", score=None, error_type="ParseError"), folder)
                continue
            key, value = proposal.ACTIONS[op]
            compare(
                node,
                dict(
                    op=op,
                    hypothesis=why,
                    state_id=proposal.signature(state),
                    change_summary=f"{key}: {states[pid][key]} -> {value}",
                ),
                folder,
            )
            verdict = scoring.decision(evaluations[pid], ev, evaluations)

        # 只有已采纳节点才能成为父节点。其他有效节点仍然参与去重与反馈。
        code = proposal.compile_recipe(state).encode()
        check(code == files[folder + "recipe.py"] and digest(code) == ev["recipe_sha256"], folder)
        compare(node, verdict, folder)
        evaluations[i] = ev
        if verdict["status"] == "accepted":
            states[i] = state
            accepted[i] = verdict["score"]

    check(next(policies, None) is None, "多余的策略更新")
    best = max(accepted, key=accepted.get)
    lineage = [best]
    while lineage[0]:
        lineage.insert(0, nodes[lineage[0]]["parent_id"])
    compare(summary, dict(best_id=best, best_lineage=lineage, best_score=accepted[best]), "终点")
    return nodes, lineage


def terminal(files, best):
    """仅复算验证集已选定的起点与终点。"""
    selection = json.loads(files["selection.json"])
    final = json.loads(files["final_test.json"])
    check(selection["nodes"] == sorted({0, best}), "入选节点有误")
    check(selection["summary_sha256"] == digest(files["summary.json"]), "入选清单不匹配")
    check(final["selection_sha256"] == digest(files["selection.json"]), "终测清单不匹配")
    scores = []
    for i in (0, best):
        code = f"nodes/{i:04d}/recipe.py"
        raw = files[f"final/{i:04d}/eval.json"]
        ev = json.loads(raw)
        check(ev["recipe_sha256"] == digest(files[code]) == selection["recipes"][code], code)
        check(digest(raw) == final["results"][str(i)]["eval_sha256"], "终测记录不匹配")
        scores.append(fmean(scoring.test_scores(ev)))
    return scores


def trace(nodes, files):
    policies = list(map(json.loads, files["strategies/strategy_log.jsonl"].splitlines()))
    for n in nodes[1:]:
        i = n["id"]
        if i > 1 and (i - 1) % 5 == 0:
            row = policies[n["strategy_version"] - 1]
            v = row["incumbent"]
            action = f"以 v{v} 为基础改写" if row["parse_ok"] else f"解析失败，沿用 v{v}"
            print(f"  第 {row['first']}–{row['last']} 轮反馈 → v{row['next_version']}（{action}）")
        label = {"accepted": "采纳", "rejected": "拒绝", "invalid": "无效"}[n["status"]]
        prefix = f"#{i:02d} ← #{n['parent_id']:02d}  v{n['strategy_version']}  {label}"
        if n["status"] == "invalid":
            print(prefix, n["error_type"])
        else:
            fb = n["feedback"]
            print(
                f"{prefix}  {n['change_summary']}  Δ {n['delta']:+.3f}  "
                f"弱情感净纠错 {fb['weak']['net']:+d}  {','.join(fb['blocked'])}".rstrip()
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=int, choices=range(6), help="展开一次搜索的每轮记录")
    args = parser.parse_args()
    runs, totals = [], Counter()
    for seed, files in records():
        nodes, path = replay(seed, files)
        if seed == args.trace:
            trace(nodes, files)
        totals.update(n["status"] for n in nodes[1:])
        runs.append(terminal(files, path[-1]))
        print(f"搜索 {seed}   {' → '.join(map(str, path))}   测试 {runs[-1][1]:.3f}")
    start, end = map(fmean, zip(*runs, strict=True))
    print(
        f"核验通过   {sum(totals.values())} 轮，采纳 {totals['accepted']}，"
        f"拒绝 {totals['rejected']}，无效 {totals['invalid']}"
    )
    print(f"测试均分   {start:.3f} → {end:.3f}（{end - start:+.3f}）")


if __name__ == "__main__":
    main()

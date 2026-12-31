"""Verify one recorded feedback loop in memory using only Python and the bundled archive."""

import hashlib
import json
import math
import re
import tarfile
from pathlib import Path
from statistics import fmean, stdev

from rsi.recipe_utils import get_config, replace_config

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
RUN = "v3_s3/"
PROBE = "v3_s0/proposal_probe/"


def check(condition, detail):
    if not condition:
        raise ValueError(f"Verification failed: {detail}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records():
    path = EVIDENCE / "proposal_archives/v3.tar.xz"
    manifest = json.loads(path.with_suffix(".json").read_bytes())
    check(digest(path.read_bytes()) == manifest["sha256"], "archive checksum")
    files = {}
    with tarfile.open(path, "r|xz") as archive:
        for member in archive:
            key = member.name
            if key.startswith((RUN, PROBE)) and not key.startswith(RUN + "final"):
                check(member.isfile() and key not in files, key)
                files[key] = archive.extractfile(member).read()
    # Tie search and intervention records to the plan locked before the test evaluations.
    plan = json.loads((EVIDENCE / "proposal_plan.json").read_bytes())
    anchor = next(r for r in plan["runs"] if r["name"] == RUN.rstrip("/"))
    check(digest(files[RUN + "summary.json"]) == anchor["summary_sha256"], "search seal")
    check(digest(files[PROBE + "report.json"]) == plan["probe_sha256"], "probe seal")
    for key, value in json.loads(files[RUN + "summary.json"])["sealed"].items():
        check(digest(files[RUN + key]) == value, key)
    return files


def score(labels, prediction, groups, omit=None):
    """Calculate S from non-neutral clips. Class F1 is weighted by true support."""
    support, correct = [0, 0], [0, 0]
    for y, p, group in zip(labels, prediction, groups, strict=True):
        if y and group != omit:
            support[y > 0] += 1
            correct[y > 0] += (y > 0) == (p > 0)
    n = sum(support)
    errors = n - sum(correct)
    weighted = sum(s * 2 * c / (2 * c + errors) for s, c in zip(support, correct, strict=True) if s)
    return 50 * (sum(correct) + weighted) / n if n else 0.0


def predictions(ev):
    check(ev["loaded_splits"] == ["train", "valid"], "search split")
    check([r["seed"] for r in ev["per_seed"]] == ev["seeds"], "seed order")
    return [r["valid_pred"] for r in ev["per_seed"]]


def gate(parent, child, seen, config):
    """Recompute the paired gate without trusting the saved scores or decision."""
    for key in ("seeds", "valid_labels", "valid_groups", "source_sha256"):
        check(parent[key] == child[key], key)
    y, groups = child["valid_labels"], child["valid_groups"]
    a, b = predictions(parent), predictions(child)
    base = [score(y, p, groups) for p in a]
    new = [score(y, p, groups) for p in b]
    delta = [j - i for i, j in zip(base, new, strict=True)]
    se = stdev(delta) / math.sqrt(len(delta))
    limit = max(config["accept_min_delta"], config["accept_k"] * se)
    confirm = fmean(delta[int(config["pilot_size"]) :])
    videos = set(groups)
    wins = sum(
        fmean(score(y, p, groups, g) for p in b) > fmean(score(y, p, groups, g) for p in a)
        for g in videos
    )

    def weak(pred):
        return sum(
            (v > 0) == (t > 0)
            for row in pred
            for t, v in zip(y, row, strict=True)
            if 0 < abs(t) < 1
        )

    def mae(pred):
        return fmean(abs(t - v) for row in pred for t, v in zip(y, row, strict=True))

    net, change = weak(b) - weak(a), mae(b) - mae(a)
    accepted = (
        fmean(delta) > limit
        and confirm > 0
        and net >= config["min_weak_net"]
        and change <= config["max_mae_increase"]
        and wins >= config["min_video_fraction"] * len(videos)
        and b not in seen
    )
    return dict(
        score=fmean(new),
        parent_score=fmean(base),
        delta=fmean(delta),
        threshold=limit,
        status="accepted" if accepted else "rejected",
        confirm=confirm,
        net=net,
        mae=change,
        wins=wins,
        videos=len(videos),
    )


def edit(msg, source, target):
    """Match the selected menu row to the exact, non-executed child source."""
    op = json.loads(msg["response"])["edit"]
    menu = msg["prompt"].partition("## AVAILABLE SINGLE EDITS\n")[2]
    row = re.search(rf"^{re.escape(op)} (\w+)=(\S+) ", menu, re.M)
    check(row is not None, "edit not offered")
    key, value = row.groups()
    parent, config = get_config(source), get_config(target)
    settings = msg["prompt"].partition("Active settings: ")[2].splitlines()[0]
    check(json.loads(settings) == parent, "active parent settings")
    check(str(config[key]) == value and parent[key] != config[key], "menu choice")
    check(replace_config(source, {key: config[key]}) == target, "single source edit")
    return op, f"{key}: {parent[key]} -> {config[key]}"


def intervention(files, original, parent, policy, initial, reference):
    probe = json.loads(files[PROBE + "report.json"])
    outcomes = {}
    for row in probe["rows"]:
        if (row["search"], row["trial"]) != (3, 16):
            continue
        kind = row["condition"]
        raw = files[PROBE + f"requests/s3_16_{kind}.json"]
        check(digest(raw) == row["request_hash"], "paired request hash")
        msg = json.loads(raw)
        expected = original["prompt"]
        if kind == "initial":
            expected = expected.replace(policy, initial, 1)
        check(
            msg["prompt"] == expected
            and msg["system"] == original["system"]
            and msg["seed"] == original["seed"],
            "only policy may differ",
        )
        base = PROBE + row["state_id"] + "/"
        code = files[base + "recipe.py"]
        op, _ = edit(msg, parent, code.decode())
        raw = files[base + "eval.json"]
        ev = json.loads(raw)
        check(
            digest(raw) == row["eval_hash"] and digest(code) == ev["recipe_sha256"], "probe hashes"
        )
        check(row["op"] == op and ev["seeds"] == probe["seeds"], "probe identity")
        check(not set(ev["seeds"]).intersection(reference["seeds"]), "probe seed overlap")
        for key in ("valid_labels", "valid_groups", "source_sha256"):
            check(ev[key] == reference[key], "probe " + key)
        result = fmean(score(ev["valid_labels"], p, ev["valid_groups"]) for p in predictions(ev))
        check(math.isclose(result, row["score"], abs_tol=1e-9, rel_tol=0), "probe score")
        outcomes[kind] = op, result
    (a, x), (b, y) = outcomes["current"], outcomes["initial"]
    check(a == json.loads(original["response"])["edit"] and a != b, "changed choice")
    return f"同状态换策略（另用一组训练种子）  初始 {b} {y:.3f}，现行 {a} {x:.3f}，验证分差 {x - y:+.3f}"


def verify(files):
    nodes = [json.loads(line) for line in files[RUN + "archive.jsonl"].splitlines()]
    # Read only the flat numerical gate fields in this sealed configuration.
    cfg = {
        k: float(v)
        for k, v in re.findall(r"^  (\w+): (-?[\d.]+)$", files[RUN + "config.yaml"].decode(), re.M)
    }
    policy = files[RUN + "strategies/v3.md"].decode().strip()
    initial = files[RUN + "strategies/v0.md"].decode().strip()
    meta = json.loads(files[RUN + "strategies/v3_meta_exchange.json"])
    check(
        meta["response"].strip().removeprefix("```markdown").removesuffix("```").strip() == policy
        and policy != initial
        and "ID 15" in policy,
        "rewritten policy",
    )
    window = meta["prompt"].split("## LATEST WINDOW\n")[1].split("## ALL ATTEMPTS")[0]
    last = json.loads(window.strip().splitlines()[-1])
    check(
        last["id"] == 15
        and last["status"] == nodes[15]["status"]
        and last["delta"] == round(nodes[15]["delta"], 5),
        "round 15 feedback",
    )

    def artifact(i, name):
        raw = files[RUN + f"nodes/{i:04d}/" + name]
        check(digest(raw) == nodes[i]["artifacts"][name], f"#{i} {name}")
        return raw

    evaluations = [json.loads(artifact(i, "eval.json")) for i in range(18)]
    lines = []
    for i in (15, 16, 17):
        node = nodes[i]
        pid = node["parent_id"]
        parent = artifact(pid, "recipe.py")
        check(digest(parent) == evaluations[pid]["recipe_sha256"], "parent recipe")
        source = parent.decode()
        code = artifact(i, "recipe.py")
        msg = json.loads(artifact(i, "exchanges.json"))[-1]
        op, change = edit(msg, source, code.decode())
        check(change == node["change_summary"], "change summary")
        check(
            node["op"] == op and digest(code) == evaluations[i]["recipe_sha256"], "trial identity"
        )
        check(f"Parent #{pid} " in msg["prompt"] and nodes[pid]["status"] == "accepted", "parent")
        if i == 16:
            check(f"## CURRENT STRATEGY\n{policy}\n" in msg["prompt"], "strategy in request")
            paired = intervention(files, msg, source, policy, initial, evaluations[i])
        if i == 17:
            check(pid == 16 and "#16 from #" in msg["prompt"], "inheritance")
        seen = [predictions(ev) for ev in evaluations[:i]]
        v = gate(evaluations[pid], evaluations[i], seen, cfg)
        for key in ("score", "parent_score", "delta", "threshold"):
            check(math.isclose(v[key], node[key], rel_tol=0, abs_tol=1e-9), f"#{i} {key}")
        check(v["status"] == node["status"], "decision")
        lines.append(
            f"#{i} ← #{pid}  {op}  {change}  "
            f"S {v['parent_score']:.3f} → {v['score']:.3f}  Δ {v['delta']:+.3f}  "
            f"门槛 {v['threshold']:.3f}  {v['status']}"
        )
        if i == 16:
            lines.append(
                f"核实第 15 轮反馈进入策略 v3，策略进入第 16 轮请求。后九种子 {v['confirm']:+.3f}，"
                f"逐一删除验证视频后提分 {v['wins']}/{v['videos']}，弱情感净纠错 {v['net']:+d}，ΔMAE {v['mae']:+.6f}"
            )
    return [*lines, paired]


if __name__ == "__main__":
    print(*verify(records()), "通过。仅核验 v3_s3 的归档记录，未调用模型或重新训练。", sep="\n")

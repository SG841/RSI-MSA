"""Rebuild the five-trial policy updates, including rollback and invalid replies."""

import json
import re
from collections import Counter
from statistics import mean


def _assess(window, history, base):
    v = len(history)
    if any(n["strategy_version"] != v for n in window):
        raise ValueError(f"Wrong policy in window {v}")
    accepted = sum(n["status"] == "accepted" for n in window) / 5
    invalid = sum(n["status"] == "invalid" for n in window) / 5
    gains = []
    for n in window:
        if n["status"] != "invalid":
            signal = n["feedback"]["policy_signal"]
            gains.append(10 * min(3, max(-2, signal)) / max(92 - n["parent_score"], 2))
    gain = mean(gains) if gains else -1.0
    jump = base is not None and invalid - history[base]["invalid_rate"] >= 0.25
    current = dict(
        version=v,
        base_version=base,
        window_idx=v,
        accept_rate=accepted,
        invalid_rate=invalid,
        mean_norm_delta=gain,
        raw_efficiency=(accepted + gain - invalid) / 2,
        hard_reverted=invalid > 0.4 or jump,
    )
    table = []
    for entry in [*history, current]:
        score = entry["raw_efficiency"]
        if score > 0:
            score *= 0.85 ** (v - entry["version"])
        table.append(entry | {"decayed_score": score})

    pool = table[:-1] if current["hard_reverted"] and history else table
    eligible = [row for row in pool if not row["hard_reverted"]] or pool
    best = max(eligible, key=lambda row: (row["decayed_score"], row["version"]))
    for row in table:
        row["incumbent"] = row is best
    flags = []
    if invalid > 0.4:
        flags.append("high invalid rate")
    if jump:
        flags.append("invalid rate jump from base")
    if flags:
        reason = "Hard guard: " + ", ".join(flags)
        if not history:
            reason += " (first window has no alternative)"
    elif v != best["version"]:
        reason = f"v{v} below decayed incumbent v{best['version']}"
    else:
        reason = f"retain v{v}"
    return current, table, best, reason


def _receipt(node):
    """The policy sees penalized gain alongside the actual measured change."""
    fields = "id parent_id category status score error_type n_repairs acc2_gap".split()
    row = {k: node[k] for k in fields if node.get(k) is not None}
    if node["status"] == "invalid":
        note = f"invalid {node['error_type']}: {node['change_summary'][:95]}"
    else:
        fb = node["feedback"]
        row["delta"] = fb["policy_signal"]
        weak = fb["weak"]
        reason = ",".join(fb["blocked"]) or "pass"
        if fb.get("duplicate_of") is not None:
            reason += f" of #{fb['duplicate_of']}"
        key, _, change = node["change_summary"].partition(": ")
        value = change.split(" -> ")[-1]
        note = (
            f"Actual dS={node['delta']:+.3f}, confirm={fb['confirm_gain']:+.3f}, "
            f"weak fix/break={weak['fixed']}/{weak['broken']}, "
            f"dMAE={fb['mae_change']:+.3f}, decision={reason}. Edit: {key}={value}"
        )
    return _round(row | {"change_summary": note[:240]})


def _round(row):
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}


def _verify_request(msg, best, table, policy, history, reason):
    prompt = msg["prompt"]
    header, rankings = prompt.split("\n## EVALUATED POLICIES\n")
    ranking, recent = rankings.split("\n## LATEST WINDOW\n")
    metadata, attempts = recent.split("\nRecent attempts:\n")
    recent, past = attempts.split("\n## ALL ATTEMPTS\n")
    past, text = past.split("\n## INCUMBENT STRATEGY\n")
    window = history[-5:]
    counts = Counter(f"{n['category']}/{n['status']}" for n in window)
    errors = Counter(n["error_type"] for n in window if n.get("error_type"))
    failed = Counter(err for n in window for err in n["attempt_errors"])
    if (
        msg["kind"] != "meta"
        or not header.rstrip().endswith(
            f"Current base: v{best['version']}. Selection reason: {reason}."
        )
        or text != policy
        or json.loads(ranking) != [_round(r) for r in table]
        or metadata.strip().splitlines()
        != [
            f"Category/status: {json.dumps(counts)}",
            f"Final errors: {json.dumps(errors)}",
            f"All attempt errors: {json.dumps(failed)}",
            f"Repairs: {sum(n['n_repairs'] for n in window)}",
        ]
        or list(map(json.loads, recent.strip().splitlines())) != list(map(_receipt, window))
        or list(map(json.loads, past.strip().splitlines())) != list(map(_receipt, history))
    ):
        raise ValueError(f"Policy request does not match rounds 1–{len(history)}")


def _parse(reply):
    docs = re.findall(r"```[ \t]*markdown[ \t]*\r?\n(.*?)```", reply, flags=re.I | re.S)
    if len(docs) == 1 and docs[0].strip() and len(docs[0].split()) <= 350 and len(docs[0]) <= 5000:
        return docs[0].strip() + "\n"
    return None


def strategies(files, nodes):
    """每完成五轮才核对这一窗口，产出下一轮实际使用的策略。最后一窗只评分。"""
    try:
        logs = list(map(json.loads, files["strategies/strategy_log.jsonl"].splitlines()))
        if len(nodes) != 31 or len(logs) != 6:
            raise ValueError("Expected a root and six five-trial windows")
        docs = [files["strategies/v0.md"].decode()]
        yield docs[0]
        history, base = [], None
        for v, log in enumerate(logs):
            start, end = 5 * v + 1, 5 * v + 5
            window = nodes[start : end + 1]
            stats, table, best, reason = _assess(window, history, base)
            history.append(stats)
            base = best["version"]
            expected = dict(
                **stats,
                stats=stats,
                reason=reason,
                category_status=dict(Counter(f"{n['category']}/{n['status']}" for n in window)),
                n_repairs=sum(n["n_repairs"] for n in window),
                first=start,
                last=end,
                table=table,
                incumbent=base,
                incumbent_score=best["decayed_score"],
                reverted=base != v,
                decayed_score=table[-1]["decayed_score"],
                event="close" if v == 5 else "update",
                next_version=None,
                parse_ok=None,
            )
            if v < 5:
                prefix = f"strategies/v{v + 1}"
                msg = json.loads(files[prefix + "_meta_exchange.json"])
                _verify_request(msg, best, table, docs[base], nodes[1 : end + 1], reason)
                revised = _parse(msg["response"])
                expected.update(next_version=v + 1, parse_ok=revised is not None)
                docs.append(revised or docs[base])
                if docs[-1] != files[prefix + ".md"].decode():
                    raise ValueError(f"Wrong policy document v{v + 1}")
            if log != expected:
                raise ValueError(f"Wrong assessment or rollback in window {v}")
            if v < 5:
                yield docs[-1]
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"Incomplete strategy evidence: {exc}") from exc

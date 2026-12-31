"""从逐片段预测复算分数与反馈。测试数据只在终点确定后使用。"""

from math import isclose, isfinite, sqrt
from statistics import fmean, stdev


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _score(tn, fp, fn, tp):
    # 二分类中，两类各自的 FP + FN 均为总错误数。
    n = tn + fp + fn + tp
    _check(n > 0, "没有非零标签")
    neg = (tn + fp) * 2 * tn / (2 * tn + fp + fn) if tn else 0
    pos = (tp + fn) * 2 * tp / (2 * tp + fp + fn) if tp else 0
    return 50 * (tn + tp + neg + pos) / n


def _scores(ev, split):
    test = split == "test"
    expected = ["train", "valid", "test"] if test else ["train", "valid"]
    seeds = list(range(4000, 4020)) if test else list(range(3000, 3012))
    _check(ev["status"] == "ok" and ev["objective"] == "acc2_f1", "评测状态或目标异常")
    _check(ev["loaded_splits"] == expected, "数据划分错误")
    rows = ev["per_seed"]
    _check([r["seed"] for r in rows] == ev["seeds"], "种子顺序不一致")
    if test:
        # 只取首批 20 个新种子。归档后半段用于历史复测。
        rows = rows[:20]
    else:
        _check(not any(k.startswith("test") for d in [ev, *rows] for k in d), "搜索中含测试数据")
    _check([r["seed"] for r in rows] == seeds, "种子不匹配")
    y, groups = ev[split + "_labels"], ev[split + "_groups"]
    _check((len(y), len(set(groups))) == ((686, 31) if test else (229, 10)), "片段或视频数异常")
    _check(all(map(isfinite, y)), "非有限标签")
    scores = []
    deleted = {v: [] for v in sorted(set(groups))}
    for row in rows:
        pred = row[split + "_pred"]
        _check(all(map(isfinite, pred)), "非有限预测")
        # 按视频累计非中性片段的混淆矩阵，删去一个视频后重新计算加权 F1。
        cells = {v: [0, 0, 0, 0] for v in deleted}
        for t, p, video in zip(y, pred, groups, strict=True):
            if t:
                cells[video][2 * (t > 0) + (p > 0)] += 1
        total = [sum(c) for c in zip(*cells.values(), strict=True)]
        s = _score(*total)
        if not test:
            for video, cell in cells.items():
                deleted[video].append(_score(*(a - b for a, b in zip(total, cell, strict=True))))
        expected_s = row["test_score" if test else "score"]
        _check(isclose(s, expected_s, rel_tol=0, abs_tol=1e-9), "逐种子分数不一致")
        scores.append(s)
    return scores, [fmean(v) for v in deleted.values()] if not test else []


def validate(ev):
    score = fmean(_scores(ev, "valid")[0])
    _check(isclose(score, ev["score_mean"], rel_tol=0, abs_tol=1e-9), "验证均分不一致")
    return score


def test_scores(ev):
    return _scores(ev, "test")[0]


def _predictions(ev):
    return [r["valid_pred"] for r in ev["per_seed"]]


def _flips(y, before, after, weak=False):
    indices = [i for i, t in enumerate(y) if t != 0 and (not weak or abs(t) < 1)]
    fixed = broken = 0
    net = [0, 0]
    for a, b in zip(before, after, strict=True):
        for i in indices:
            label = y[i] > 0
            change = ((b[i] > 0) == label) - ((a[i] > 0) == label)
            net[label] += change
            fixed += change > 0
            broken += change < 0
    return dict(
        cases=len(indices),
        fixed=fixed,
        broken=broken,
        net=fixed - broken,
        positive_net=net[1],
        negative_net=net[0],
    )


def decision(parent, child, past):
    """按相同种子配对。past 包含该次搜索中已评测的全部有效节点。"""
    for k in ("valid_labels", "valid_groups", "source_sha256", "seeds"):
        _check(parent[k] == child[k], f"父子数据不匹配 {k}")
    y = child["valid_labels"]
    left, left_deleted = _scores(parent, "valid")
    right, right_deleted = _scores(child, "valid")
    delta = [b - a for a, b in zip(left, right, strict=True)]
    gain, se = fmean(delta), stdev(delta) / sqrt(len(delta))
    limit, confirm = max(0.30, se), fmean(delta[3:])
    before, after = _predictions(parent), _predictions(child)
    duplicate = next((i for i, ev in past.items() if _predictions(ev) == after), None)
    weak = _flips(y, before, after, weak=True)

    def mae(pred):
        return fmean(abs(t - p) for row in pred for t, p in zip(y, row, strict=True))

    change = mae(after) - mae(before)
    gains = [b - a for a, b in zip(left_deleted, right_deleted, strict=True)]
    wins = sum(d > 0 for d in gains)
    failed = dict(
        duplicate=duplicate is not None,
        gain=gain <= limit,
        confirmation=confirm <= 0,
        weak=weak["net"] < 0,
        mae=change > 0.05,
        video=wins < 8,
    )
    blocked = [reason for reason, fail in failed.items() if fail]
    # 仅在评价策略时惩罚重复和子集退化，保留实际分差。
    signal = min(gain, -1.0) if duplicate is not None else gain
    if set(blocked) - {"duplicate", "gain"}:
        signal = min(signal, -0.30)
    feedback = dict(
        blocked=blocked,
        duplicate_of=duplicate,
        paired_deltas=delta,
        pilot_gain=fmean(delta[:3]),
        confirm_gain=confirm,
        seed_wins=sum(d > 0 for d in delta),
        all=_flips(y, before, after),
        weak=weak,
        mae_change=change,
        positive_deletions=wins,
        delete_video_gains=gains,
        policy_signal=signal,
    )
    return dict(
        status="rejected" if blocked else "accepted",
        score=fmean(right),
        delta=gain,
        threshold=limit,
        se=se,
        feedback=feedback,
    )

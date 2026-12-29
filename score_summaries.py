"""按视频、球类及阈值汇总事件级评分。缺失分数用 None 表示。"""

from collections import defaultdict
from statistics import fmean, stdev


def threshold_label(value):
    return f"{value:g}" if float(f"{value:g}") == value else str(value)


def _scores(values):
    """样本标准差的观测单位随汇总层级变化。"""
    return {
        "average_score": fmean(values) if values else None,
        "std_score": stdev(values) if len(values) > 1 else None,
    }


def _progress(completed, expected):
    return {
        "completed_runs": completed,
        "expected_runs": expected,
        "coverage": min(1.0, completed / expected) if expected else 0.0,
    }


def _combined_status(rows):
    states = {row["status"] for row in rows}
    if "invalid" in states:
        return "invalid"
    if "failed" in states:
        return "failed"
    if not states or states == {"missing"}:
        return "missing"
    return "complete" if states == {"complete"} else "partial"


def _video_stats(runs, expected_runs, status):
    # 运行编号可不连续。某次失败时，保留后续成功文件的原编号。
    slots = {run["run_number"]: run for run in runs}
    if len(slots) != len(runs) or any(n < 1 or n > expected_runs for n in slots):
        status = "invalid"
    elif status is None or status == "complete":
        status = "complete" if len(runs) == expected_runs else "partial" if runs else "missing"

    row = {}
    for number in range(1, expected_runs + 1):
        run = slots.get(number)
        row[f"run{number}_file"] = run["run_file"] if run else None
        row[f"run{number}_score"] = run["final_score"] if run else None
    row.update(_scores([run["final_score"] for run in runs]))
    for metric in ("f1_hit", "f1_miss", "s_none"):
        row[f"average_{metric}"] = fmean(run[metric] for run in runs) if runs else None
    row["status"] = status
    row.update(_progress(len(runs), expected_runs))
    return row


def _aggregate(rows):
    # 按视频等权。部分完成的视频仅贡献已有运行的均分，缺分不补零。
    means = [row["average_score"] for row in rows if row["average_score"] is not None]
    return {
        **_scores(means),
        "status": _combined_status(rows),
        "completed_videos": sum(row["status"] == "complete" for row in rows),
        "total_videos": len(rows),
        **_progress(sum(row["completed_runs"] for row in rows),
                    sum(row["expected_runs"] for row in rows)),
    }


def _rank(overall, primary):
    tasks = defaultdict(list)
    for row in overall:
        if row["tiou_threshold"] == primary and row["status"] == "complete":
            tasks[row["task"]].append(row)
    for rows in tasks.values():
        rows.sort(key=lambda r: (-r["average_score"], r["configuration"]))
        previous = None
        for position, row in enumerate(rows, 1):
            if row["average_score"] != previous:
                rank = position
                previous = row["average_score"]
            yield {"rank": rank, **row}


def summarize(runs, videos, groups, thresholds, primary, expected_runs, statuses):
    """返回五张评分表，不修改输入，也不读取或写入文件。

    runs 只包含评分成功的记录。statuses 以 (task, configuration, video) 为键，
    用于传递缺失、失败和无效输入状态。每个阈值另行核对成功的运行次数。
    """
    thresholds = list(thresholds)
    if expected_runs < 1:
        raise ValueError("每个视频的预期运行次数必须为正整数")
    if primary not in thresholds or len(set(thresholds)) != len(thresholds):
        raise ValueError("阈值列表必须包含主阈值且不能重复")
    indexed = defaultdict(list)
    for run in runs:
        key = (run["task"], run["configuration"], run["video"], run["tiou_threshold"])
        indexed[key].append(run)

    video_scores, sport_scores, overall_scores, threshold_scores = [], [], [], []
    for task, configuration in groups:
        group = {"task": task, "configuration": configuration}
        comparison = []
        for threshold in thresholds:
            base = {**group, "tiou_threshold": threshold}
            rows = []
            by_sport = defaultdict(list)
            for video, info in videos.items():
                key = (task, configuration, video)
                matched = indexed.get((*key, threshold), ())
                row = {
                    **base, "video": video, "video_duration": info["duration"],
                    "sport": info["sport"],
                    **_video_stats(matched, expected_runs, statuses.get(key)),
                }
                rows.append(row)
                by_sport[info["sport"]].append(row)
            video_scores.extend(rows)
            sport_means = []
            for sport, members in by_sport.items():
                sub = {**base, "sport": sport, **_aggregate(members)}
                sport_scores.append(sub)
                sport_means.append(sub["average_score"])
            # 保留两种口径，缺少任何球类时不报告球类等权总分。
            macro = fmean(sport_means) if sport_means and None not in sport_means else None
            overall = {**base, **_aggregate(rows), "sport_macro_score": macro}
            overall_scores.append(overall)
            comparison.append(overall)

        wide = {**group, "status": _combined_status(comparison),
                "coverage": fmean(row["coverage"] for row in comparison)}
        for prefix, field in (("tiou", "average_score"), ("sport_macro", "sport_macro_score")):
            for row in comparison:
                label = threshold_label(row["tiou_threshold"])
                wide[f"{prefix}_{label}"] = row[field]
        threshold_scores.append(wide)

    return {
        "video_scores": video_scores,
        "sport_scores": sport_scores,
        "overall_scores": overall_scores,
        "threshold_scores": threshold_scores,
        "leaderboard": list(_rank(overall_scores, primary)),
    }


def markdown_summary(payload):
    """用同一份数据生成可直接阅读的百分制总表。"""
    meta = payload["metadata"]
    labels = [threshold_label(t) for t in meta["tiou_thresholds"]]
    primary = threshold_label(meta["primary_tiou"])
    ranks = {(r["task"], r["configuration"]): r["rank"] for r in payload["leaderboard"]}
    rows = sorted(payload["threshold_scores"], key=lambda r: (
        r["task"], ranks.get((r["task"], r["configuration"]), float("inf")), r["configuration"]))
    lines = [
        f'# {meta["benchmark"]} 评分汇总',
        "",
        f'数据集 {meta["dataset_version"]} · 评估版本 {meta["evaluation_version"]} · '
        f'{len(meta["videos"])} 个视频 · {meta["groups"]} 组任务与配置 · '
        f'{meta["run_count"]} 份有效预测 · {meta["score_count"]} 个单次分数',
        "",
        f'各列为 tIoU 阈值，分数采用百分制。按主阈值 {primary} 的视频等权总分在各任务内排名。'
        '只有覆盖全部视频并达到预期运行次数的配置参与排名。缺失分数显示为 —。',
        "",
    ]
    for prefix, title in [("tiou", "视频等权"), ("sport_macro", "球类等权")]:
        ranked = prefix == "tiou"
        header = ["任务", "配置"] + (["名次"] if ranked else []) + labels + ["状态", "覆盖率"]
        align = ["---", "---"] + ["---:"] * (len(header) - 2)
        lines.extend([f"## {title}", "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(align) + " |"])
        for row in rows:
            key = row["task"], row["configuration"]
            values = [row[f"{prefix}_{label}"] for label in labels]
            cells = list(key) + ([str(ranks.get(key, "—"))] if ranked else [])
            cells.extend("—" if v is None else f"{v * 100:.2f}" for v in values)
            cells.extend([row["status"], f'{row["coverage"]:.1%}'])
            lines.append("| " + " | ".join(s.replace("|", "&#124;") for s in cells) + " |")
        lines.append("")
    lines.extend(["[分球类](sport_scores.csv) · [逐视频](video_scores.csv) · "
                  "[逐次](run_scores.csv) · [运行检查](evaluation_report.csv)", ""])
    return "\n".join(lines)

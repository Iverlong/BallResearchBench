#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量运行 event_level_evaluator.py，并按 task / 配置 / 视频汇总三次均分。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import Dict, Iterable, List, Sequence

import event_level_evaluator as evaluator


TASKS = ("task1", "task2", "task3")
CONFIGURATIONS = ("minimax", "opencode", "codex", "claude")
DURATION_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s+(\d+(?:\.\d+)?)\s*秒?\s*$")
NUMBER_RE = re.compile(r"(\d+)")


def natural_key(path: Path) -> List[object]:
    return [int(part) if part.isdigit() else part.lower() for part in NUMBER_RE.split(path.name)]


def load_durations(path: Path) -> Dict[str, float]:
    durations: Dict[str, float] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = DURATION_RE.match(line)
        if not match:
            raise ValueError(f"视频时长文件第 {line_number} 行格式无效：{line!r}")
        video, seconds = match.groups()
        if video in durations:
            raise ValueError(f"视频时长重复：{video}")
        durations[video] = float(seconds)
    if len(durations) != 13:
        raise ValueError(f"视频时长应有 13 项，实际为 {len(durations)} 项")
    return durations


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"没有可写入的数据：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_score(value: float, label: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} 超出 [0, 1]：{value}")


def evaluate_all(root: Path) -> Dict[str, object]:
    durations = load_durations(root / "视频时长.txt")
    videos = list(durations)
    expected_videos = set(videos)
    answer_root = root / "answer"

    gt_csvs: Dict[str, Path] = {}
    gt_events: Dict[str, Sequence[evaluator.Event]] = {}
    for video in videos:
        gt_csv = evaluator.resolve_gt_csv(answer_root / video)
        gt_csvs[video] = gt_csv
        gt_events[video] = evaluator.load_events(gt_csv)

    run_rows: List[Dict[str, object]] = []
    average_rows: List[Dict[str, object]] = []

    for task in TASKS:
        for configuration in CONFIGURATIONS:
            task_dir = root / f"{task}_{configuration}"
            if not task_dir.is_dir():
                raise FileNotFoundError(f"缺少任务目录：{task_dir}")
            actual_videos = {path.name for path in task_dir.iterdir() if path.is_dir()}
            if actual_videos != expected_videos:
                raise ValueError(
                    f"{task_dir} 视频目录不完整；缺少={sorted(expected_videos - actual_videos)}，"
                    f"多余={sorted(actual_videos - expected_videos)}"
                )

            for video in videos:
                pred_dir = task_dir / video
                prediction_csvs = sorted(pred_dir.glob("*.csv"), key=natural_key)
                if len(prediction_csvs) != 3:
                    raise ValueError(f"{pred_dir} 应有 3 个预测 CSV，实际为 {len(prediction_csvs)} 个")

                video_runs: List[Dict[str, object]] = []
                for run_number, prediction_csv in enumerate(prediction_csvs, 1):
                    pred_events = evaluator.load_events(prediction_csv)
                    result, _ = evaluator.evaluate_pair(
                        gt_events=gt_events[video],
                        pred_events=pred_events,
                        prediction_file=prediction_csv,
                        video_duration=durations[video],
                        tiou_threshold=0.5,
                        hit_weight=0.50,
                        miss_weight=0.50,
                    )
                    result_values = asdict(result)
                    validate_score(result.final_score, str(prediction_csv))
                    row: Dict[str, object] = {
                        "task": task,
                        "configuration": configuration,
                        "video": video,
                        "run_number": run_number,
                        "run_file": prediction_csv.name,
                        "video_duration": durations[video],
                        "gt_file": gt_csvs[video].name,
                    }
                    row.update(result_values)
                    run_rows.append(row)
                    video_runs.append(row)

                average_score = fmean(float(row["final_score"]) for row in video_runs)
                validate_score(average_score, f"{task}/{configuration}/{video} average")
                average_rows.append(
                    {
                        "task": task,
                        "configuration": configuration,
                        "video": video,
                        "video_duration": durations[video],
                        "run1_file": video_runs[0]["run_file"],
                        "run1_score": video_runs[0]["final_score"],
                        "run2_file": video_runs[1]["run_file"],
                        "run2_score": video_runs[1]["final_score"],
                        "run3_file": video_runs[2]["run_file"],
                        "run3_score": video_runs[2]["final_score"],
                        "average_score": average_score,
                        "average_f1_hit": fmean(float(row["f1_hit"]) for row in video_runs),
                        "average_f1_miss": fmean(float(row["f1_miss"]) for row in video_runs),
                        "average_s_none": fmean(float(row["s_none"]) for row in video_runs),
                    }
                )

    if len(run_rows) != 468:
        raise ValueError(f"单次结果应为 468 条，实际为 {len(run_rows)} 条")
    if len(average_rows) != 156:
        raise ValueError(f"视频均分应为 156 条，实际为 {len(average_rows)} 条")

    return {
        "metadata": {
            "evaluator": str(root / "event_level_evaluator.py"),
            "duration_file": str(root / "视频时长.txt"),
            "answer_root": str(answer_root),
            "tiou_threshold": 0.5,
            "hit_weight": 0.50,
            "miss_weight": 0.50,
            "s_none_in_final_score": False,
            "tasks": list(TASKS),
            "configurations": list(CONFIGURATIONS),
            "videos": videos,
            "run_count": len(run_rows),
            "average_count": len(average_rows),
        },
        "run_rows": run_rows,
        "average_rows": average_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = evaluate_all(root)
    json_path = output_dir / "event_level_scores.json"
    run_csv_path = output_dir / "event_level_run_scores.csv"
    average_csv_path = output_dir / "event_level_video_average_scores.csv"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(run_csv_path, payload["run_rows"])
    write_csv(average_csv_path, payload["average_rows"])

    print(json.dumps({
        "run_count": payload["metadata"]["run_count"],
        "average_count": payload["metadata"]["average_count"],
        "json": str(json_path),
        "run_csv": str(run_csv_path),
        "average_csv": str(average_csv_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BallResearchBench 事件级评价脚本

评价协议：
1. 计算所有 GT 事件与所有预测事件之间的时间 IoU（tIoU）。
2. 仅保留 tIoU >= 阈值（默认 0.5）的候选组合。
3. 使用 Hungarian algorithm 做全局一对一匹配，使匹配对的总 tIoU 最大。
4. 匹配后按类别统计：
   - 时间匹配且类别相同：TP_该类别 + 1
   - 时间匹配但类别不同：FN_真实类别 + 1，FP_预测类别 + 1
   - 未匹配 GT：FN_真实类别 + 1
   - 未匹配 Prediction：FP_预测类别 + 1
5. 分别计算 F1_hit 和 F1_miss。
6. Non-event 区域由完整视频减去 hit/miss 事件区间得到（仅保留为诊断指标）：
       S_none = GT non-event 与 Pred non-event 的重叠时长 / GT non-event 总时长
7. 综合分数：
       Score = 0.50 * F1_hit + 0.50 * F1_miss

依赖：
    pip install pandas numpy scipy

用法：
    python event_level_evaluator.py <预测CSV或文件夹> <GT CSV或文件夹> <视频总时长(秒)>

示例：
    python event_level_evaluator.py pred.csv gt_converted.csv 120
    python event_level_evaluator.py ./pred_runs ./answer_folder 120 --tiou 0.5
    python event_level_evaluator.py ./pred_runs gt.csv 120 --save-dir ./evaluation_output

CSV 至少包含以下三列（支持常见别名）：
    start_time, end_time, result
其中 result 只能为 hit 或 miss。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.optimize import linear_sum_assignment
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "缺少 scipy，无法进行全局 Hungarian 一对一匹配。请先运行：pip install scipy"
    ) from exc


VALID_LABELS = ("hit", "miss")

COLUMN_ALIASES = {
    "event_id": ("index", "id", "event_id", "eventid", "idx", "序号"),
    "start_time": (
        "start_time",
        "start",
        "starttime",
        "start_sec",
        "start_seconds",
        "开始时间",
    ),
    "end_time": (
        "end_time",
        "end",
        "endtime",
        "end_sec",
        "end_seconds",
        "结束时间",
    ),
    "result": ("result", "event_result", "label", "outcome", "事件结果", "结果"),
}


@dataclass(frozen=True)
class Event:
    event_id: str
    start: float
    end: float
    label: str
    source_row: int

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Match:
    gt_index: int
    pred_index: int
    tiou: float


@dataclass
class ClassMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0


@dataclass
class EvaluationResult:
    prediction_file: str
    gt_events: int
    pred_events: int
    gt_hit: int
    gt_miss: int
    pred_hit: int
    pred_miss: int
    temporal_matches: int
    label_correct_matches: int
    mean_matched_tiou: float
    tp_hit: int
    fp_hit: int
    fn_hit: int
    precision_hit: float
    recall_hit: float
    f1_hit: float
    tp_miss: int
    fp_miss: int
    fn_miss: int
    precision_miss: float
    recall_miss: float
    f1_miss: float
    s_none: float
    final_score: float


def normalize_column_name(name: object) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def parse_time(value: object) -> float:
    """支持秒数、MM:SS、HH:MM:SS。"""
    if pd.isna(value):
        raise ValueError("时间值为空")

    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"时间值不是有限数：{value!r}")
        return result

    text = str(value).strip()
    if not text:
        raise ValueError("时间值为空字符串")

    try:
        result = float(text)
        if not math.isfinite(result):
            raise ValueError
        return result
    except ValueError:
        pass

    parts = text.split(":")
    try:
        nums = [float(part.strip()) for part in parts]
    except ValueError as exc:
        raise ValueError(f"无法解析时间格式：{value!r}") from exc

    if len(nums) == 2:
        minute, second = nums
        result = minute * 60.0 + second
    elif len(nums) == 3:
        hour, minute, second = nums
        result = hour * 3600.0 + minute * 60.0 + second
    else:
        raise ValueError(f"无法解析时间格式：{value!r}")

    if not math.isfinite(result):
        raise ValueError(f"时间值不是有限数：{value!r}")
    return result


def detect_header(csv_path: Path) -> bool:
    """根据首行是否包含已知列名判断 CSV 是否有表头。"""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row or all(not str(cell).strip() for cell in row):
                continue
            normalized = {normalize_column_name(cell) for cell in row}
            known = {
                normalize_column_name(alias)
                for aliases in COLUMN_ALIASES.values()
                for alias in aliases
            }
            return bool(normalized & known)
    raise ValueError(f"CSV 文件为空：{csv_path}")


def resolve_columns(df: pd.DataFrame, csv_path: Path) -> Dict[str, str]:
    normalized_to_original = {
        normalize_column_name(column): str(column) for column in df.columns
    }
    resolved: Dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = normalize_column_name(alias)
            if key in normalized_to_original:
                resolved[canonical] = normalized_to_original[key]
                break

    missing = [name for name in ("start_time", "end_time", "result") if name not in resolved]
    if missing:
        raise ValueError(
            f"{csv_path} 缺少必要列 {missing}。当前列为：{list(df.columns)}"
        )
    return resolved


def load_events(csv_path: Path) -> List[Event]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到 CSV：{csv_path}")

    has_header = detect_header(csv_path)
    if has_header:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    else:
        df = pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            header=None,
            names=["index", "start_time", "end_time", "result"],
        )

    columns = resolve_columns(df, csv_path)
    events: List[Event] = []

    for row_number, (_, row) in enumerate(df.iterrows(), start=2 if has_header else 1):
        try:
            start = parse_time(row[columns["start_time"]])
            end = parse_time(row[columns["end_time"]])
        except ValueError as exc:
            raise ValueError(f"{csv_path} 第 {row_number} 行时间无效：{exc}") from exc

        if start < 0:
            raise ValueError(f"{csv_path} 第 {row_number} 行开始时间不能小于 0：{start}")
        if end <= start:
            raise ValueError(
                f"{csv_path} 第 {row_number} 行结束时间必须大于开始时间：{start} -> {end}"
            )

        label = str(row[columns["result"]]).strip().lower()
        if label not in VALID_LABELS:
            raise ValueError(
                f"{csv_path} 第 {row_number} 行 result 必须是 hit 或 miss，实际为：{label!r}"
            )

        if "event_id" in columns and not pd.isna(row[columns["event_id"]]):
            event_id = str(row[columns["event_id"]]).strip()
        else:
            event_id = str(len(events) + 1)

        events.append(
            Event(
                event_id=event_id,
                start=start,
                end=end,
                label=label,
                source_row=row_number,
            )
        )

    return events


def temporal_iou(a: Event, b: Event) -> float:
    intersection = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return intersection / union if union > 0 else 0.0


def build_tiou_matrix(gt_events: Sequence[Event], pred_events: Sequence[Event]) -> np.ndarray:
    matrix = np.zeros((len(gt_events), len(pred_events)), dtype=float)
    for i, gt_event in enumerate(gt_events):
        for j, pred_event in enumerate(pred_events):
            matrix[i, j] = temporal_iou(gt_event, pred_event)
    return matrix


def global_one_to_one_match(
    gt_events: Sequence[Event],
    pred_events: Sequence[Event],
    tiou_threshold: float,
    *,
    tiou_matrix: Optional[np.ndarray] = None,
) -> Tuple[List[Match], np.ndarray]:
    """
    对所有 GT × Prediction 计算 tIoU，并使用 Hungarian algorithm 最大化总 tIoU。
    低于阈值的边权置为 0，最终不会保留为有效匹配。
    """
    matrix = tiou_matrix if tiou_matrix is not None else build_tiou_matrix(gt_events, pred_events)
    if matrix.shape != (len(gt_events), len(pred_events)):
        raise ValueError("tIoU 矩阵与事件数量不一致")
    if matrix.size == 0:
        return [], matrix

    valid_weights = np.where(matrix >= tiou_threshold, matrix, 0.0)

    # linear_sum_assignment 默认求最小成本，因此使用负权重实现最大化。
    row_indices, col_indices = linear_sum_assignment(-valid_weights)

    matches = [
        Match(gt_index=int(i), pred_index=int(j), tiou=float(matrix[i, j]))
        for i, j in zip(row_indices, col_indices)
        if matrix[i, j] >= tiou_threshold
    ]
    return matches, matrix


def calculate_prf(tp: int, fp: int, fn: int) -> ClassMetrics:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return ClassMetrics(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def score_matches(
    gt_events: Sequence[Event],
    pred_events: Sequence[Event],
    matches: Sequence[Match],
) -> Tuple[Dict[str, ClassMetrics], int]:
    raw = {
        label: {"tp": 0, "fp": 0, "fn": 0}
        for label in VALID_LABELS
    }

    matched_gt = set()
    matched_pred = set()
    correct_label_matches = 0

    for match in matches:
        gt_event = gt_events[match.gt_index]
        pred_event = pred_events[match.pred_index]
        matched_gt.add(match.gt_index)
        matched_pred.add(match.pred_index)

        if gt_event.label == pred_event.label:
            raw[gt_event.label]["tp"] += 1
            correct_label_matches += 1
        else:
            raw[gt_event.label]["fn"] += 1
            raw[pred_event.label]["fp"] += 1

    for i, gt_event in enumerate(gt_events):
        if i not in matched_gt:
            raw[gt_event.label]["fn"] += 1

    for j, pred_event in enumerate(pred_events):
        if j not in matched_pred:
            raw[pred_event.label]["fp"] += 1

    metrics = {
        label: calculate_prf(**raw[label])
        for label in VALID_LABELS
    }
    return metrics, correct_label_matches


def merge_intervals(intervals: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    sorted_intervals = sorted(intervals, key=lambda item: (item[0], item[1]))
    if not sorted_intervals:
        return []

    merged: List[Tuple[float, float]] = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def event_intervals_within_video(
    events: Sequence[Event], video_duration: float
) -> List[Tuple[float, float]]:
    clipped = []
    for event in events:
        start = max(0.0, min(event.start, video_duration))
        end = max(0.0, min(event.end, video_duration))
        if end > start:
            clipped.append((start, end))
    return merge_intervals(clipped)


def complement_intervals(
    intervals: Sequence[Tuple[float, float]], video_duration: float
) -> List[Tuple[float, float]]:
    if video_duration <= 0:
        raise ValueError("视频总时长必须大于 0")

    if not intervals:
        return [(0.0, video_duration)]

    complements: List[Tuple[float, float]] = []
    cursor = 0.0
    for start, end in intervals:
        if start > cursor:
            complements.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < video_duration:
        complements.append((cursor, video_duration))
    return complements


def interval_total(intervals: Sequence[Tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def interval_overlap_total(
    intervals_a: Sequence[Tuple[float, float]],
    intervals_b: Sequence[Tuple[float, float]],
) -> float:
    i = 0
    j = 0
    overlap = 0.0
    while i < len(intervals_a) and j < len(intervals_b):
        a_start, a_end = intervals_a[i]
        b_start, b_end = intervals_b[j]
        start = max(a_start, b_start)
        end = min(a_end, b_end)
        if end > start:
            overlap += end - start

        if a_end < b_end:
            i += 1
        else:
            j += 1
    return overlap


def calculate_non_event_score(
    gt_events: Sequence[Event],
    pred_events: Sequence[Event],
    video_duration: float,
) -> float:
    gt_event_intervals = event_intervals_within_video(gt_events, video_duration)
    pred_event_intervals = event_intervals_within_video(pred_events, video_duration)

    gt_none = complement_intervals(gt_event_intervals, video_duration)
    pred_none = complement_intervals(pred_event_intervals, video_duration)

    gt_none_duration = interval_total(gt_none)
    pred_none_duration = interval_total(pred_none)
    none_overlap = interval_overlap_total(gt_none, pred_none)

    if gt_none_duration > 0:
        return none_overlap / gt_none_duration

    # 极端情况：GT 覆盖整段视频，没有 non-event。
    return 1.0 if pred_none_duration == 0 else 0.0


def evaluate_pair(
    gt_events: Sequence[Event],
    pred_events: Sequence[Event],
    prediction_file: Path,
    video_duration: float,
    tiou_threshold: float,
    hit_weight: float,
    miss_weight: float,
    *,
    tiou_matrix: Optional[np.ndarray] = None,
    include_match_rows: bool = True,
) -> Tuple[EvaluationResult, List[Dict[str, object]]]:
    matches, _ = global_one_to_one_match(
        gt_events, pred_events, tiou_threshold, tiou_matrix=tiou_matrix
    )
    metrics, correct_label_matches = score_matches(gt_events, pred_events, matches)
    s_none = calculate_non_event_score(gt_events, pred_events, video_duration)

    hit = metrics["hit"]
    miss = metrics["miss"]
    final_score = hit_weight * hit.f1 + miss_weight * miss.f1

    mean_matched_tiou = (
        sum(match.tiou for match in matches) / len(matches)
        if matches
        else 0.0
    )

    result = EvaluationResult(
        prediction_file=str(prediction_file),
        gt_events=len(gt_events),
        pred_events=len(pred_events),
        gt_hit=sum(event.label == "hit" for event in gt_events),
        gt_miss=sum(event.label == "miss" for event in gt_events),
        pred_hit=sum(event.label == "hit" for event in pred_events),
        pred_miss=sum(event.label == "miss" for event in pred_events),
        temporal_matches=len(matches),
        label_correct_matches=correct_label_matches,
        mean_matched_tiou=mean_matched_tiou,
        tp_hit=hit.tp,
        fp_hit=hit.fp,
        fn_hit=hit.fn,
        precision_hit=hit.precision,
        recall_hit=hit.recall,
        f1_hit=hit.f1,
        tp_miss=miss.tp,
        fp_miss=miss.fp,
        fn_miss=miss.fn,
        precision_miss=miss.precision,
        recall_miss=miss.recall,
        f1_miss=miss.f1,
        s_none=s_none,
        final_score=final_score,
    )

    match_rows = (build_match_rows(gt_events, pred_events, matches, prediction_file)
                  if include_match_rows else [])
    return result, match_rows


def build_match_rows(
    gt_events: Sequence[Event],
    pred_events: Sequence[Event],
    matches: Sequence[Match],
    prediction_file: Path,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    matched_gt = {match.gt_index for match in matches}
    matched_pred = {match.pred_index for match in matches}

    for match in sorted(matches, key=lambda item: (item.gt_index, item.pred_index)):
        gt_event = gt_events[match.gt_index]
        pred_event = pred_events[match.pred_index]
        rows.append(
            {
                "prediction_file": str(prediction_file),
                "status": "TP" if gt_event.label == pred_event.label else "CLASS_MISMATCH",
                "gt_id": gt_event.event_id,
                "gt_start": gt_event.start,
                "gt_end": gt_event.end,
                "gt_label": gt_event.label,
                "pred_id": pred_event.event_id,
                "pred_start": pred_event.start,
                "pred_end": pred_event.end,
                "pred_label": pred_event.label,
                "tiou": match.tiou,
                "label_correct": gt_event.label == pred_event.label,
            }
        )

    for i, gt_event in enumerate(gt_events):
        if i not in matched_gt:
            rows.append(
                {
                    "prediction_file": str(prediction_file),
                    "status": "UNMATCHED_GT_FN",
                    "gt_id": gt_event.event_id,
                    "gt_start": gt_event.start,
                    "gt_end": gt_event.end,
                    "gt_label": gt_event.label,
                    "pred_id": "",
                    "pred_start": "",
                    "pred_end": "",
                    "pred_label": "",
                    "tiou": "",
                    "label_correct": False,
                }
            )

    for j, pred_event in enumerate(pred_events):
        if j not in matched_pred:
            rows.append(
                {
                    "prediction_file": str(prediction_file),
                    "status": "UNMATCHED_PRED_FP",
                    "gt_id": "",
                    "gt_start": "",
                    "gt_end": "",
                    "gt_label": "",
                    "pred_id": pred_event.event_id,
                    "pred_start": pred_event.start,
                    "pred_end": pred_event.end,
                    "pred_label": pred_event.label,
                    "tiou": "",
                    "label_correct": False,
                }
            )

    return rows


def resolve_gt_csv(gt_path: Path) -> Path:
    if gt_path.is_file():
        return gt_path
    if not gt_path.is_dir():
        raise FileNotFoundError(f"找不到 GT 路径：{gt_path}")

    converted = sorted(gt_path.glob("*_converted.csv"))
    if len(converted) == 1:
        return converted[0]
    if len(converted) > 1:
        raise ValueError(
            f"GT 文件夹中存在多个 *_converted.csv，请直接指定其中一个：{converted}"
        )

    csv_files = sorted(gt_path.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]
    raise ValueError(
        f"无法在 {gt_path} 中唯一确定 GT CSV，请直接传入具体文件路径。"
    )


def collect_prediction_csvs(pred_path: Path, gt_csv: Path) -> List[Path]:
    if pred_path.is_file():
        return [pred_path]
    if not pred_path.is_dir():
        raise FileNotFoundError(f"找不到预测路径：{pred_path}")

    files = []
    for path in sorted(pred_path.rglob("*.csv")):
        if path.resolve() == gt_csv.resolve():
            continue
        if path.name.endswith("_converted.csv"):
            continue
        if path.name.endswith("_summary.csv") or path.name.endswith("_matches.csv"):
            continue
        files.append(path)

    if not files:
        raise ValueError(f"在预测文件夹 {pred_path} 下没有找到可评价的 CSV")
    return files


def percent(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def print_result(result: EvaluationResult, tiou_threshold: float) -> None:
    print("\n" + "=" * 78)
    print(f"预测文件：{result.prediction_file}")
    print(f"tIoU 阈值：{tiou_threshold:.2f}")
    print("-" * 78)
    print(
        f"GT 事件：{result.gt_events}（hit={result.gt_hit}, miss={result.gt_miss}） | "
        f"Pred 事件：{result.pred_events}（hit={result.pred_hit}, miss={result.pred_miss}）"
    )
    print(
        f"时间匹配数：{result.temporal_matches} | "
        f"其中类别正确：{result.label_correct_matches} | "
        f"已匹配平均 tIoU：{result.mean_matched_tiou:.4f}"
    )
    print("-" * 78)
    print(
        "Hit : "
        f"TP={result.tp_hit}, FP={result.fp_hit}, FN={result.fn_hit}, "
        f"P={percent(result.precision_hit)}, R={percent(result.recall_hit)}, "
        f"F1={percent(result.f1_hit)}"
    )
    print(
        "Miss: "
        f"TP={result.tp_miss}, FP={result.fp_miss}, FN={result.fn_miss}, "
        f"P={percent(result.precision_miss)}, R={percent(result.recall_miss)}, "
        f"F1={percent(result.f1_miss)}"
    )
    print(f"S_none（诊断项，不计入最终分数）：{percent(result.s_none)}")
    print(f"最终 Score：{percent(result.final_score)}")


def save_outputs(
    results: Sequence[EvaluationResult],
    all_match_rows: Sequence[Dict[str, object]],
    save_dir: Path,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    summary_path = save_dir / "evaluation_summary.csv"
    matches_path = save_dir / "evaluation_matches.csv"

    pd.DataFrame([asdict(result) for result in results]).to_csv(
        summary_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_match_rows).to_csv(
        matches_path, index=False, encoding="utf-8-sig"
    )

    print("\n已保存：")
    print(f"  汇总结果：{summary_path}")
    print(f"  匹配明细：{matches_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于全局一对一 tIoU 匹配计算 F1_hit、F1_miss 和综合分数；S_none 仅作诊断。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("pred_path", type=Path, help="预测 CSV，或包含多个预测 CSV 的文件夹")
    parser.add_argument("gt_path", type=Path, help="GT CSV，或包含唯一 GT CSV 的文件夹")
    parser.add_argument("video_duration", type=float, help="视频总时长，单位为秒")
    parser.add_argument("--tiou", type=float, default=0.5, help="时间 IoU 匹配阈值")
    parser.add_argument("--hit-weight", type=float, default=0.50, help="F1_hit 权重")
    parser.add_argument("--miss-weight", type=float, default=0.50, help="F1_miss 权重")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="可选：保存 evaluation_summary.csv 和 evaluation_matches.csv 的目录",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.video_duration <= 0:
        raise ValueError("video_duration 必须大于 0")
    if not 0.0 <= args.tiou <= 1.0:
        raise ValueError("--tiou 必须位于 [0, 1]")

    weights = (args.hit_weight, args.miss_weight)
    if any(weight < 0 for weight in weights):
        raise ValueError("两个权重均不能小于 0")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"两个权重之和必须为 1，当前为 {sum(weights):.10f}"
        )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        validate_args(args)
        gt_csv = resolve_gt_csv(args.gt_path)
        prediction_csvs = collect_prediction_csvs(args.pred_path, gt_csv)
        gt_events = load_events(gt_csv)

        print(f"GT 文件：{gt_csv}")
        print(f"视频时长：{args.video_duration:.3f} 秒")
        print(f"tIoU 阈值：{args.tiou:.2f}")
        print(
            "综合权重："
            f"hit={args.hit_weight:.2f}, miss={args.miss_weight:.2f}"
        )
        print(f"待评价预测文件数：{len(prediction_csvs)}")

        results: List[EvaluationResult] = []
        all_match_rows: List[Dict[str, object]] = []

        for prediction_csv in prediction_csvs:
            pred_events = load_events(prediction_csv)
            result, match_rows = evaluate_pair(
                gt_events=gt_events,
                pred_events=pred_events,
                prediction_file=prediction_csv,
                video_duration=args.video_duration,
                tiou_threshold=args.tiou,
                hit_weight=args.hit_weight,
                miss_weight=args.miss_weight,
            )
            results.append(result)
            all_match_rows.extend(match_rows)
            print_result(result, args.tiou)

        if len(results) > 1:
            print("\n" + "=" * 78)
            print("多个预测文件的平均结果（各文件等权平均）")
            print("-" * 78)
            print(f"平均 F1_hit：{percent(float(np.mean([r.f1_hit for r in results])))}")
            print(f"平均 F1_miss：{percent(float(np.mean([r.f1_miss for r in results])))}")
            print(
                "平均 S_none（诊断项，不计入最终分数）："
                f"{percent(float(np.mean([r.s_none for r in results])))}"
            )
            print(f"平均 Score：{percent(float(np.mean([r.final_score for r in results])))}")

        if args.save_dir is not None:
            save_outputs(results, all_match_rows, args.save_dir)

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

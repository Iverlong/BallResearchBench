#!/usr/bin/env python3
"""统计每段视频的真实标注、检查事件区间，并合并视频元数据。"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Union


ZERO = Decimal(0)
QA_FIELDS = ("video_id", "annotation_file", "severity", "issue", "csv_row",
             "event_id", "start_time", "end_time", "event_duration", "result", "detail")
KEYS = ("video_id", "sport", "duration", "annotation_file", "status",
        "error_count", "warning_count")


@dataclass(frozen=True)
class Event:
    row: int
    event_id: str
    start: Union[str, Decimal]
    end: Union[str, Decimal]
    result: str

    @property
    def length(self):
        if isinstance(self.start, Decimal) and isinstance(self.end, Decimal):
            return self.end - self.start
        return None


def seconds(text):
    parts = str(text).strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError("时间格式无效")
    total = ZERO
    for part in parts:
        try:
            value = Decimal(part.strip())
        except InvalidOperation as exc:
            raise ValueError("时间为空或格式无效") from exc
        if not value.is_finite() or value < 0 or not math.isfinite(float(value)):
            raise ValueError("时间必须是非负有限数")
        total = total * 60 + value
    return total


def read_metadata(path, selected):
    if path.is_dir():
        path = path / "video_metadata.json"
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("元数据应包含至少一个视频")
    seen = set()
    videos = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("每条视频元数据应为一个对象")
        key = str(row.get("video_id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_]+", key) or key.lower() in seen:
            raise ValueError(f"视频 ID 缺失、非法或重复 {key!r}")
        seen.add(key.lower())
        if selected is not None and key != selected:
            continue
        duration = seconds(row.get("duration"))
        if duration <= 0:
            raise ValueError(f"{key} 的视频时长必须大于零")
        videos.append(dict(row, video_id=key, sport=row.get("sport") or "",
                           duration=float(duration)))
    if not videos:
        raise ValueError(f"元数据中找不到视频 {selected!r}")
    return videos


def annotation_path(root, video_id):
    folder = root / video_id
    candidates = sorted(folder.glob("*_converted.csv")) or sorted(folder.glob("*.csv"))
    if len(candidates) != 1:
        raise ValueError(f"需要唯一的标注 CSV，实际找到 {len(candidates)} 个")
    return candidates[0]


def read_events(path, duration, report):
    events = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if (not {"start_time", "end_time", "result"}.issubset(fields)
                or len(fields) != len(set(fields))):
            raise ValueError("需要不重复的表头，包含 start_time、end_time 和 result")
        for row in reader:
            line = reader.line_num
            label = (row.get("result") or "").strip().lower()
            raw = Event(line, row.get("index") or "", row.get("start_time") or "",
                        row.get("end_time") or "", label)
            if None in row or None in row.values():
                report("error", "column_count", "字段数量与表头不符", raw)
                continue
            if label not in {"hit", "miss"}:
                report("error", "invalid_label", "结果必须是 hit 或 miss", raw)
                continue
            try:
                start, end = seconds(raw.start), seconds(raw.end)
            except ValueError as exc:
                report("error", "invalid_time", str(exc), raw)
                continue
            event = replace(raw, start=start, end=end)
            if end <= start:
                report("error", "invalid_interval", "结束时间必须晚于开始时间", event)
            elif end > duration:
                report("error", "out_of_bounds", f"结束时间超过视频时长 {duration} 秒", event)
            else:
                events.append(event)
    return events


def check_events(events, report):
    seen, ids = {}, {}
    previous = None
    for event in events:
        key = event.start, event.end, event.result
        if key in seen:
            report("warning", "duplicate_event", f"与第 {seen[key]} 行事件完全相同", event)
        seen.setdefault(key, event.row)
        if event.event_id:
            if event.event_id in ids:
                report("warning", "duplicate_id", f"与第 {ids[event.event_id]} 行编号相同", event)
            ids.setdefault(event.event_id, event.row)
        if previous and event.start < previous.start:
            report("warning", "out_of_order", f"开始时间早于第 {previous.row} 行", event)
        previous = event

    if len(events) >= 4:
        q1, _, q3 = statistics.quantiles([e.length for e in events], method="inclusive")
        margin = Decimal("1.5") * (q3 - q1)
        if margin > 0:
            low, high = q1 - margin, q3 + margin
            for event in events:
                if not low <= event.length <= high:
                    report("warning", "duration_outlier",
                           f"时长 {event.length} 秒，超出本视频统计参考范围 "
                           f"[{low:.6f}, {high:.6f}] 秒，建议复核", event)


def merge_coverage(events, report):
    """按开始时间合并区间，保留覆盖到最远终点的事件用于定位重叠。"""
    intervals = []
    furthest = None
    for event in sorted(events, key=lambda e: (e.start, e.row)):
        if not intervals or event.start > intervals[-1][1]:
            intervals.append([event.start, event.end])
            furthest = event
            continue
        if event.start < furthest.end:
            report("warning", "overlap", f"与第 {furthest.row} 行区间重叠", event)
        if event.end > furthest.end:
            intervals[-1][1] = event.end
            furthest = event
    return intervals


def metrics(events, intervals, duration):
    lengths = [e.length for e in events]
    n = len(events)
    hit = [e.length for e in events if e.result == "hit"]
    miss = [e.length for e in events if e.result == "miss"]
    coverage = sum((end - start for start, end in intervals), ZERO)
    gaps = [b[0] - a[1] for a, b in zip(intervals, intervals[1:])]
    values = {
        "total_events": n,
        "hit_count": len(hit), "miss_count": len(miss),
        "hit_rate": len(hit) / n if n else None,
        "miss_rate": len(miss) / n if n else None,
        "events_per_minute": n * 60 / duration,
        "hit_duration": sum(hit, ZERO), "miss_duration": sum(miss, ZERO),
        "total_event_duration": sum(lengths, ZERO),
        "event_coverage_duration": coverage,
        "background_duration": duration - coverage,
        "event_coverage_ratio": coverage / duration,
        "mean_hit_duration": statistics.mean(hit) if hit else None,
        "mean_miss_duration": statistics.mean(miss) if miss else None,
        "mean_event_duration": statistics.mean(lengths) if n else None,
        "min_event_duration": min(lengths, default=None),
        "max_event_duration": max(lengths, default=None),
        "std_event_duration": statistics.stdev(lengths) if n > 1 else None,
        "mean_event_gap": statistics.mean(gaps) if gaps else None,
    }
    return {k: float(v) if isinstance(v, Decimal) else v for k, v in values.items()}


def analyze(video, root):
    key = video["video_id"]
    duration = Decimal(str(video["duration"]))
    filename = ""
    issues = []

    def report(severity, issue, detail, event=None):
        issues.append(dict(video_id=key, annotation_file=filename, severity=severity,
                           issue=issue, csv_row=event.row if event else None,
                           event_id=event.event_id if event else None,
                           start_time=event.start if event else None,
                           end_time=event.end if event else None,
                           event_duration=event.length if event else None,
                           result=event.result if event else None, detail=detail))

    try:
        path = annotation_path(root, key)
        filename = path.relative_to(root).as_posix()
        events = read_events(path, duration, report)
        check_events(events, report)
        intervals = merge_coverage(events, report)
    except (OSError, ValueError, csv.Error) as exc:
        report("error", "annotation_file", str(exc))
    counts = Counter(x["severity"] for x in issues)
    row = dict(video_id=key, sport=video["sport"], duration=video["duration"],
               annotation_file=filename, status="error" if counts["error"] else
               ("review" if issues else "ok"), error_count=counts["error"],
               warning_count=counts["warning"])
    if not counts["error"]:
        row.update(metrics(events, intervals, duration))
    return row, sorted(issues, key=lambda x: x["csv_row"] or 0)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def publish(dest, videos, stats, manifest, issues):
    fields = list(KEYS) + list(metrics([], [], Decimal(1)))
    extra = list(dict.fromkeys(k for video in videos for k in video if k not in fields))
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest)) as temp:
        folder = Path(temp)
        for name, rows, columns in (("ground_truth_statistics", stats, fields),
                                    ("dataset_manifest", manifest, fields + extra)):
            write_csv(folder / (name + ".csv"), columns, rows)
            (folder / (name + ".json")).write_text(
                json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8")
        write_csv(folder / "annotation_quality_report.csv", QA_FIELDS, issues)
        for file in folder.iterdir():
            file.replace(dest / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="视频元数据 JSON、CSV 或含 video_metadata.json 的目录")
    parser.add_argument("answer_root", type=Path, help="标准答案根目录，按视频 ID 分目录")
    parser.add_argument("output_dir", type=Path, help="独立的报告输出目录")
    parser.add_argument("--video-id", help="仅分析一个视频，默认处理元数据中的全部视频")
    args = parser.parse_args()
    try:
        videos = read_metadata(args.metadata, args.video_id)
        root, dest = args.answer_root.resolve(), args.output_dir.resolve()
        metadata = args.metadata.resolve()
        metadata_dir = metadata if metadata.is_dir() else metadata.parent
        if dest == root or root in dest.parents or metadata_dir == dest:
            raise ValueError("请在标注目录之外单独指定报告目录")
        stats, manifest, issues = [], [], []
        for video in videos:
            row, findings = analyze(video, root)
            issues.extend(findings)
            manifest.append({**video, **row})
            if row["error_count"]:
                print(f"{row['video_id']} 有 {row['error_count']} 项错误，未统计", file=sys.stderr)
                continue
            stats.append(row)
            print(f"{row['video_id']}  {row['total_events']} 次，hit {row['hit_count']}，"
                  f"miss {row['miss_count']}，覆盖 {row['event_coverage_ratio']:.2%}，"
                  f"待复核 {row['warning_count']} 项")
        publish(dest, videos, stats, manifest, issues)
        print(f"统计完成 {len(stats)}/{len(videos)}，报告目录 {dest}")
        return 1 if len(stats) != len(videos) else 0
    except (OSError, ValueError, csv.Error, ArithmeticError) as exc:
        print(f"统计失败，{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

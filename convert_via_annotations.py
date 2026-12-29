#!/usr/bin/env python3
"""将单个 VIA 时段标注 CSV 或整个目录转换为 BallResearchBench 标准答案。"""

import argparse
import csv
import io
import json
import math
import re
import sys
import tempfile
from pathlib import Path


REQUIRED = {"temporal_segment_start", "temporal_segment_end", "metadata"}
OUTPUT = ("index", "start_time", "end_time", "result")
VIDEO_ID = re.compile(r"[A-Za-z0-9_]+")


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 字段重复 {key!r}")
        result[key] = value
    return result


def load_mapping(path):
    if path is None:
        return {}
    mapping = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(mapping, dict) or not all(isinstance(v, str) for v in mapping.values()):
        raise ValueError(f"{path} 应为从相对 CSV 路径到视频 ID 的 JSON 对象")
    return mapping


def load_durations(path):
    if path is None:
        return None
    durations = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*([A-Za-z0-9_]+)\s+(\d+(?:\.\d+)?)\s*秒?\s*", line)
        if not match:
            raise ValueError(f"{path} 第 {line_no} 行需要视频 ID 和秒数")
        video, seconds = match.groups()
        value = float(seconds)
        if video in durations or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path} 第 {line_no} 行 ID 重复或时长无效")
        durations[video] = value
    return durations


def read_header(handle):
    """返回表头及行号，普通预测和已转换的 CSV 返回 None。"""
    via = False
    for line_no, line in enumerate(handle, 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            via = via or "VGG Image Annotator" in line or "CSV_HEADER" in line
            marker = re.match(r"#\s*CSV_HEADER\s*=\s*", line)
            if not marker:
                continue
            line = line[marker.end():]
            if not line:
                raise ValueError(f"第 {line_no} 行 VIA 表头为空")
        fields = [field.strip() for field in next(csv.reader([line], strict=True))]
        if not via and not {"temporal_segment_start", "temporal_segment_end"}.intersection(fields):
            return None
        missing = REQUIRED.difference(fields)
        if missing:
            raise ValueError(f"第 {line_no} 行缺少字段 {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"第 {line_no} 行含重复列名")
        return fields, line_no
    if via:
        raise ValueError("未找到 VIA 表头")
    return None


def extract_result(text):
    metadata = json.loads(text, object_pairs_hook=unique_keys)
    label = metadata.get("TEMPORAL-SEGMENTS") if isinstance(metadata, dict) else None
    if not isinstance(label, str) or label.strip().lower() not in {"hit", "miss"}:
        raise ValueError("metadata 中的 TEMPORAL-SEGMENTS 必须为 hit 或 miss")
    return label.strip().lower()


def read_events(source):
    with source.open(encoding="utf-8-sig", newline="") as handle:
        header = read_header(handle)
        if header is None:
            return None
        fields, offset = header
        reader = csv.reader(handle, strict=True)
        events = []
        video_file = None
        try:
            for values in reader:
                if not values or (len(values) == 1 and not values[0].strip()):
                    continue
                if len(values) != len(fields):
                    raise ValueError("列数与 VIA 表头不符")
                row = dict(zip(fields, values))
                if "file_list" in row:
                    names = json.loads(row["file_list"])
                    if (not isinstance(names, list) or len(names) != 1
                            or not isinstance(names[0], str) or not names[0].strip()):
                        raise ValueError("file_list 必须只包含一个视频名")
                    if video_file is not None and names[0] != video_file:
                        raise ValueError("同一 CSV 包含多个视频，请按视频分别导出")
                    video_file = names[0]
                start = float(row["temporal_segment_start"])
                end = float(row["temporal_segment_end"])
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                    raise ValueError("起止时间须为有限秒数且 0 ≤ start < end")
                result = extract_result(row["metadata"])
                events.append((offset + reader.line_num, start, end, result))
        except (csv.Error, ValueError) as exc:
            raise ValueError(f"第 {offset + reader.line_num} 行，{exc}") from exc
        if not events:
            raise ValueError("VIA 文件没有时段标注")
        return events


def render_csv(events, duration):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(OUTPUT)
    for index, (line, start, end, result) in enumerate(events, 1):
        if duration is not None and end > duration:
            raise ValueError(f"第 {line} 行结束时间 {end} 超出视频时长 {duration} 秒")
        writer.writerow((index, start, end, result))
    return buffer.getvalue()


def plan_conversion(args):
    """全部输入通过校验后才交给写入步骤，防止后续坏文件导致部分转换。"""
    source = args.source.resolve(strict=True)
    dest = args.answer_root.resolve()
    if dest.exists() and not dest.is_dir():
        raise ValueError(f"输出路径应为目录 {dest}")
    batch = source.is_dir()
    if batch:
        if source == dest or source in dest.parents:
            raise ValueError("输出目录不能位于扫描的输入目录内")
        files = sorted(p for p in source.rglob("*") if p.suffix.lower() == ".csv" and p.is_file())
    else:
        files = [source]
    mapping = load_mapping(args.id_map)
    durations = load_durations(args.durations)
    plans = []
    used_ids = {}
    for path in files:
        key = path.relative_to(source).as_posix() if batch else path.name
        try:
            events = read_events(path)
            if events is None:
                if not batch or key in mapping:
                    raise ValueError("不是 VIA 时段标注 CSV")
                print(f"跳过非 VIA 文件 {key}")
                continue
            video = mapping.pop(key, path.stem)
            if not VIDEO_ID.fullmatch(video):
                raise ValueError("请用 --id-map 指定只含英文字母、数字和下划线的视频 ID")
            if video.lower() in used_ids:
                raise ValueError(f"视频 ID {video} 与 {used_ids[video.lower()]} 冲突")
            used_ids[video.lower()] = key
            if durations is not None and video not in durations:
                raise ValueError(f"时长清单中缺少 {video}")
            content = render_csv(events, durations[video] if durations is not None else None)
            folder = dest / video
            target = folder / (path.stem + "_converted.csv")
            if folder.resolve() != folder or target.is_symlink() or target.resolve() == path.resolve():
                raise ValueError(f"输出路径存在链接或与输入相同 {target}")
            if folder.exists() and not folder.is_dir():
                raise ValueError(f"视频目录被文件占用 {folder}")
            for old in folder.glob("*_converted.csv"):
                if old != target:
                    raise ValueError(f"该视频已有另一份标准答案 {old}")
            if target.exists():
                if target.read_text(encoding="utf-8-sig") == content:
                    content = None
                elif not args.overwrite:
                    raise ValueError(f"{target} 内容不同，请核对后再用 --overwrite")
            plans.append((key, target, content, len(events)))
        except (csv.Error, OSError, ValueError) as exc:
            raise ValueError(f"{path} — {exc}") from exc
    if mapping:
        raise ValueError(f"未匹配到映射中的输入文件 {', '.join(sorted(mapping))}")
    if not plans:
        raise ValueError(f"{source} 中没有可转换的 VIA 标注 CSV")
    return plans


def write_csv(target, content, overwrite):
    target.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8-sig")
    if not overwrite:
        # 预检之后若有其他进程创建了目标文件，也不允许覆盖。
        with target.open("xb") as handle:
            handle.write(data)
        return
    # 完整写入临时文件后再替换原件。
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as temp:
        staged = Path(temp) / "answer.csv"
        staged.write_bytes(data)
        staged.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="单个 VIA CSV 或递归扫描的目录")
    parser.add_argument("answer_root", type=Path, help="输出根目录，按视频 ID 建子目录")
    parser.add_argument("--id-map", type=Path, help="相对 CSV 路径到视频 ID 的 JSON 映射")
    parser.add_argument("--durations", type=Path, help="视频时长清单，用于检查结束时间上限")
    parser.add_argument("--dry-run", action="store_true", help="只预检，不写文件")
    parser.add_argument("--overwrite", action="store_true", help="允许更新内容不同的同名标准答案")
    args = parser.parse_args()
    try:
        plans = plan_conversion(args)
        if args.durations is None:
            print("未提供时长清单，仅检查时间值与先后关系，不检查视频上限。")
        for key, target, content, count in plans:
            if content is None:
                status = "无变化"
            elif args.dry_run:
                status = "待写入"
            else:
                write_csv(target, content, args.overwrite)
                status = "已写入"
            print(f"{status}  {key} → {target}  ({count} 条)")
        mode = "预检通过" if args.dry_run else "完成"
        print(f"{mode}，共 {len(plans)} 个视频，{sum(p[3] for p in plans)} 条事件。")
    except (OSError, ValueError, csv.Error) as exc:
        print(f"转换失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

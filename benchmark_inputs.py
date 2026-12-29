"""读取评测视频清单，定位标准答案并发现任务和配置。"""

import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, Optional, Tuple


def manifest_path(root, manifest):
    if manifest is not None:
        return manifest
    path = root / "dataset_manifest.json"
    return path if path.exists() else root / "视频时长.txt"


def _rows(manifest):
    if manifest.suffix.lower() == ".txt":
        for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            match = re.fullmatch(r"\s*([A-Za-z0-9_]+)\s+(\d+(?:\.\d+)?)\s*秒?\s*", line)
            if not match:
                raise ValueError(f"{manifest} 第 {number} 行需要视频 ID 和时长（秒）")
            yield {"video_id": match[1], "duration": match[2]}
        return

    if manifest.suffix.lower() == ".csv":
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                raise ValueError(f"{manifest} 有重复列名")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{manifest} 第 {reader.line_num} 行列数不符")
                yield row
    else:
        rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            raise ValueError(f"{manifest} 应为视频对象数组")
        yield from rows


def _checked(path):
    """用户指定根目录已解析，阻止子目录或文件通过链接转向别处。"""
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"不支持链接路径 {path}")
    return path


def _annotation(root, video, row):
    status = row.get("status", "ok")
    if status == "error":
        raise ValueError("清单标记为 error，请查看标注质量报告")
    if status not in ("ok", "review"):
        raise ValueError(f"清单标注状态无效 {status!r}")
    folder = _checked(_checked(root / "answer") / video)
    files = [p for p in folder.glob("*.csv") if p.is_file()]
    candidates = [p for p in files if p.name.endswith("_converted.csv")] or files
    if len(candidates) != 1:
        raise ValueError(f"需要唯一的标注 CSV，实际找到 {len(candidates)} 个")
    path = _checked(candidates[0])
    # 仅比较相对路径，绝不直接打开清单中提供的任意路径。
    expected = row.get("annotation_file")
    if expected and (not isinstance(expected, str)
                     or expected.replace("\\", "/") != f"{video}/{path.name}"):
        raise ValueError(f"清单 annotation_file 与实际标注 {video}/{path.name} 不符")
    return path, status


def load_videos(root: Path, manifest: Optional[Path], sports: dict) -> Dict[str, dict]:
    """返回按视频 ID 索引的元数据。单个标注异常保留在 gt_error，供调用方报告。"""
    root = root.resolve()
    videos, seen = {}, set()
    for row in _rows(manifest_path(root, manifest)):
        if not isinstance(row, dict):
            raise ValueError("视频清单每行应为一个对象")
        key = row.get("video_id")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_]+", key):
            raise ValueError(f"视频 ID 缺失或非法 {key!r}")
        if key.lower() in seen:
            raise ValueError(f"视频 ID 重复 {key}")
        seen.add(key.lower())
        value = row.get("duration")
        try:
            duration = float(value)
            if isinstance(value, bool) or not math.isfinite(duration) or duration <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} 的时长应为有限正数（秒）") from exc
        sport = str(row.get("sport") or "").strip() or str(sports.get(key) or "").strip()
        try:
            path, status = _annotation(root, key, row)
            error = ""
        except (OSError, ValueError, RuntimeError) as exc:
            path, status, error = None, "error", f"{key} 的标准答案不可用，{exc}"
        videos[key] = dict(sport=sport or "unclassified", duration=duration, gt_path=path,
                           gt_status=status, gt_error=error)
    if not videos:
        raise ValueError("视频清单为空")
    return dict(sorted(videos.items()))


def _directories(parent):
    for path in sorted(parent.iterdir()):
        if not path.name.startswith(".") and path.is_dir():
            yield _checked(path)


def discover_groups(root: Path, predictions: Optional[Path]) -> Dict[Tuple[str, str], Path]:
    """显式指定时只扫描该预测根目录，否则合并新旧布局，拒绝重名组合。"""
    root = root.resolve()
    groups, seen = {}, {}

    def add(task, config, folder):
        key = task.casefold(), config.casefold()
        if key in seen:
            raise ValueError(f"任务和配置重复 {task}/{config}，目录冲突 {seen[key]} 与 {folder}")
        seen[key] = folder
        groups[task, config] = folder

    if predictions is None:
        for path in sorted(root.iterdir()):
            match = re.fullmatch(r"(task[^_]*)_(.+)", path.name, re.IGNORECASE)
            if match and path.is_dir():
                add(match[1], match[2], _checked(path))
        base = _checked(root / "predictions")
    else:
        base = predictions.resolve(strict=True)
    if predictions is not None or base.exists():
        for task in _directories(base):
            for config in _directories(task):
                add(task.name, config.name, config)
    if not groups:
        raise ValueError("未发现任何任务和配置，请检查预测目录")
    return dict(sorted(groups.items()))

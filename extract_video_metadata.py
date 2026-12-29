#!/usr/bin/env python3
"""导入单个视频或整个目录，生成无音轨视频、元数据和评分时长清单。"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path


EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}
MANIFEST = "video_metadata.json"
TABLE = "video_metadata.csv"
DURATIONS = "视频时长.txt"
DISPLAY_FIELDS = {"rotation_degrees", "display_width", "display_height", "display_resolution"}


def run(*args):
    result = subprocess.run(
        [str(x) for x in args], stdin=subprocess.DEVNULL, capture_output=True,
        encoding="utf-8", errors="replace",
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(f"{args[0]} 执行失败，{result.stderr.strip()[-1000:]}")
    return result.stdout


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe(path):
    info = json.loads(run("ffprobe", "-v", "error", "-show_format", "-show_streams",
                          "-of", "json", path))
    videos = [s for s in info["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if len(videos) != 1:
        raise ValueError(f"{path.name} 需要恰好一条画面流，检测到 {len(videos)} 条")
    return info, videos[0]


def display_metadata(video):
    """用视频流的旋转角和像素宽高比计算方形像素下的显示尺寸。"""
    # 优先使用显示矩阵。较早的容器或探测器可能只提供 rotate 标签。
    angle = next((s["rotation"] for s in video.get("side_data_list", [])
                  if s.get("rotation") is not None), None)
    if angle is None:
        angle = next((v for k, v in video.get("tags", {}).items() if k.lower() == "rotate"), 0)
    angle = float(angle)
    if not math.isfinite(angle):
        raise ValueError("视频旋转角度无效")
    if angle.is_integer():
        angle = int(angle)

    width, height = video["width"], video["height"]
    sar = video.get("sample_aspect_ratio")
    if sar and sar not in {"N/A", "0:1", "0:0"}:
        ratio = Fraction(sar.replace(":", "/"))
        if ratio <= 0:
            raise ValueError("像素宽高比无效")
        width = max(1, round(width * ratio))
    if angle % 180 == 90:
        width, height = height, width
    elif angle % 90:
        # 非直角旋转时取完整画面的轴对齐外接矩形，避免裁掉四角。
        radians = math.radians(angle % 360)
        c, s = abs(math.cos(radians)), abs(math.sin(radians))
        width, height = math.ceil(width * c + height * s), math.ceil(width * s + height * c)
    return {
        "rotation_degrees": angle,
        "display_width": width, "display_height": height,
        "display_resolution": f"{width}x{height}",
    }


def timestamps(path, info, video):
    """读取相对容器起点的画面显示时间。只解封装，不解码画面。"""
    start = float(info["format"].get("start_time", 0))
    text = run("ffprobe", "-v", "error", "-select_streams", video["index"],
               "-show_entries", "packet=pts_time", "-of", "default=nw=1", path)
    points = [float(line.split("=", 1)[1]) - start
              for line in text.splitlines() if line.startswith("pts_time=")]
    if not points or not all(map(math.isfinite, points)):
        raise ValueError(f"无法核对 {path.name} 的视频时间戳")
    return points


def frame_count(path, video):
    if video.get("nb_frames", "").isdigit() and int(video["nb_frames"]) > 0:
        return int(video["nb_frames"])
    count = run("ffprobe", "-v", "error", "-select_streams", video["index"],
                "-count_frames", "-show_entries", "stream=nb_read_frames",
                "-of", "default=nw=1:nk=1", path).strip()
    if not count.isdigit() or int(count) <= 0:
        raise ValueError(f"无法确定 {path.name} 的帧数")
    return int(count)


def prepare(source, target, video_id, sport, source_hash):
    original, before = probe(source)
    audio_count = sum(s["codec_type"] == "audio" for s in original["streams"])
    if len(original["streams"]) == 1:
        shutil.copyfile(source, target)
    else:
        # 只选画面流。-an 移除所有音轨，-c:v copy 保留原始编码和帧序。
        run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n",
            "-copyts", "-start_at_zero", "-i", source, "-map", f"0:{before['index']}",
            "-c:v", "copy", "-an", "-map_chapters", "-1", target)

    output, video = probe(target)
    if any(s["codec_type"] == "audio" for s in output["streams"]):
        raise ValueError(f"{source.name} 的输出仍含音轨")
    if any(before[k] != video[k] for k in ("codec_name", "width", "height")):
        raise ValueError(f"{source.name} 的编码或分辨率发生变化")
    original_display = display_metadata(before)
    display = display_metadata(video)
    if ((original_display["rotation_degrees"] - display["rotation_degrees"]) % 360
            or original_display["display_resolution"] != display["display_resolution"]):
        raise ValueError(f"{source.name} 的旋转角度或显示分辨率发生变化")
    output_hash = sha256(target)
    if len(original["streams"]) == 1:
        if output_hash != source_hash:
            raise ValueError(f"{source.name} 的副本与原件不一致")
    else:
        old = timestamps(source, original, before)
        new = timestamps(target, output, video)
        if len(old) != len(new) or any(abs(a - b) > 0.001001 for a, b in zip(old, new)):
            raise ValueError(f"{source.name} 的视频包数量变化或显示时间偏移超过 1 毫秒")
        if "duration" in before and "duration" in video:
            if abs(float(before["duration"]) - float(video["duration"])) > 0.001001:
                raise ValueError(f"{source.name} 的画面流时长发生变化")

    fmt = output["format"]
    duration = float(fmt.get("duration") or video.get("duration", 0))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{source.name} 的时长无效")
    frames = frame_count(target, video)
    rate = video.get("avg_frame_rate")
    fps = float(Fraction(rate)) if rate and rate not in {"0/0", "0/1"} else frames / duration
    size = target.stat().st_size
    return {
        "video_id": video_id, "sport": sport,
        "filename": target.name, "source_filename": source.name,
        "width": video["width"], "height": video["height"],
        "resolution": f"{video['width']}x{video['height']}",
        **display,
        "codec": video["codec_name"], "duration": duration,
        "fps": round(fps, 6), "frame_count": frames,
        "bitrate_bps": int(fmt.get("bit_rate") or round(8 * size / duration)),
        "file_size_bytes": size, "has_audio": False,
        "source_has_audio": bool(audio_count), "source_audio_tracks": audio_count,
        "sha256": output_hash, "source_sha256": source_hash,
    }


def inputs(args):
    source = args.source.resolve(strict=True)
    dest = args.output_dir.resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        raise ValueError("请使用相互独立的原视频路径和输出目录")
    if source.is_dir():
        if args.video_id:
            raise ValueError("--video-id 仅适用于单个视频")
        files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    else:
        files = [source] if source.suffix.lower() in EXTENSIONS else []
    if not files:
        raise ValueError(f"{source} 中没有支持的视频文件")
    seen = set()
    for path in files:
        video_id = args.video_id or path.stem
        if not re.fullmatch(r"[A-Za-z0-9_]+", video_id):
            raise ValueError(f"{path.name} 的 ID 只能包含英文字母、数字和下划线")
        if video_id.lower() in seen:
            raise ValueError(f"重复视频 ID {video_id}，请分别指定唯一 ID")
        seen.add(video_id.lower())
        parts = path.relative_to(source).parts if source.is_dir() else ()
        sport = args.sport or (parts[0] if len(parts) > 1 else "")
        yield path, video_id, sport


def read_catalog(dest):
    manifest = dest / MANIFEST
    if not manifest.exists():
        if any((dest / name).exists() for name in (TABLE, DURATIONS, "videos")):
            raise ValueError("输出目录已有其他视频或清单，请指定新的目录")
        return {}
    records = json.loads(manifest.read_text(encoding="utf-8"))
    catalog = {}
    for row in records:
        key = row["video_id"].lower()
        filename = row["filename"]
        if key in catalog or Path(filename).name != filename:
            raise ValueError(f"{MANIFEST} 包含重复 ID 或非法路径")
        if not (dest / "videos" / filename).is_file():
            raise ValueError(f"清单中的视频文件不存在 {filename}")
        catalog[key] = row
    return catalog


def write_catalog(stage, catalog):
    rows = list(catalog.values())
    with (stage / TABLE).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (stage / MANIFEST).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (stage / DURATIONS).write_text(
        "".join(f"{row['video_id']} {row['duration']:.6f} 秒\n" for row in rows),
        encoding="utf-8",
    )


def backfill_display(catalog, videos, verified):
    """升级旧清单时只读取已验证的无音轨副本，不触碰视频内容。"""
    count = 0
    for key, row in catalog.items():
        if DISPLAY_FIELDS.issubset(row):
            continue
        path = videos / row["filename"]
        if key not in verified and sha256(path) != row["sha256"]:
            raise ValueError(f"{path.name} 的无音轨副本已被修改")
        _, video = probe(path)
        row.update(display_metadata(video))
        count += 1
    return count


def ingest(args):
    jobs = list(inputs(args))
    dest = args.output_dir.resolve()
    videos = dest / "videos"
    if videos.resolve() != videos:
        raise ValueError("输出视频目录不能指向其他目录")
    catalog = read_catalog(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest)) as work:
        stage = Path(work)
        ready = []
        verified = set()
        for source, video_id, sport in jobs:
            source_hash = sha256(source)
            previous = catalog.get(video_id.lower())
            if previous:
                if (previous["video_id"] != video_id or previous["source_sha256"] != source_hash
                        or (sport and sport != previous["sport"])):
                    raise ValueError(f"{video_id} 已登记且内容或类别不同，请使用新 ID")
                if sha256(videos / previous["filename"]) != previous["sha256"]:
                    raise ValueError(f"{video_id} 的无音轨副本已被修改")
                verified.add(video_id.lower())
                print(f"已核对，复用视频 {video_id}")
                continue
            filename = video_id + source.suffix.lower()
            target = stage / filename
            if (videos / filename).exists():
                raise ValueError(f"同名视频已存在 {filename}")
            row = prepare(source, target, video_id, sport, source_hash)
            catalog[video_id.lower()] = row
            ready.append(target)
            print(f"已验证 {video_id}，原音轨 {row['source_audio_tracks']} 条，输出 0 条")
        updated = backfill_display(catalog, videos, verified)
        if ready or updated:
            write_catalog(stage, catalog)
            videos.mkdir(exist_ok=True)
            for path in ready:
                path.rename(videos / path.name)
            for name in (MANIFEST, TABLE):
                (stage / name).replace(dest / name)
            if ready:
                (stage / DURATIONS).replace(dest / DURATIONS)
    print(f"新增 {len(ready)} 个视频，补全 {updated} 条显示信息，共 {len(catalog)} 个。输出目录 {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始视频或包含视频的目录")
    parser.add_argument("output_dir", type=Path, help="独立的数据目录，可重复导入")
    parser.add_argument("--video-id", help="单个视频的 ID，默认取文件名去掉扩展名")
    parser.add_argument("--sport", help="运动类别，默认使用输入目录下第一层子目录名")
    args = parser.parse_args()
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            parser.error(f"请先安装 FFmpeg 并将 {tool} 加入 PATH")
    try:
        ingest(args)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        print(f"导入失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

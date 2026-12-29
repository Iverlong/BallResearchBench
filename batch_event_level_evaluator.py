#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自动发现任务、配置和视频，增量评估多个 tIoU 阈值并按任务排名。"""

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

import scipy

import event_level_evaluator as evaluator
from benchmark_inputs import discover_groups, load_videos, manifest_path
from score_summaries import markdown_summary, summarize


DEFAULT_CONFIG = Path(__file__).with_name("benchmark_config.json")
RUN_COLUMNS = ["task", "configuration", "video", "run_number", "run_file",
               "video_duration", "gt_file", "tiou_threshold"]
METRICS = [field.name for field in fields(evaluator.EvaluationResult)
           if field.name != "prediction_file"]


def read_config(path=None, root=None, output_dir=None):
    """配置文件中的相对路径从该文件所在目录解析，命令行位置参数优先。"""
    legacy_cli = path is None and root is not None
    path = (path or DEFAULT_CONFIG).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("配置文件必须是 JSON 对象")
    if legacy_cli:
        config.pop("manifest", None)
        config.pop("predictions", None)
    opts, execution = config["evaluation"], config["execution"]
    if not isinstance(opts, dict) or not isinstance(execution, dict):
        raise ValueError("evaluation 和 execution 须为 JSON 对象")
    thresholds = opts["tiou_thresholds"]
    if (not isinstance(thresholds, list) or not thresholds
            or any(type(t) not in (int, float) or not 0 < t <= 1 for t in thresholds)
            or len(set(thresholds)) != len(thresholds)
            or type(opts["primary_tiou"]) not in (int, float)
            or opts["primary_tiou"] not in thresholds):
        raise ValueError("tIoU 阈值须在 (0, 1] 内、互不重复且包含主阈值")
    weights = [opts["hit_weight"], opts["miss_weight"]]
    if (any(type(w) not in (int, float) or not 0 <= w <= 1 for w in weights)
            or not math.isclose(sum(weights), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("hit 和 miss 权重须非负且和为 1")
    if type(opts["expected_runs"]) is not int or opts["expected_runs"] < 1:
        raise ValueError("expected_runs 须为正整数")
    if any(type(execution[key]) is not bool for key in ("incremental", "continue_on_error")):
        raise ValueError("execution 参数须为布尔值")
    for key in ("benchmark", "dataset_version", "evaluation_version"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} 须为非空字符串")
    if not isinstance(config.get("sports", {}), dict):
        raise ValueError("sports 须为视频 ID 到球类的映射")
    for key in ("data_root", "output_dir", "manifest", "predictions"):
        if key in config:
            config[key] = (path.parent / config[key]).resolve()
    if root is not None:
        config["data_root"] = root.resolve()
    if output_dir is not None:
        config["output_dir"] = output_dir.resolve()
    return config


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cache(path):
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def load_checked(path, duration):
    events = evaluator.load_events(path)
    for event in events:
        if event.end > duration:
            raise ValueError(f"第 {event.source_row} 行结束时间 {event.end} 超过视频时长 {duration}")
    return events


def prediction_files(folder):
    if folder.is_symlink() or folder.resolve() != folder:
        raise ValueError("预测目录不支持链接")
    if not folder.exists():
        return []
    if not folder.is_dir():
        raise ValueError("预测路径应为目录")
    files = [p for p in folder.iterdir() if p.suffix.lower() == ".csv" and p.is_file()]
    if any(p.is_symlink() or p.resolve() != p for p in files):
        raise ValueError("预测文件不支持链接")

    def natural_key(p):
        parts = re.split(r"(\d+)", p.name.lower())
        return [int(x) if i % 2 else x for i, x in enumerate(parts)], p.name

    return sorted(files, key=natural_key)


def score_file(path, info, opts, engine, previous, current):
    """同一份预测只构建一次 tIoU 矩阵。不同阈值分别做全局匹配。"""
    identity = [engine, info["gt_digest"], digest(path), info["duration"],
                opts["hit_weight"], opts["miss_weight"]]
    results, updates = {}, {}
    matrix = None
    misses = 0
    for threshold in opts["tiou_thresholds"]:
        key = hashlib.sha256(json.dumps([identity, threshold]).encode()).hexdigest()
        result = previous.get(key)
        if (not isinstance(result, dict) or result.keys() != set(METRICS)
                or any(type(v) not in (float, int) or not math.isfinite(v)
                       for v in result.values()) or not 0 <= result["final_score"] <= 1):
            if matrix is None:
                events = load_checked(path, info["duration"])
                matrix = evaluator.build_tiou_matrix(info["events"], events)
            scored, _ = evaluator.evaluate_pair(
                info["events"], events, path, info["duration"], threshold,
                opts["hit_weight"], opts["miss_weight"],
                tiou_matrix=matrix, include_match_rows=False,
            )
            if not 0 <= scored.final_score <= 1:
                raise ArithmeticError(f"分数超出 [0, 1] 范围 {scored.final_score}")
            result = asdict(scored)
            del result["prediction_file"]
            misses += 1
        results[threshold] = result
        updates[key] = result
    current.update(updates)
    return results, misses


def evaluate_video(task, config, video, folder, info, options, engine, previous, current):
    opts = options["evaluation"]
    expected = opts["expected_runs"]
    tolerate = options["execution"]["continue_on_error"]
    base = {"task": task, "configuration": config, "video": video}
    errors, runs = [], []
    completed = recomputed = 0
    try:
        files = prediction_files(folder)
    except (ValueError, OSError) as exc:
        if not tolerate:
            raise
        files = []
        errors.append(str(exc))
    if info["gt_error"]:
        errors.append(info["gt_error"])
    if len(files) > expected:
        errors.append(f"预测数量超过预期 {len(files)}/{expected}，请检查重复文件")
    if errors:
        status = "invalid"
    elif not files:
        status = "missing"
    else:
        for number, path in enumerate(files, 1):
            try:
                scores, misses = score_file(path, info, opts, engine, previous, current)
            except (OSError, ValueError, ArithmeticError, csv.Error, KeyError) as exc:
                if not tolerate:
                    raise
                errors.append(f"{path.name} - {exc}")
                continue
            completed += 1
            recomputed += misses
            for threshold, result in scores.items():
                runs.append({
                    **base, "run_number": number, "run_file": path.name,
                    "video_duration": info["duration"], "gt_file": info["gt_path"].name,
                    "tiou_threshold": threshold, "prediction_file": str(path), **result,
                })
        status = "failed" if errors else "complete" if completed == expected else "partial"
    if status in ("missing", "partial"):
        errors.append(f"预测数量不足 {completed}/{expected}")
    if status != "complete" and not tolerate:
        raise ValueError(f"{folder} {status} {' / '.join(errors)}")
    report = {
        **base, "status": status, "gt_status": info["gt_status"],
        "found_files": len(files), "completed_runs": completed, "expected_runs": expected,
        "coverage": completed / expected, "issues": " | ".join(errors),
    }
    return report, runs, recomputed


def evaluate_all(options):
    root, output = options["data_root"], options["output_dir"]
    opts = options["evaluation"]
    manifest = manifest_path(root, options.get("manifest"))
    videos = load_videos(root, manifest, options.get("sports", {}))
    groups = discover_groups(root, options.get("predictions"))
    protected = [root / "answer", options.get("predictions", root / "predictions"),
                 *groups.values()]
    if output == root or any(p == output or p in output.parents for p in protected):
        raise ValueError("请把输出目录与数据、标注和预测目录分开")
    for info in videos.values():
        if info["gt_error"]:
            continue
        try:
            info["gt_digest"] = digest(info["gt_path"])
            info["events"] = load_checked(info["gt_path"], info["duration"])
        except (OSError, ValueError, ArithmeticError, csv.Error, KeyError) as exc:
            if not options["execution"]["continue_on_error"]:
                raise
            info.update(gt_status="error", gt_error=str(exc))

    engine = {
        "version": options["evaluation_version"],
        "source_sha256": digest(Path(evaluator.__file__)),
        "numpy": evaluator.np.__version__, "pandas": evaluator.pd.__version__,
        "scipy": scipy.__version__,
    }
    previous = {}
    if options["execution"]["incremental"]:
        previous = load_cache(output / "cache" / "scores.json")
    current, statuses = {}, {}
    report, runs, unlisted = [], [], []
    misses = 0
    for (task, config), group in groups.items():
        for folder in sorted(group.iterdir()):
            if folder.is_dir() and not folder.name.startswith(".") and folder.name not in videos:
                unlisted.append(str(folder))
        for video, info in videos.items():
            row, results, count = evaluate_video(
                task, config, video, group / video, info, options, engine, previous, current,
            )
            statuses[task, config, video] = row["status"]
            report.append(row)
            runs.extend(results)
            misses += count

    tables = summarize(runs, videos, groups, opts["tiou_thresholds"], opts["primary_tiou"],
                       opts["expected_runs"], statuses)
    meta = {
        "benchmark": options["benchmark"], "dataset_version": options["dataset_version"],
        "evaluation_version": options["evaluation_version"], "engine": engine,
        "manifest": str(manifest), "manifest_sha256": digest(manifest),
        "execution": options["execution"], **opts, "s_none_in_final_score": False,
        "tasks": sorted({t for t, c in groups}), "configurations": sorted({c for t, c in groups}),
        "groups": len(groups), "videos": list(videos),
        "sports": {v: info["sport"] for v, info in videos.items()},
        "review_videos": [v for v, info in videos.items() if info["gt_status"] == "review"],
        "run_count": sum(r["completed_runs"] for r in report),
        "score_count": len(runs), "average_count": len(tables["video_scores"]),
        "cache_hits": len(runs) - misses, "recomputed": misses,
        "status_counts": dict(Counter(statuses.values())), "unlisted_folders": unlisted,
    }
    return {"metadata": meta, "run_scores": runs, **tables, "evaluation_report": report}, current


def write_outputs(output, payload, cache):
    """先完整写入临时目录，再替换本轮的同名文件。仅保留当前输入的缓存。"""
    output.mkdir(parents=True, exist_ok=True)
    empty_headers = {
        "run_scores": RUN_COLUMNS + ["prediction_file"] + METRICS,
        "leaderboard": ["rank", *payload["overall_scores"][0].keys()],
    }
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        (stage / "summary.md").write_text(markdown_summary(payload), encoding="utf-8")
        for name, rows in payload.items():
            if name == "metadata":
                continue
            with (stage / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else empty_headers[name])
                writer.writeheader()
                writer.writerows(rows)
        for name, data in [("evaluation_results.json", payload), ("scores.json", cache)]:
            with (stage / name).open("w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        (output / "cache").mkdir(exist_ok=True)
        (stage / "scores.json").replace(output / "cache" / "scores.json")
        for file in stage.iterdir():
            file.replace(output / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="数据目录，可覆盖配置文件")
    parser.add_argument("output_dir", type=Path, nargs="?", help="输出目录，可覆盖配置文件")
    parser.add_argument("--config", type=Path, help="JSON 配置文件")
    parser.add_argument("--no-cache", action="store_true", help="忽略已有缓存并重新计算")
    args = parser.parse_args()
    try:
        options = read_config(args.config, args.root, args.output_dir)
        if args.no_cache:
            options["execution"]["incremental"] = False
        payload, cache = evaluate_all(options)
        write_outputs(options["output_dir"], payload, cache)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as exc:
        parser.error(str(exc))
    meta = payload["metadata"]
    print(json.dumps({"output_dir": str(options["output_dir"]), **meta},
                     ensure_ascii=False, indent=2))
    return 1 if set(meta["status_counts"]) & {"invalid", "failed"} else 0


if __name__ == "__main__":
    raise SystemExit(main())

# BallResearchBench

BallResearchBench 按事件评估球类视频中的尝试。每次尝试需要给出起止时间，并判断结果是 `hit` 还是 `miss`。本仓库提供视频预处理、VIA 标注转换、真实标注统计、单视频评分和批量评分工具。视频、标注、预测和结果保存在仓库外。

## 评估工作流

```text
原视频 → 去除音轨并核对时间轴 → 无音轨视频
                                ├─ VIA 人工标注 → 转换为标准答案 CSV
                                ├─ Agent 独立运行 → 预测 CSV
                                └─ 提取编码尺寸、旋转角度、显示尺寸和时长 → 元数据与时长清单
标准答案 + 视频元数据 → 标注质量检查 → 事件统计与数据集总表
数据集总表 + 标准答案 + 预测 → 各阈值独立匹配和评分 → 视频均分 → 球类、总体和任务榜单
```

| 入口 | 输入 | 输出 |
|---|---|---|
| [extract_video_metadata.py](extract_video_metadata.py) | 单个原视频或原视频目录 | 无音轨视频副本、元数据和时长清单 |
| [convert_via_annotations.py](convert_via_annotations.py) | 单份 VIA 时段标注 CSV 或包含多份导出的目录 | 按视频 ID 归档的四列标准答案 CSV |
| [analyze_ground_truth.py](analyze_ground_truth.py) | 视频元数据和标准答案根目录 | 每段视频的真实事件统计、标注检查报告、数据集总表 |
| [event_level_evaluator.py](event_level_evaluator.py) | 同一视频的一份或多份预测、一份标注、视频总秒数 | 单次评分，可选保存逐事件匹配明细 |
| [batch_event_level_evaluator.py](batch_event_level_evaluator.py) | 包含视频清单、标注和各组预测的目录 | 多阈值单次评分、视频和球类均分、总体对照、任务榜单与运行报告 |

以下命令从仓库根目录执行，使用 Python 3.8 或更新版本。视频预处理需要在命令行中能运行 `ffmpeg` 和 `ffprobe`。VIA 转换和真实标注统计只使用 Python 标准库。运行评分脚本前安装依赖。

```bash
python -m pip install numpy pandas scipy
```

## 1. 导入视频并去除音轨

使用独立的原视频目录和数据目录。可按运动类别组织原视频，例如 `../raw/basketball/clip_demo.mp4`。以下两条命令分别演示批量导入和追加单个视频。

```bash
python extract_video_metadata.py ../raw ../data
python extract_video_metadata.py ../incoming/camera.mov ../data --video-id clip_next --sport bowling
```

目录模式递归扫描 MP4、M4V、MOV、MKV、WebM 和 AVI。默认视频 ID 是去掉扩展名的文件名，可用英文字母、数字和下划线。目录模式取第一层子目录名作为类别，`--sport` 可显式指定。没有类别信息时留空。

脚本保留原件，用 FFmpeg 复制画面流并移除全部音轨，无需重新编码。只有一条画面流且不含其他流时，直接复制原文件。含多条独立画面流的文件需要先选定画面。重新封装后核对音频流、编码、编码尺寸、旋转角度、显示尺寸、视频包数量及显示时间戳。若仍有音频、播放方向改变或显示时间偏移超过 1 毫秒，停止本批导入。

| 数据目录中的输出 | 用途 |
|---|---|
| `videos/<视频ID>.<扩展名>` | 用同一份无音轨视频进行人工标注和 Agent 预测 |
| `video_metadata.json`、`video_metadata.csv` | 记录类别、编码和显示分辨率、旋转角度、编码格式、平均帧率、帧数、时长、文件平均码率（bit/s）、字节数、原音轨数和原件及副本的 SHA-256 |
| `视频时长.txt` | 取无音轨副本的时长（秒），供转换和评分使用。若音轨长于画面，副本时长可能比原文件短 |

### 如何读取画面尺寸

下表以编码尺寸为 `1280x720`、带 90° 旋转标记的方形像素视频为例。人工标注和模型预览时，用显示尺寸判断画面横竖方向。

| CSV 与 JSON 字段 | 含义 | 示例 |
|---|---|---|
| `width`、`height`、`resolution` | 视频流原有的编码宽、高和分辨率 | `1280`、`720`、`1280x720` |
| `rotation_degrees` | FFprobe 报告的有符号角度，优先读取显示矩阵，其次读取 `rotate` 标签，缺省为 0 | `90` |
| `display_width`、`display_height`、`display_resolution` | 应用像素宽高比和旋转角度后的显示宽、高和分辨率 | `720`、`1280`、`720x1280` |

脚本先按像素宽高比折算为方形像素尺寸，再计算旋转后的宽高。旋转 ±90° 或 270° 时宽高互换，0° 或 ±180° 时保持原顺序。其他角度取能容纳完整画面的外接矩形。这里记录的是视频的显示尺寸，不包含播放器窗口缩放。脚本不会把旋转写入画面像素。

### 追加视频与升级旧清单

首次导入请使用新的输出目录，避免覆盖已有时长清单。重复运行命令时，脚本按视频 ID 追加条目，已有视频校验一致后直接复用，内容冲突时停止。旧版 JSON 缺少显示字段时，脚本从已验证的无音轨副本补全 CSV 和 JSON。仅补全字段时，视频文件和时长清单保持不变。

追加视频后，为新视频准备标准答案和预测，再重新执行第 3、4 步。

## 2. 将人工标注转换为标准答案

如果已有标准答案，可直接进入第 3 步。使用 VGG Image Annotator（VIA）标注时，每段视频导出一份 UTF-8 CSV。输入目录可以按球类或项目分层，输出目录应放在输入目录之外。

### 单份文件

```bash
python convert_via_annotations.py ../via/clip_demo.csv ../data/answer
```

默认取文件名去掉扩展名作为视频 ID。上例生成 `../data/answer/clip_demo/clip_demo_converted.csv`。转换器支持 VIA 的 `# CSV_HEADER =` 注释表头和普通表头，按原始行序从 1 编号。它保留独立事件和原始秒数，不合并重叠区间，也不调整时间轴。

| VIA 字段 | 标准答案字段 | 校验与转换 |
|---|---|---|
| `temporal_segment_start`、`temporal_segment_end` | `start_time`、`end_time` | 有限秒数，起点非负，终点晚于起点 |
| `metadata` 中的 `TEMPORAL-SEGMENTS` | `result` | 解析 JSON，去掉首尾空白并转成小写，只接受 `hit`、`miss` |
| `file_list`（如果存在） | 不写入 | 每行只关联一个视频，整份文件须对应同一视频 |

### 批量转换

使用目录作为第一个参数会递归扫描 CSV。普通预测文件和已转换的四列文件会被跳过。转换和评分都支持任意数量的视频。

```bash
python convert_via_annotations.py ../via ../data/answer --durations ../data/视频时长.txt --dry-run
python convert_via_annotations.py ../via ../data/answer --durations ../data/视频时长.txt
```

先用 `--dry-run` 检查文件、标签、时间和输出位置，确认后去掉该选项写入。可选的 `--durations` 读取每行一个视频 ID 和总秒数的清单，例如 `clip_demo 120`。提供清单后，所有待转换视频都必须能查到时长，结束时间超过视频长度时会报错。未提供时只检查时间值和先后关系。

### 文件名与视频 ID 不一致时

将例外项写入仓库外的 UTF-8 JSON 文件，例如 `../data/id_map.json`。键为相对输入目录的 CSV 路径，使用正斜杠。单文件模式使用文件名作键。值为评分器使用的视频 ID，只能包含英文字母、数字和下划线。

```json
{
  "group_a/camera_export.csv": "clip_demo"
}
```

```bash
python convert_via_annotations.py ../via ../data/answer --id-map ../data/id_map.json --durations ../data/视频时长.txt --dry-run
```

上例将 `group_a/camera_export.csv` 映射到 `answer/clip_demo/camera_export_converted.csv`。其余文件沿用默认 ID。映射中不存在的源路径、重复 ID、无效标注或同一视频下多份标准答案都会导致预检失败。转换器会在写入前检查整批输入。

重复执行会跳过内容相同的标准答案。如果同名文件内容不同，默认停止。确认要替换时可先加 `--overwrite --dry-run` 核对计划，再保留 `--overwrite` 并去掉 `--dry-run`。

## 3. 统计真实标注与检查质量

统计只需第 1 步的元数据和第 2 步的标准答案，无需读取视频或 Agent 的预测。第一条命令统计元数据中登记的所有视频，第二条只检查指定视频。每次运行都会重新生成所选范围的报告，单视频试跑请使用独立的输出目录。

```bash
python analyze_ground_truth.py ../data/video_metadata.json ../data/answer ../reports/ground_truth
python analyze_ground_truth.py ../data/video_metadata.json ../data/answer ../reports/check_demo --video-id clip_demo
```

第一个参数也可以是 `video_metadata.csv` 或含 `video_metadata.json` 的目录。脚本用 `video_id` 关联 `answer/<视频ID>/` 下唯一的 `*_converted.csv`，找不到时使用该目录下唯一的 CSV。类别取自元数据的 `sport`，总时长取自 `duration`。

| 文件 | 内容 |
|---|---|
| `ground_truth_statistics.csv` 和 `.json` | 每段通过格式检查的视频一行，含次数、比例、时长、间隔和覆盖率 |
| `annotation_quality_report.csv` | 每个问题一行，按视频 ID、标注文件、CSV 行号和事件编号定位 |
| `dataset_manifest.csv` 和 `.json` | 将视频参数和标注统计合并，每个视频一行，包括发生错误的视频及其状态 |

**统计口径**

- `hit_count` 和 `miss_count` 统计真实尝试成功与失败的次数。两类比例各以总尝试数为分母。每分钟尝试数以整段视频时长为分母。所有时长单位为秒，比例在 0 到 1 之间。
- `hit_duration`、`miss_duration` 和 `total_event_duration` 逐条相加。`event_coverage_duration` 对重叠时段只计算一次，除以视频总时长得到覆盖率。`background_duration` 为总时长减去实际覆盖时长。
- `mean_event_gap` 先合并相接或重叠的区间，再计算相邻区间之间的平均空档，排除片头和片尾。`std_event_duration` 使用样本标准差。分母为零、样本不足或没有间隔时，相应字段在 CSV 中留空，JSON 中为 `null`。

**质量报告**

- `ok` 表示检查通过。`review` 表示有待复核的标注，事件仍全部参与统计。检查项包括重复编号、重复事件、区间重叠、开始时间乱序和少见的事件时长。每段视频至少有 4 个事件且四分位距 IQR 大于零时，使用该视频的时长分布标记低于 Q1 − 1.5 × IQR 或高于 Q3 + 1.5 × IQR 的事件，仅供人工复核。
- `error` 表示标注文件缺失或不唯一、字段错误、标签非法、区间无效或越界等。该视频保留在总表中，统计值留空。其他视频继续处理，报告写完后脚本返回非零状态。只有合法表头且没有数据行的文件表示零次尝试。脚本不会修改标注。

## 4. 准备预测并运行评分

标准答案与预测均采用 UTF-8 CSV，每行表示一次尝试。推荐使用以下表头。

```text
index,start_time,end_time,result
```

| 字段 | 含义 |
|---|---|
| `index` | 事件编号，仅用于追踪。评分按时间匹配 |
| `start_time`、`end_time` | 评分器会将秒数、`MM:SS` 和 `HH:MM:SS` 统一解析为秒。开始时间须非负，结束时间须晚于开始时间 |
| `result` | `hit` 表示尝试成功，`miss` 表示尝试失败。漏检是未匹配的真实事件，和 `miss` 含义不同 |

篮球投篮命中、台球一次击球至少有一球入袋、保龄球一次投球击倒当时所有站立的球瓶，分别记为各自项目的 `hit`。

### 单视频评估

以下示例使用虚构的视频 ID 和时长。将路径和秒数替换为本地输入。传入预测目录时，目录下的所有预测都应对应同一视频。

```bash
python event_level_evaluator.py ../data/task1_codex/clip_demo ../data/answer/clip_demo 120 --tiou 0.5 --save-dir ../reports/clip_demo
```

省略 `--save-dir` 时，脚本只在终端显示结果。指定目录后，`evaluation_summary.csv` 汇总每次预测，`evaluation_matches.csv` 列出正确检出、错类、漏检和误报。可以用 `--tiou` 改变匹配阈值，例如分别比较 0.1、0.3、0.5 和 0.7。

### 批量评估

第 3 步的全量 `dataset_manifest.json` 定义本轮视频范围。每个任务下按配置建目录，配置名可以包含模型、智能体和版本。以下目录结构仅作示例。

```text
../data/
├── answer/clip_demo/clip_demo_converted.csv
└── predictions/
    ├── task1/agent_model_v1/clip_demo/
    │   ├── 1.csv
    │   ├── 2.csv
    │   └── 3.csv
    └── new_task/agent_model_v2/clip_demo/...
../reports/
├── ground_truth/dataset_manifest.json
└── evaluation/                         # 评分脚本生成
```

```bash
python batch_event_level_evaluator.py --config benchmark_config.json
```

[默认配置](benchmark_config.json) 直接使用前面示例的目录。复制一份到本地即可修改，配置里的相对路径以该 JSON 所在目录为基准。

| 参数 | 含义 |
|---|---|
| `data_root`、`manifest`、`output_dir` | 数据目录、全量清单和单独的输出目录。清单支持 JSON 数组和 CSV，读取 `video_id`、`duration`、`sport`、`annotation_file`、`status` |
| `predictions`（可选） | 指定后只扫描该预测目录下的 `任务/配置/视频ID/`。默认还兼容旧布局 |
| `dataset_version`、`evaluation_version` | 记录本次数据和评估版本。发布新的数据集时更新前者，改变评分规则时更新后者 |
| `evaluation.tiou_thresholds`、`primary_tiou` | 默认同时计算 0.1、0.3、0.5、0.7，主榜使用其中的 0.5 |
| `evaluation.hit_weight`、`miss_weight` | 两类 F1 的权重，默认各为 0.5，加起来须为 1 |
| `evaluation.expected_runs` | 每个任务、配置、视频预期的预测份数，默认 3，文件按名称自然排序 |
| `execution.incremental` | 默认复用未变的单次评分。设为 false 或在命令后加 `--no-cache` 会全量重算并刷新缓存 |
| `execution.continue_on_error` | 默认记录单个视频或预测的问题并继续。设为 false 时遇到不完整或异常输入立即停止 |

**日常更新**

- 增加视频时，更新视频元数据和标注，重新生成全量清单。用清单中的 ID 存放各组新预测。清单外的视频目录记在 JSON 的 `unlisted_folders` 中，不参与评分。
- 增加模型或任务时，直接添加对应的配置或任务目录。新旧布局不能同时出现同一个任务和配置。已有任务条件可继续使用 `task1`（基础要求）、`task2`（增加判定和排除规则）、`task3`（进一步允许外部检索与工具辅助分析）。
- 执行同一条批处理命令即可更新。标注、预测内容、时长、阈值、权重、评估版本、评分器源码和依赖版本参与缓存校验。新增阈值只需补算该阈值。汇总和榜单始终按当次清单与目录重建。需要保留之前的发布结果时请使用新的输出目录。

**兼容原有目录**

原来的 `task1_codex/<视频ID>/*.csv` 等目录可以继续使用。默认同时扫描数据根目录的 `task开头的任务名_配置名` 目录和 `predictions/`，旧布局只按第一个下划线拆分。任务名包含下划线时请使用新布局。

```bash
python batch_event_level_evaluator.py ../data ../reports/batch
```

以上位置参数写法从数据目录读取 `dataset_manifest.json`，找不到时读取 `视频时长.txt`。自定义配置也可直接将 `manifest` 设为旧时长文件，每行由视频 ID 和总秒数组成，例如 `clip_demo 120`。没有类别信息时，可在配置顶层加 `"sports": {"clip_demo": "basketball"}`。仍然缺失时归入 `unclassified`，解读球类等权分前请核对分类。标准答案仍优先使用唯一的 `*_converted.csv`，没有时使用该视频目录内唯一的 CSV。

## 5. 事件匹配与评分

1. 两个时间区间的交集时长除以并集时长，得到时间交并比 tIoU。同一对标注和预测只需计算一次 tIoU 矩阵，每个阈值分别筛选 `tIoU ≥ 阈值` 的候选。
2. 在满足阈值的候选中，使用匈牙利算法做全局一对一匹配，使匹配对的 tIoU 总和最大。匹配阶段只看时间。
3. 匹配后判断类别。类别相同计一次 TP。错类在真实类别计一次 FN，在预测类别计一次 FP。未匹配的标注计 FN，未匹配的预测计 FP。
4. 分别计算两类的精确率、召回率和 F1。分母为零的指标按零处理。默认单次分数为 `(F1_hit + F1_miss) / 2`。
5. `S_none` 衡量标注无事件时段中预测也没有事件的时长占比，仅用于诊断，不计入最终分数。

## 6. 从单次评分到汇总

先看输出目录里的 `summary.md`。它以百分制展示各任务和配置在各阈值下的分数。CSV 与 JSON 保留 0 到 1 的原始精度。

| 批处理输出 | 内容 |
|---|---|
| `run_scores.csv` | 每份有效预测在每个阈值下的事件数、匹配数、分类指标和 `final_score` |
| `video_scores.csv` | 各次文件名和分数、有效运行的算术均值、样本标准差、状态和覆盖率 |
| `sport_scores.csv` | 各球类内对视频均分等权平均 |
| `overall_scores.csv` | 每个阈值下的视频等权分 `average_score` 和球类等权分 `sport_macro_score` |
| `threshold_scores.csv` | 一行一个任务和配置，`tiou_*` 为视频等权分，`sport_macro_*` 为球类等权分 |
| `leaderboard.csv` | 只对完整配置按主阈值的视频等权分在各任务内降序排名，精确同分并列 |
| `evaluation_report.csv` | 逐组逐视频列出标注状态、预测份数、成功次数、覆盖率和异常原因 |
| `evaluation_results.json` | 版本、参数、清单路径和摘要、缓存命中数、重算数及所有 CSV 对应的记录 |
| `cache/scores.json` | 当次有效输入的单次评分缓存，删除后下次将全量重算 |

视频等权分对每个视频的均分取平均。球类等权分先计算每种球类的均分，再对这些均分取平均。两者在各球类视频数量不同时可能不同。视频层的标准差基于各次得分，球类和总体层的标准差基于视频均分，少于两个样本时留空。

**覆盖率和错误处理**

- `complete` 表示份数达标且全部评分成功。`partial` 和 `missing` 分别表示份数不足和没有预测。`invalid` 表示标准答案不可用、输入路径异常或预测过多。`failed` 表示有预测评分失败。标注状态 `review` 保留并参与评估，`error` 不参与。标注和预测的事件结束时间都不能超过视频时长。
- 覆盖率为成功份数除以预期份数。缺失值留空，部分结果只按已有分数汇总，缺少整个球类时球类等权分留空。预测过多时整组视频跳过，防止挑选部分预测。所有不完整配置都不入榜。
- 默认遇到 `invalid` 或 `failed` 会写完报告并返回退出码 1。只有缺失或部分完成时仍可增量更新，退出码为 0。清单格式错误、目录冲突等会直接停止，返回退出码 2。

评估输出可能包含本机绝对路径。请将原始视频、标注、预测、ID 映射、时长清单、本地配置与生成的报告放在代码仓库之外。

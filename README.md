# BallResearchBench

BallResearchBench 按事件评估球类视频中的尝试。每次尝试需要给出起止时间，并判断结果是 `hit` 还是 `miss`。本仓库提供视频预处理、VIA 标注转换、真实标注统计、单视频评分和批量评分工具。视频、标注、预测和结果保存在仓库外。

## 评估工作流

```text
原视频 → 去除音轨并核对时间轴 → 无音轨视频
                                ├─ VIA 人工标注 → 转换为标准答案 CSV
                                ├─ Agent 独立运行 → 预测 CSV
                                └─ 提取编码尺寸、旋转角度、显示尺寸和时长 → 元数据与时长清单
标准答案 + 视频元数据 → 标注质量检查 → 事件统计与数据集总表
标准答案 + 预测 + 时长清单 → 时间匹配 → 分类评分 → 视频均分
```

| 入口 | 输入 | 输出 |
|---|---|---|
| [extract_video_metadata.py](extract_video_metadata.py) | 单个原视频或原视频目录 | 无音轨视频副本、元数据和时长清单 |
| [convert_via_annotations.py](convert_via_annotations.py) | 单份 VIA 时段标注 CSV 或包含多份导出的目录 | 按视频 ID 归档的四列标准答案 CSV |
| [analyze_ground_truth.py](analyze_ground_truth.py) | 视频元数据和标准答案根目录 | 每段视频的真实事件统计、标注检查报告、数据集总表 |
| [event_level_evaluator.py](event_level_evaluator.py) | 同一视频的一份或多份预测、一份标注、视频总秒数 | 单次评分，可选保存逐事件匹配明细 |
| [batch_event_level_evaluator.py](batch_event_level_evaluator.py) | 包含视频清单、标注和各组预测的目录 | 所有单次评分、每个视频的三次均分和参数记录 |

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

导入不限制视频数量，批量评分仍按第 4 步的固定规模执行。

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

使用目录作为第一个参数会递归扫描 CSV。普通预测文件和已转换的四列文件会被跳过。转换器支持任意数量的视频，批量评分器的固定规模限制见第 4 步。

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

批处理读取以下目录结构。尖括号代表需要替换的名称。

```text
../data/
├── 视频时长.txt
├── answer/<视频ID>/*_converted.csv
└── <task>_<配置>/<视频ID>/
    ├── 1.csv
    ├── 2.csv
    └── 3.csv
```

- `视频时长.txt` 每行填写一个视频 ID 和总秒数，用空白分隔，例如 `clip_demo 120`。ID 可包含英文字母、数字和下划线。
- 每段视频使用一份标准答案。脚本优先查找唯一的 `*_converted.csv`，找不到时使用目录中唯一的 CSV。
- 三个 task 是并列的实验条件。`task1` 提供基础任务和输出要求，`task2` 增加判定与排除规则，`task3` 进一步允许外部检索与工具辅助分析。
- 四个配置目录后缀为 `minimax`、`opencode`、`codex`、`claude`。例如 `task1_codex` 表示基础条件下的 Codex 配置。
- 当前批处理固定检查 3 种条件、4 种配置和 13 个不同的视频 ID。每个实验目录都要包含清单中的全部视频，每段视频恰有 3 份预测 CSV。运行序号按文件名自然排序分配。有单份预测或不完整的实验目录时，可用单视频入口。

```bash
python batch_event_level_evaluator.py ../data ../reports/batch
```

输出目录应与输入目录分开。重复使用同一输出目录会覆盖其中的同名结果文件。

## 5. 事件匹配与评分

1. 两个时间区间的交集时长除以并集时长，得到时间交并比 tIoU。批处理固定使用 `tIoU ≥ 0.5`。
2. 在满足阈值的候选中，使用匈牙利算法做全局一对一匹配，使匹配对的 tIoU 总和最大。匹配阶段只看时间。
3. 匹配后判断类别。类别相同计一次 TP。错类在真实类别计一次 FN，在预测类别计一次 FP。未匹配的标注计 FN，未匹配的预测计 FP。
4. 分别计算两类的精确率、召回率和 F1。分母为零的指标按零处理。默认单次分数为 `(F1_hit + F1_miss) / 2`。
5. `S_none` 衡量标注无事件时段中预测也没有事件的时长占比，仅用于诊断，不计入最终分数。

## 6. 从单次评分到汇总

| 批处理输出 | 内容 |
|---|---|
| `event_level_run_scores.csv` | 各次预测的文件名、事件数、匹配数、分类指标和 `final_score` |
| `event_level_video_average_scores.csv` | 同一 task、配置和视频的三次文件名、单次得分与算术平均值 `average_score` |
| `event_level_scores.json` | `metadata` 记录参数，`run_rows` 和 `average_rows` 对应两张表 |

批处理到视频均分为止。后续汇总时，在同一条件和配置下对各视频均分等权平均，得到总体分数。分球类统计时，先按球类分组，再对组内视频等权平均。保留原始精度到最后一步，按百分制展示时乘 100 并保留两位小数。

评估输出可能包含本机绝对路径。请将原始视频、标注、预测、ID 映射、时长清单与生成的报告放在代码仓库之外。

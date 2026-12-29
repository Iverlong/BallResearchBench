# BallResearchBench

BallResearchBench 按事件评估球类视频中的尝试。每次尝试需要给出起止时间，并判断结果是 `hit` 还是 `miss`。本仓库提供两个评分脚本，标注、预测和评估结果由使用者在仓库外单独保存。

## 评估工作流

```text
视频 ─┬─ 人工标注 ──────────→ 标准答案 CSV ─┐
      └─ 各实验条件下独立运行 → 预测 CSV ─────┼─→ 时间匹配 → 分类评分 → 视频均分
视频时长清单 ────────────────────────────────┘
```

| 入口 | 输入 | 输出 |
|---|---|---|
| [event_level_evaluator.py](event_level_evaluator.py) | 同一视频的一份或多份预测、一份标注、视频总秒数 | 单次评分，可选保存逐事件匹配明细 |
| [batch_event_level_evaluator.py](batch_event_level_evaluator.py) | 包含视频清单、标注和各组预测的目录 | 所有单次评分、每个视频的三次均分和参数记录 |

两份脚本放在同一目录。以下命令从仓库根目录执行，建议使用 Python 3.8 或更新版本。

```bash
python -m pip install numpy pandas scipy
```

## 1. 准备输入

标准答案与预测均采用 UTF-8 CSV，每行表示一次尝试。推荐使用以下表头。

```text
index,start_time,end_time,result
```

| 字段 | 含义 |
|---|---|
| `index` | 事件编号，仅用于追踪。评分按时间匹配 |
| `start_time`、`end_time` | 起止时间，支持秒数、`MM:SS` 和 `HH:MM:SS`。开始时间须非负，结束时间须晚于开始时间 |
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

## 2. 事件匹配与评分

1. 两个时间区间的交集时长除以并集时长，得到时间交并比 tIoU。批处理固定使用 `tIoU ≥ 0.5`。
2. 在满足阈值的候选中，使用匈牙利算法做全局一对一匹配，使匹配对的 tIoU 总和最大。匹配阶段只看时间。
3. 匹配后判断类别。类别相同计一次 TP。错类在真实类别计一次 FN，在预测类别计一次 FP。未匹配的标注计 FN，未匹配的预测计 FP。
4. 分别计算两类的精确率、召回率和 F1。分母为零的指标按零处理。默认单次分数为 `(F1_hit + F1_miss) / 2`。
5. `S_none` 衡量标注无事件时段中预测也没有事件的时长占比，仅用于诊断，不计入最终分数。

## 3. 从单次评分到汇总

| 批处理输出 | 内容 |
|---|---|
| `event_level_run_scores.csv` | 各次预测的文件名、事件数、匹配数、分类指标和 `final_score` |
| `event_level_video_average_scores.csv` | 同一 task、配置和视频的三次文件名、单次得分与算术平均值 `average_score` |
| `event_level_scores.json` | `metadata` 记录参数，`run_rows` 和 `average_rows` 对应两张表 |

批处理到视频均分为止。后续汇总时，在同一条件和配置下对各视频均分等权平均，得到总体分数。分球类统计时，先按球类分组，再对组内视频等权平均。保留原始精度到最后一步，按百分制展示时乘 100 并保留两位小数。

评估输出可能包含本机绝对路径。请将原始视频、标注、预测、时长清单与生成的报告放在代码仓库之外。

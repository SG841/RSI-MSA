# 新旧机制的配对复测

主实验规则见[运行前的方案](reliability_protocol.md)。首版标签 `v1.1.0`、[首版报告](report.pdf)和 [MOSI 原记录](../evidence/study.tar.xz)保留原样。主实验包含 18 条从头生成的轨迹，另附首版 `full_s2` 的独立副本及其新种子重训。历史轨迹和[跨搜索反馈探索](reliability_memory_protocol.md)的 6 条轨迹不计入主实验的 540 次提案。

## 一、直接核对结果

[逐轮复核页](reliability/explorer.html)不需要服务或登录。顶部可以在 20 个新训练种子和 5 个原训练种子之间切换。点开逐次搜索表中的分差，查看入选模型的父节点、原始假设、实际修改及验证判决。点击[核对首版第 10 轮](reliability/explorer.html#archived_s2/10)，可对照三种子原判决和十二种子诊断。网页仅展示存档，不会执行候选代码。

从仓库根目录运行以下命令即可在本地恢复并检查记录，无需原始特征、PyTorch 或推理 GPU。

```bash
python -m pip install -r requirements-audit.txt
bash scripts/verify_reliability.sh
```

脚本校验压缩包、逐轮输入输出、策略改写与回退、修复、逐种子评分、预测去重、采纳条件、终测清单和结果。它在 `runs/_reliability_verified` 还原实验，并在 `analysis/output/reliability` 重建下列表格与网页。

| 文件 | 审核问题 |
|---|---|
| `searches.csv`、`validation.csv` | 每次搜索选了谁？每个候选有哪些失败原因？ |
| `fusion.json` | 新版第 4 号搜索第 6、7 轮各自纠正了哪些分组的错误，又新增多少？ |
| `guards.json` | 给已出现的候选换一套规则，会改变多少局部决定？ |
| `validation_probe.csv` | 每条新版搜索中验证增益最大的未采纳新预测在更换训练种子后表现怎样？ |
| `final_seeds.csv` | 同一个训练种子下，入选模型比基线高多少？ |
| `primary.json`、`bridge.json` | 两批种子的结果、区间、纠错和新增错误能否分别复算？ |
| [endpoints.csv](reliability/endpoints.csv) | 每条离开基线的轨迹中，入选配方在 20 个新种子上的分差和正负类得失各是多少？ |
| `memory.json`、`memory_*.csv` | 跨搜索反馈的六个终点中究竟有几份不同的程序和预测？ |
| `summary.md`、`explorer.html` | 每组收益和每轮行为能否对应到同一批记录？ |

`guards.json` 的 `blocked_by` 允许同一候选命中多项规则。`only_blocker` 表示只去掉这一项就会过关。`among_old_3` 只统计按原前三种子规则会接受的候选。`distinct_from_archive` 是每条搜索中首次出现且异于根节点的预测数量，再跨搜索求和。

入选配方的逐条区间只重采样视频和训练种子。它们用于解释组均值，不应用来挑选模型。`endpoints.csv` 的 `validation` 是复测时的验证分差，`test` 是测试绝对分，`delta` 是测试分差。`positive_net` 和 `negative_net` 分别在真实正类和负类内计算净纠错次数。同一片段在 20 个种子上可能出现 20 次。首版第 10 轮的 `archived_s2` 行只代表第三次搜索，首版三个终点等权平均时另两次计零提升。各个 memory 行的实际源码相同。

脚本还会运行[独立计分检查](../scripts/check_reliability_scores.py)，直接按原始预测重算各项测试分数，并用片段权重复核四组相对根节点的 95% 区间。该检查使用 scikit-learn 计算 F1，不调用项目评分函数。要追踪中断和恢复，可查看[请求与回放核对](../evidence/reliability_checks.json)和[推理用量](../evidence/reliability_service.json)。五份未完成尝试的初稿请求保持相同，三份恢复后的回复不同。使用 `python -m reliability.continuity --verify --root runs/_reliability_verified` 可单独核对归档前缀及请求。

## 二、不调用生成器，独立重训

按[环境说明](environment.md)准备 CPU 锁定环境。仅重演搜索时，`data/MOSI/aligned_50.pkl.splits` 中有 `train.npz`、`valid.npz` 和 `manifest.json` 即可。先完成前节的记录还原。以下示例重演新版第 0 号搜索到第 11 轮，包含两次反思请求。输出目录必须是未使用过的新目录。

```bash
python scripts/replay.py runs/_reliability_verified/robust_s0 --out runs/replayed_v2 --through 11
python audit.py runs/_reliability_verified/robust_s0 --with-data --retrain-lineage --atol 0
```

使用 `python -m reliability.subsets --root runs/_reliability_verified --with-data` 可在训练集上重新拟合岭回归探针，验证固定子集与首个融合案例的配对统计。该检查针对存档中的具体父子边，重新生成的搜索未必具有相同的父子关系。

回放逐轮重建反馈，与存档提示匹配后才释放原始回复，重新运行每个候选。核对 `runs/replayed_v2/replay_check.json` 中的交互数、策略版本、最优谱系及预测差异。复用回复能复核已发生的决策。调用模型重新生成的回复仍可能受硬件和并发调度影响。

## 三、重新运行完整实验

在新工作目录操作，已封存的基准文件不需要替换。先安装 [CPU 依赖](../requirements-cpu.lock)，准备可信的对齐特征，并按[原环境说明](environment.md)准备本机 Qwen3.5-9B 和独立的 vLLM 运行环境。服务端与评测端需在同一仓库根目录启动并共享 `.local/llm-key`。

```bash
# 服务环境，按实际可用设备号和显存指定设置
CUDA_VISIBLE_DEVICES=0 GPU_MEMORY_FRACTION=0.255 MAX_SEQUENCES=4 bash scripts/serve_study.sh
```

在评测端的另一个终端执行。`--workers` 只控制同时运行的轨迹数。若本地推理服务中断，用同一条命令继续，已完整的运行将被核验并跳过，未写入档案的尝试另存。需要物理隔离时，可在只放训练、验证和清单的独立副本中追加 `--require-no-test-file`。这一选项对数据目录做额外检查。

```bash
python -m reliability.study --workers 3
python -m scripts.evidence restore evidence/study.tar.xz --into runs/_verified
python -m reliability.historical --source runs/_verified/full_s2
python -m reliability.probe --workers 3
python -m reliability.memory derive
python -m reliability.memory search --workers 3
python -m reliability.holdout seal --plan runs/my_plan.json
python -m reliability.extension seal --plan runs/my_plan.json --extra-plan runs/my_memory_plan.json
```

[补充检查](reliability_validation_probe.md)的 `probe` 命令只使用训练与验证数据，不会改写搜索状态。`derive` 根据六次指定搜索重建 `strategy/validation_memory.md`，原始策略随版本库保存。如需逐字核对已有的初始文档，可对还原的记录运行 `python -m reliability.memory verify --root runs/_reliability_verified`。正式运行采用两个独立的只含训练与验证数据的副本，第二个副本使用第一个副本生成的初始策略。为方便单机复现，以上命令把所有输出放在同一目录，生成条件和学习规则保持一致。

封存后保留两份计划的只读副本。确认测试数据已就位，再统一复测。测试阶段不调用语言模型，服务可以关闭。

```bash
python -m reliability.extension test --plan runs/my_plan.json --extra-plan runs/my_memory_plan.json --workers 3
python -m reliability.analyze --plan runs/my_plan.json
python -m reliability.extension analyze --plan runs/my_plan.json --extra-plan runs/my_memory_plan.json
python -m reliability.figures
python -m reliability.browser
```

默认运行路径为 `runs/reliability`，用 `--root` 可以为各阶段指定另一个共同路径。首次复现实验请使用空目录。`historical` 复制的是首版封存的搜索状态，不会改动原终测清单。其验证复测单独保存在 `archived_s2/recheck`。所有正式终测只评估预先选定的根与终点，绝不按测试分重新选择候选。脚本中 `legacy` 调用原版 `loop.search`，`more` 仅多用九个搜索训练种子，`robust` 的判决、两种反馈及执行流程分别见 [gate.py](../reliability/gate.py)、[feedback.py](../reliability/feedback.py)、[search.py](../reliability/search.py)。

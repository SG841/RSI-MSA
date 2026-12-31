# RSI-MSA

一个面向 CMU-MOSI 多模态情感回归的双层递归自我改进实验。冻结的语言模型先根据验证反馈修改训练配方，再根据一段时间的提案成败修改自己下一轮遵循的策略。评测器、评分规则和采纳门槛在实验中固定。

## 最终报告与最短核验路径

**[五页技术报告](docs/report_v3.pdf)** · [正文](docs/report_v3.md) · [核验程序](scripts/verify_loop.py) · [复核与重演说明](docs/proposal_reproduction.md) · [GitHub 仓库](https://github.com/SG841/RSI-MSA)

使用 Python 3.10 或更高版本，在仓库根目录运行下列命令。只需标准库，无需安装机器学习框架、准备特征或调用模型。

```bash
python -m scripts.verify_loop
```

它直接读取仓库中的[真实搜索归档](evidence/proposal_archives/v3.tar.xz)，用逐样本预测重算报告第 3 节的判决，并检查原始请求、回复、策略文档与实际配方之间的对应关系。

| 需要核对的内容 | 正常结果 |
|---|---|
| 失败是否写入反思请求 | 第 15 轮替换文本池化，分差 −2.051，拒绝。该轮记录进入改写请求 |
| 改写后的策略是否进入下一轮 | 第 16 轮请求包含新策略，选择 E46，融合层从 128 维缩至 64 维，分差 +0.383，采纳 |
| 后续候选是否继承这次修改 | 第 17 轮从节点 16 出发，移除注意力后分差 −2.586，拒绝 |
| 只改策略会不会改变选择 | 同一状态和请求种子下，初始策略选 E12，新策略选 E46，另用一批种子复测的验证分差为 +1.284 |

下载后可以用浏览器打开 [docs/proposals/explorer.html](docs/proposals/explorer.html#v3_s3/16)，选择 `v3_s3` 第 16 轮查看代码和原始提案。上述短命令核验封存记录。需要从头训练并重现每轮反馈时，请用[逐轮回放](docs/proposal_reproduction.md#不调用模型重新执行已发生的迭代)。完整 30 轮回放得到路径 0 → 1 → 16。

**关于公开版。** GitHub 提供脱敏后的独立快照。文档中的实验提交号和旧标签指向本地原始历史。公开版在报错记录中替换了本机账户路径，去除了归档属主信息，并相应更新受影响的文件摘要。模型代码、逐样本预测、分数和判决保持不变。第 3 节主案例所在的 `v3.tar.xz` 完整保留了原始字节。

## 提案质量和采纳门槛的五组对照

- [完整结果与配对区间](docs/proposals/summary.md) · [单个视频和重复终点的影响](docs/proposals/influence.md)
- [逐轮复核页](docs/proposals/explorer.html#v3_s0/6) · [900 次提案](docs/proposals/trials.csv) · [每个终点](docs/proposals/endpoints.csv) · [训练种子明细](docs/proposals/training_seeds.csv)
- [实验前约定](docs/proposal_protocol.md) · [运行中断与修复](docs/proposal_restart.md) · [证据索引](evidence/README.md) · [离线复核、重演与从头实验](docs/proposal_reproduction.md)

**改进提案后，在既有 MOSI 划分上观察到稳定提升。** 将任意代码生成改为选择单项编辑。系统用训练视频的四折结果提供先验，并把真实训练得到的验证反馈写入下一轮提案和策略改写。每组 6 次搜索，每次 30 轮。用相同的 20 个新训练种子复测，留在起点的搜索也计入平均。

| 方法 | 测试均分 | 相对 V2 复跑的分差 | 配对 95% 区间 |
|---|---:|---:|---:|
| V2 复跑 | 78.031 | — | — |
| 仅放宽采纳 | 77.830 | −0.201 | [−1.219, +0.815] |
| 仅改提案，原门槛 | **80.284** | +2.253 | [+0.906, +3.604] |
| V3，改提案并放宽 | 79.763 | +1.732 | [+0.354, +3.131] |

V3 相对 V2 复跑，六次搜索全部胜出，20 个训练种子中有 19 个跨搜索均分提高。V3 在每 180 轮中产生 55 个预测未重复且验证提分的候选，V2 复跑为 31 个。保留的 V2 原终点用新种子重训得 77.604，V3 高出 2.159 分。换回上一版使用的种子，两者分别为 78.423 和 80.213。

**建议优先使用新提案和原门槛。** 该组有 72 个新预测且提分的候选。放宽门槛没有显示额外收益。V3 的六个终点只有两种预测，且仅比同一操作库的随机编辑组（79.674）高 0.089 分，区间覆盖零。结果支持改进生成方式，但还无法分离操作库、训练视频先验和策略反思的全部贡献。多轮实验共用同一测试集。

在仓库根目录使用 Python 3.10 可按下列命令从六份独立归档还原结果。该路径无须安装 PyTorch、下载数据或启动生成器。离线交互页可直接用浏览器打开。

```bash
python -m pip install -r requirements-audit.txt
bash scripts/verify_proposals.sh
```

在[第 0 号搜索第 6 轮](docs/proposals/explorer.html#v3_s0/6)可以对照模型的文字假设、程序实际执行的编辑和新旧门槛。检查[第 7 轮](docs/proposals/explorer.html#v3_s0/7)可以看到这一修改如何被继承，以及下一次改动为何被拒绝。

## 新旧反馈与采纳机制的配对复测（v2.0.0）

- [六页复测报告](docs/report_v2.pdf) · [正文源文件](docs/report_v2.md) · [逐轮复核页](docs/reliability/explorer.html)
- [主实验方案](docs/reliability_protocol.md) · [补充诊断](docs/reliability_validation_probe.md) · [跨搜索反馈探索](docs/reliability_memory_protocol.md)
- [配对结果](docs/reliability/summary.md) · [每份入选配方的表现](docs/reliability/endpoints.csv) · [本地复核与完整重跑](docs/reliability_reproduction.md)

**均分提高，未达到稳定提升判据。** 在 540 次新提案中，旧版复跑六次都保留基线。用 20 个全新训练种子重训，旧版测试均分为 78.294，新版为 78.423，差值 +0.129，三维配对 95% 区间为 [−0.341, +0.732]。新版对基线 1 胜、4 平、1 负。第 4 号搜索的[等维融合](docs/reliability/explorer.html#robust_s4/6)提高 1.085 分，第 5 号搜索的[分支 dropout](docs/reliability/explorer.html#robust_s5/24)下降 0.312 分。另有 180 次单列的跨搜索反馈探索，六个终点的源码相同。首版已查看过该测试划分。

在仓库根目录使用 Python 3.10 安装 `requirements-audit.txt` 中的依赖后运行 `bash scripts/verify_reliability.sh`，可从归档重建本轮结果。验证阶段无需 GPU、模型服务或原始数据。完整训练请使用 CPU 锁定环境。下方的原实验复核命令仍然可用。

## 首版实验（v1.1.0）

- [六页技术报告](docs/report.pdf) · [正文源文件](docs/report.md) · [逐轮复核页](docs/explorer.html)
- [十六页原报告](docs/report_full.pdf) · [原版正文](docs/report_full.md) · [排版说明](docs/environment.md#重新排版报告)
- [预先约定的主实验](docs/protocol.md) · [成对策略干预](docs/policy_probe.md) · [复现实验环境](docs/environment.md)
- [四组汇总](docs/results/cohort.md) · [逐次搜索 CSV](docs/results/runs.csv) · [原始记录索引](evidence/README.md)

**实测结论**　四组各做 3 次 30 轮搜索，另做 90 轮初始策略对照。完整组平均验证分提高 0.203 分，五个新训练种子的测试均分由 78.268 变为 78.132，配对差的 95% 区间跨零。系统确实修改了配方并重写了策略，尚无稳定的泛化收益证据。

| 先看什么 | 可直接复核的记录 |
|---|---|
| 真实数据上的修复与采纳 | [full_s2 第 10 轮](docs/explorer.html#full_s2/10) · [八种组件组合](docs/component_check.md) |
| 层间反馈有没有改变提案 | [15 对策略干预](docs/policy_probe.md) · [逐对数据](docs/results/policy_pairs.csv) |
| 同分、错标与随机性 | [梯度检查](docs/gradient_check.md) · [损失编码](docs/loss_probe.md) · [视觉噪声对照](docs/noise_case.md) |
| 真实提案的快速离线演示 | [合成示例第 7 轮](evidence/demo.html#demo_guided/7) · [操作与判决依据](docs/demo.md) |

## 1. 首版实验的复核路径

无需模型权重或 MOSI 特征的入口为[真实提案的短回放](docs/demo.md)。仅看程序控制流可以打开 [Mock 冒烟记录](evidence/smoke.html)。

下列命令均从 Git 仓库根目录运行。记录归档在版本库中，原始特征和语言模型权重单独下载。先做**无需服务、无需数据文件**的核验，Python 3.10 环境安装 `pyyaml numpy scikit-learn` 即可。完整复现建议使用第 2 节的锁定环境。

```bash
python -m scripts.evidence restore evidence/study.tar.xz --into runs/_verified
python audit.py runs/_verified/full_s2
```

若要从归档重建四组对比、谱系图、配对统计、初始策略对照及交互页，安装轻量依赖再运行下面两条命令。此路径不训练候选，也不需要 PyTorch。

```bash
python -m pip install -r requirements-audit.txt
bash scripts/verify_study.sh
```

还原时验证压缩包摘要、文件清单、初始配方、候选差异、提示与原始回复、每个训练种子的预测与评分、早停、父节点抽样、接受门槛、策略回退和终测选择。运行结果来自当时的实测记录。仅核验日志无法证明训练确实发生，下一步可以独立重训。

### 不调用大模型，重新执行一次搜索

安装完整依赖并准备数据后运行。`--through 11` 覆盖第 10 轮的修复与采纳，以及第 11 轮对它的继承和随后被拒绝的修改。去掉该参数可重演整次搜索。请使用全新的输出目录。

```bash
python scripts/replay.py runs/_verified/full_s2 --out runs/key_case --through 11
python audit.py runs/_verified/full_s2 --with-data --retrain-lineage
```

回放到第 11 轮时，`runs/key_case/replay_check.json` 应包含 18 次交互、3 版策略、6,183 个验证预测与最优谱系 `[0, 10]`。在锁定的 CPU 环境中，实测最大绝对预测差为 0。

回放从根节点开始重新训练，重新生成提示。系统提示、反馈、父配方或历史与记录不符时立即失败，修复错误栈只允许安装路径差异。匹配后才注入存档回复。该过程复核原始执行路径。生成新的提案需要第 4 节的真实服务。

`audit.py --with-data` 会重新拟合训练集探针，并对照验证集检查诊断。`--retrain 0 3` 指定有效节点，`--retrain-all` 重训所有有效节点，`--atol 0` 逐值严格比较。审计与回放不读取原始测试特征。跨平台的浮点误差可能改变早停轮次，此时应查看首次分歧。

## 2. 环境与数据

完整实测环境为 Linux x86-64、Python 3.10。CPU 锁文件包含 PyTorch 的 CPU 轮子索引。GPU 用户可在已有 PyTorch 环境中安装 `requirements.txt`。推理服务使用独立进程。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.lock
python scripts/download_data.py
python -m rsi.data --inspect data/MOSI/aligned_50.pkl
```

数据源是 [CMU-MOSI 对齐特征](https://huggingface.co/datasets/tamb2203579/CMU-MOSI/tree/092c41f8843df675ab8a169e41419e74e6ae05da/Processed)，约 367 MB。下载脚本固定上游版本并校验 SHA-256，再离线拆成 `aligned_50.pkl.splits/{train,valid,test}.npz`。本地已有相同的 `.pkl` 时运行同一脚本即可。搜索器不会反序列化单体文件，未拆分时直接报错。`python -m rsi.data --prepare 文件名` 仅供可信的其他 MMSA 文件，pickle 可能执行代码。

## 3. 快速测试

```bash
python -m tests.test_sandbox
python -m unittest discover -v
bash scripts/smoke.sh
```

冒烟脚本运行单元和集成测试，再生成合成特征，完成 8 轮 Mock、4 轮随机、两个新种子终测、复核与出图。输出见 `runs/_dev_analysis/report.md`。如已存在同名运行，移入 `runs/_backups/`。Mock 的候选来自随机局部变异，带可复现的故障注入。它能检验修复和日志链，不能用来证明模型会理解诊断。

单独检查真实基线可用以下命令。评测器把错误也写成 JSON，需检查 `status`。

```bash
python -m rsi.evaluator --recipe recipes/baseline.py --config configs/default.yaml --out runs/base.json
```

## 4. 生成全新的提案

正式实验将同一个冻结的 **Qwen3.5-9B** 通过 vLLM 部署在一张 H100 上，分两个系统提示执行提案与策略改写。小模型训练使用独立的 Linux CPU 进程。原计划的 30B 模型未能完成下载，详见[部署记录](docs/deployment.md)。本仓库不含模型权重。

在评测环境中运行 `python scripts/download_weights.py --study` 下载并验证固定版本。如果已经有完整模型文件，可以用 `--model-path /path/to/model` 校验它，并在服务终端设置 `MODEL` 指向相同目录。

```bash
# 服务终端，激活独立的 vLLM 环境。0 仅作空闲卡示例
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_study.sh

# 评测终端，激活第 2 节的评测环境
source .venv/bin/activate
bash scripts/run_study.sh --prefix repeat_ --out analysis/output
```

脚本顺序核验 full、score_only、no_meta、random，搜索种子为 0、1、2，每组每次 30 轮，核验全部轨迹后再做固定状态策略干预、独立复测与出图。相同命令可自动续跑。已完成的搜索校验配置和源码后跳过。`--phase search|probe|test|analyze` 可以分阶段运行。若只使用默认配置，`scripts/run_all.sh` 默认跑搜索种子 0，支持在命令末尾用 `--set` 传参数。

如需连同初始策略补充组一起生成全新搜索，在新的 Git 副本中准备数据和服务后，单独运行 `bash scripts/reproduce.sh`。它会在所有 15 条独立轨迹结束后、任何终测开始前，先锁定全部入选节点。不要先用上面的示例生成同名测试结果。原始第 6 轮与第 10 轮的人工消融依赖实际候选源文件，在归档复核路径中单独核验。

边界复测是独立诊断，可以在搜索结束后、终测之前单独运行。以下命令对应没有前缀的默认实验名。

```bash
python -m analysis.seed_sensitivity runs/full runs/score_only runs/no_meta runs/random
python -m analysis.contrasts --policy runs/full runs/full_s1 runs/full_s2 \
  --sensitivity runs/full runs/score_only runs/no_meta runs/random --out analysis/output
```

### 独立控制一次运行

以下是可改配置的示例，使用 `configs/default.yaml` 指向的本地服务（端口 8000，模型别名 `improver`）。如要复现正式参数，用上面的 `scripts/run_study.sh`。

```bash
python loop.py --set exp_name=trial loop.iterations=10 meta.every=5
python final_test.py --run runs/trial --lineage --seeds 100 101 102 103 104
python audit.py runs/trial --with-data
python analysis/analyze.py runs/trial --out analysis/output
python -m analysis.explorer runs/trial --out analysis/output/explorer.html
```

- `loop.py --resume` 必须传入相同配置。`--overwrite` 先将整个旧目录移到备份目录。每次启动会记录 Git 版本、源码摘要、运行环境和数据摘要。
- `final_test.py` 默认锁定根节点和验证最优节点。`--lineage` 增加整条谱系，`--top K` 和 `--nodes …` 可在首次终测前扩充集合。选择文件写入后需以原节点和原种子续跑，成功节点校验后跳过。
- 服务错误会重试。`RSI_API_KEY` 仅在运行时读取。默认使用本地服务，若主动配置远程服务，完整反馈会包含验证错例的截断转录文本。
- `scripts/serve_vllm.sh` 保留 30B FP8 部署选项，`scripts/serve_cpu.sh` 与 `scripts/run_cpu.sh` 提供 Q8_0 备选。不同权重与运行时会产生不同轨迹，不能用它们推断本文模型的实测结果。

## 5. 看一条候选的证据链

| 位置 | 可验证内容 |
|---|---|
| `launch.json`、`config.yaml`、`protected_hashes.json` | 执行版本、种子、数据和六个锁定模块 |
| `nodes/NNNN/llm_0_propose.md`、`exchanges.json` | 系统提示、实际输入、原始输出、解码种子、调用量 |
| `nodes/NNNN/failed_0.*`、`llm_1_repair.md` | 若有修复，可核对失败代码、错误与修改 |
| `nodes/NNNN/recipe.py`、`diff.patch` | 最终源码与相对真实父节点的变更 |
| `nodes/NNNN/eval.json`、`node.json` | 每个训练种子的轨迹和预测、消融、参数量、分差、门槛与决策 |
| `archive.jsonl`、`summary.json` | 全部尝试、入选路径及封存摘要 |
| `strategies/v*.md`、`strategy_log.jsonl` | 版本正文、改写依据、窗口指标、各历史策略的折算分与回退 |
| `selection.json`、`final/*/eval.json`、`final_test.json` | 新种子、锁定节点、复测的逐样本预测和汇总 |

## 6. 可信边界

不要直接执行候选源码。评测采用 AST 限制、受限内置函数、独立子进程、资源与超时控制。Linux CPU 路径可用 `eval.require_isolation=true` 强制系统级限制。其他平台和 GPU 模式请在额外隔离的环境中运行。哈希能发现数据或程序改动，无法抵挡同时控制文件和校验记录的写入者。详细限制见技术报告。

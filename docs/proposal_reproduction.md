# V3 的实验与核验

[五组主实验方案](proposal_protocol.md)在搜索前写入 `8ccaef2`，包含各组条件、种子以及稳定性判据。正式搜索使用 `ea3adcd`。原有的 [V2 报告](report_v2.pdf)和 `v2.0.0` 标签均保留在本地。此次使用相同的 MOSI 数据划分，不能把更换种子当作更换测试数据。

[GitHub 版本](https://github.com/SG841/RSI-MSA)是独立的脱敏快照。文中旧提交号用于识别本地原始记录，公开仓库没有收录含本机路径的 Git 历史。受路径脱敏影响的文件及其引用使用公开版摘要。第 3 节的主案例、同状态对照和原门槛实例所在的 V3、edit 归档与本地原件逐字节一致。

## 复核报告第 3 节

使用 Python 3.10 或更高版本，在仓库根目录运行 `python -m scripts.verify_loop`。该脚本只需要标准库，直接从压缩归档中读取指定记录，不执行候选源码。它独立计算验证极性分数和各项采纳条件，同时核对真实请求中的策略、父节点、操作与源码。可执行 `python -m unittest tests.test_verify_loop -v` 验证程序能发现预测篡改、替换策略和对照种子不一致。

在[逐轮复核页](proposals/explorer.html#v3_s3/16)选择 `v3_s3`。按下节命令解包后，从 `runs/_verified_proposals/` 进入相应目录查阅原件。

| 证据 | 文件 | 核验问题 |
|---|---|---|
| 反馈 | `v3_s3/strategies/v3_meta_exchange.json` | 第 15 轮的分差和拒绝结果是否进入策略改写请求 |
| 策略更新 | `v3_s3/strategies/v3.md`、`v3_s3/nodes/0016/exchanges.json` | 改写出的文本是否实际出现在第 16 轮的输入里 |
| 执行和判决 | `v3_s3/nodes/0016/` 中的 `diff.patch`、`eval.json`、`node.json` | 源码是否只改了融合层宽度，能否从预测重算分差和采纳条件 |
| 继承 | `v3_s3/nodes/0017/node.json`、`recipe.py` | 父节点是否为 16，隐藏层是否仍为 64 维 |
| 同状态对照 | `v3_s0/proposal_probe/requests/s3_16_current.json` 与 `s3_16_initial.json` | 除策略文本外，请求是否一致，两个操作选择是否不同 |

所有补充干预统一保存在 `v3_s0/proposal_probe/`。其中 `s3_16` 表示第 3 号搜索的第 16 轮。短核验只复算已发生的记录，若需重新训练请继续阅读逐轮重演步骤。

## 直接查看

- [技术报告](report_v3.pdf)包含每个研究问题的证据与限制。[逐轮复核页](proposals/explorer.html)用本地数据展示不同条件的终点、采纳门槛、策略变化、提案依据和代码差异。
- [提案质量](proposals/quality.json)与[逐轮数据](proposals/trials.csv)包含五组各 180 个候选。每条搜索内对包含零标签的连续预测去重，根也参与比较。新预测且提分的分母包括全部 180 轮，避免忽略无效提案。
- [配对结果](proposals/summary.md)分开汇报新旧训练种子。[单次搜索的终点](proposals/endpoints.csv)每行给出 20 个新训练种子的汇总。[逐种子分数](proposals/training_seeds.csv)用 `batch` 区分主结果和衔接检查。`frozen` 是六条 V2 原搜索的同一选择，`v2` 是使用原代码重新搜索。两组可能选出不同模型。
- [只读提案检查](proposal_probe.md)与[注意力机制验证](proposal_attention.md)均为探索性诊断，只使用训练与验证数据。前者对相同状态下重新生成的提案按配置去重后训练，后者用相同初始化顺序检查学习到的注意力。
- [删除单个视频和种子的敏感性检查](proposals/influence.md)由 `python -m proposals.influence` 在主结果之后计算。它还报告了 120 个配对的胜平负及对不同终点等权后的分差。该检查只读取已选模型的预测，没有更新提案、门槛或选点。

## 从原始记录重建结果

下载仓库并解压，或用 Git 克隆后进入仓库根目录。以下命令使用 Python 3.10，不需要原始特征、PyTorch 或推理服务。

```bash
python -m pip install -r requirements-audit.txt
bash scripts/verify_proposals.sh
```

脚本自动校验并还原[六份分组归档](../evidence/proposal_archives/)，默认解包到 `runs/_verified_proposals`，表格写入 `analysis/output/proposals`。将 `WORKERS` 设置为合适的 CPU 并行数可加快核验。脚本首先验证每条轨迹的代码、原始回复、门槛、预测和策略。随后校验两批种子、受保护文件和预先封存清单，重新计算所有比较。最后另用 scikit-learn 和直接对片段加权的实现独立复算评分与区间。可用 `diff -qr docs/proposals analysis/output/proposals` 比较重建结果与随附文件。

若只需复核训练视频四折与操作表，不必解包主实验，执行 `python -m proposals.pilot --verify`。预试验的 `index.json` 是训练分片中的匿名视频分组、标签与划分。`cells.json.xz` 保存每个操作在各折的早停轨迹和留出预测，`summary.json` 是输入提案器的汇总。主实验归档不保存整份数据或语言模型权重。

## 不调用模型，重新执行已发生的迭代

先按[环境说明](environment.md)安装 CPU 锁定环境，准备可信 MOSI 特征，再完成前节的解包。仅重演搜索时只需要 `train.npz`、`valid.npz` 和 `manifest.json`。指定尚不存在的输出目录。

```bash
python scripts/replay.py runs/_verified_proposals/v3_s0 --out runs/case0 --through 7
python scripts/replay.py runs/_verified_proposals/v3_s3 --out runs/case3
python scripts/replay.py runs/_verified_proposals/uniform_s1 --out runs/ordinal --through 4
python audit.py runs/_verified_proposals/v3_s3 --with-data --retrain-lineage --atol 0
```

前两条命令重新构造每次请求，核对无误才读入存档回复并执行训练。`nodes/0001`、`nodes/0006` 下的 `exchanges.json`、`recipe.py` 和 `node.json` 对应选择、实际程序和判决。`strategies/v1_meta_exchange.json` 给出首次策略反思。第三条重演随机对照中曾触发实现错误的路径。前三条分别生成 `replay_check.json`，可逐项对照[实测回放](../evidence/proposal_replays.json)。第四条按相同种子重新训练入选谱系，核对训练轨迹、诊断和全部预测。跨机器浮点差异可能触发不同早停轮次。重新调用语言模型也可能因批处理、驱动和运行环境差异生成不同的编辑。

### 严格重训全部入选谱系

用 Bash 从已解包的记录复查 36 条谱系。下列命令按组顺序执行。实测为节省时间，将同一命令按轨迹分给 10 个单线程评测进程，最后按相同顺序合并记录。可先只运行上一节的单条命令。

```bash
python audit.py runs/_verified_proposals/{v2,gate,edit,v3,uniform,frozen}_s{0..5} \
  --with-data --retrain-lineage --atol 0 --out analysis/output/lineages.json
diff evidence/proposal_lineages.json analysis/output/lineages.json
```

在只放入训练和验证特征的独立 Git 副本中，[重训结果](../evidence/proposal_lineages.json)覆盖 91 个节点、1,092 次训练和 17,456 个 epoch。按原搜索各自的 12 个训练种子，分数、诊断、每轮训练轨迹、250,068 个验证预测和 750,204 个逐模态置零预测均逐项相同。这里包含重复根和相同程序。此项复查验证入选谱系中的实际训练，未再次训练终测模型。终测的独立核对使用归档中的测试预测重算 2,680 个分数和两批区间。

## 如何理解计算成本

每组匹配的是轮数和每轮资源上限。[逐次搜索记录](proposals/searches.csv)中 `wall_sec` 包括训练、推理和等待。六次搜索的单次耗时中位数分别为 V2 复跑 44.0 分钟、仅放宽 45.8 分钟、仅改提案 33.6 分钟、V3 33.0 分钟、随机编辑 28.6 分钟。各组同时运行，受并发排队影响，不能把这些数相加作为总耗时或 GPU 时间。正式搜索完成到补充诊断开始之间，推理服务还空等了约 3 小时 36 分钟。诊断后已关闭服务。

四折先验每次构建需 624 次训练，使用结构化提案的三组共用一套操作定义，仅模型选操作的两组读入先验分数。修复后重做过一次先验。补充诊断另有 26 个程序各 12 个种子的训练和 4 种注意力设置各 20 个种子的训练。这些成本与 900 次正式提案和 2,680 次终测重训分开统计。调用次数和词元用量见[服务记录](../evidence/proposal_service.json)。

## 从头做一次新实验

1. 用 `requirements-cpu.lock` 准备评测环境。按[原环境说明](environment.md)另行配置本地 Qwen3.5-9B、vLLM 与数据。实际推理为单张 H100、显存比例 0.305、最多 10 个并发序列。推理仅监听本机的鉴权端口。
2. 在新工作副本中运行以下准备命令。它们将原版搜索状态复制为历史参照，不改动原版归档。若此前已解包 V2，可跳过重复解包。

```bash
python -m scripts.evidence restore evidence/reliability.tar.xz --into runs/_reliability_verified --workers 4
python -m proposals.holdout prepare --old runs/_reliability_verified
python -m proposals.preflight --workers 4
python -m proposals.pilot --out runs/new_pilot --workers 4 --compact
```

预试验的四折与正式搜索分离。已有封存先验随仓库提供，重跑时将 `runs/new_pilot/summary.json` 与 `evidence/proposal_pilot/summary.json` 对照。若需让新实验使用重建的先验，单独在新实验副本执行 `cp runs/new_pilot/{index.json,summary.json,cells.json.xz} evidence/proposal_pilot/` 并运行 `python -m proposals.pilot --verify`。不要替换原归档中的文件或在同一搜索中途换表。

3. 在单独的推理环境启动服务。用实际可用的 GPU 编号替换 0。

```bash
CUDA_VISIBLE_DEVICES=0 GPU_MEMORY_FRACTION=0.305 MAX_SEQUENCES=10 bash scripts/serve_study.sh
```

4. 在评测端运行。正式实验使用只含训练、验证和清单的副本，另加 `--require-no-test-file` 检查。`--workers` 是并发搜索数，和推理服务能处理的并发请求数不同。重复运行同一命令会跳过已完成且通过核验的轨迹，并从未完成轨迹的最后一条完整记录继续。`--only` 可选择 `v2 gate edit v3 uniform` 中的一个或多个组。

```bash
python -m proposals.study --workers 5
python -m proposals.probe --workers 4
python -m proposals.attention --workers 4
python -m proposals.holdout seal --plan runs/my_v3_plan.json --workers 4
```

5. 保存本次终测清单。关闭推理服务，放入与清单匹配的测试分片。单独执行终测并生成分析。不得在查看终测结果后按得分重选终点。

```bash
python -m proposals.holdout test --plan runs/my_v3_plan.json --workers 4
python -m proposals.results --plan runs/my_v3_plan.json
OPENBLAS_NUM_THREADS=1 python -m scripts.check_proposal_scores --root runs/proposals
python -m proposals.influence
python -m proposals.browser
python -m proposals.figures
```

门槛、搜索和生成器的源码分别在 [proposals/driver.py](../proposals/driver.py)、[proposals/policy.py](../proposals/policy.py)、[proposals/library.py](../proposals/library.py)。新的 V3 轨迹会记录相关模块及先验摘要。脚本保留原策略层的窗口更新和回退机制。操作表只限制生成器可用的编辑，采纳与否仍由真实训练结果决定。

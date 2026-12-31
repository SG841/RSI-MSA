# 迭代证据

归档按实验目录保留机器可读记录。使用 `scripts.evidence` 可以在新的 Git 工作副本中还原。每份 `.tar.xz` 旁边的 `.tar.json` 给出文件摘要、大小和逐次审计统计。恢复到已有目录时只校验，不覆盖现有结果。

## 已保留的运行

| 归档 | 内容 | 快速入口 |
|---|---|---|
| [proposal_archives/](proposal_archives/) | 第三轮五组共 900 次新提案、6 份历史对照、补充检查和 67 项终测，各保存两批种子 | [五页报告](../docs/report_v3.pdf) · [逐轮复核页](../docs/proposals/explorer.html#v3_s3/16) · [重建说明](../docs/proposal_reproduction.md) |
| [reliability.tar.xz](reliability.tar.xz) | 18 条配对搜索、6 条跨搜索反馈探索、1 条历史对照副本，含原始提示、回复、验证预测和 36 项终测 | [复核页](../docs/reliability/explorer.html) · [重训与复核](../docs/reliability_reproduction.md) |
| [study.tar.xz](study.tar.xz) | 四组主实验与初始策略对照，共 15 条 MOSI 轨迹，另有成对策略干预、训练种子复测及三项故障与归因检查 | [逐轮浏览](../docs/explorer.html) |
| [demo.tar.xz](demo.tar.xz) | Qwen3.5-9B 真实提案，两条合成数据短轨迹 | [第 7 轮的修复与接受](demo.html#demo_guided/7) |
| [pilots.tar.xz](pilots.tar.xz) | 正式实验前的两次真实服务检活，失败也全部保留 | [部署与故障](../docs/deployment.md) |
| [smoke.tar.xz](smoke.tar.xz) | Mock 与随机控制流测试 | [模拟流程](smoke.html) |

## 第三轮的提案与门槛对照

在提交 `8ccaef2` [预先约定](../docs/proposal_protocol.md)实验，在 `5356e97` [锁定终测](proposal_plan.json)。以下每个包均含 6 条搜索，各有一个同名的 `.tar.json` 校验清单。六份归档总计 36 条轨迹，每条包括根和 30 轮判决。按 20 个新种子和 20 个原种子重训 67 项入选模型，含重复出现的根，共 2,680 次重训。若终点为根，则仅训练一次。

| 记录 | 对照条件 |
|---|---|
| [v2.tar.xz](proposal_archives/v2.tar.xz) | 同批重跑 V2，旧提案和原门槛 |
| [gate.tar.xz](proposal_archives/gate.tar.xz) | 仅放宽门槛 |
| [edit.tar.xz](proposal_archives/edit.tar.xz) | 仅改提案，保留原门槛 |
| [v3.tar.xz](proposal_archives/v3.tar.xz) | 改提案并放宽，`v3_s0` 下另有策略与注意力检查 |
| [uniform.tar.xz](proposal_archives/uniform.tar.xz) | 同一操作库随机编辑，采用放宽规则 |
| [frozen.tar.xz](proposal_archives/frozen.tar.xz) | 按 V2 原始选择重新训练，原始搜索与程序摘要按[上一轮封存清单](reliability_plan.json)核对 |

[训练视频预试验](proposal_pilot/)包含四折划分、分数、留出预测、早停记录和独立进程预检。修复首次运行中出现的序数损失实现错误后，各组全部从头开始。[中断批次](proposal_interrupted.tar.xz)和[清单](proposal_interrupted.tar.json)保留 69 次原判决，详见[修复说明](../docs/proposal_restart.md)。这些判决不进入正式结果。

[服务核对](proposal_service.json)记录正式运行 999 次请求、诊断 78 次请求、中断前 68 次响应，合计 1,145 次。[重演记录](proposal_replays.json)包含 `v3_s0` 前 7 轮、`v3_s3` 全部 30 轮和 `uniform_s1` 前 4 轮。共核对 112,668 个逐种子验证预测，最大绝对差为零。`failed_nodes` 表示原搜索中出现、在回放中重现的无效提案。

安装仓库根目录的 `requirements-audit.txt` 后执行 `bash scripts/verify_proposals.sh` 即可统一还原。单独还原一组可以用 `python -m scripts.evidence restore evidence/proposal_archives/v3.tar.xz --into runs/_v3_only`。这两种用法请指定各自的目录。若目标目录已存在，恢复工具只会在该目录中核验预期文件，不会补齐缺失的组。

另在只含训练、验证特征的 Git 副本中，按已封存的配方从头训练所有入选谱系。[零容差核对记录](proposal_lineages.json)包括 36 条谱系合计 91 个节点，覆盖 1,092 次训练，命令见[严格重训说明](../docs/proposal_reproduction.md#严格重训全部入选谱系)。这里的 `retrained` 包含从根到所选配方的节点号，`final` 只统计从已存预测复核的终测项目数。

## 第二轮配对复测的封存记录

新一轮评测前分别以 `f3a736d`、`98fce13` 提交了[主实验清单](reliability_plan.json)和[探索组清单](memory_plan.json)。原实验用过同一份测试视频。此次每次搜索仅复测根和已选终点，二者相同就只重训一次。每项复测分别用 20 个新种子和 5 个原种子，共有 900 次重训。共同的根节点和重复出现的同一配方不能算独立发现。

[用量](reliability_service.json)记录了 1,109 个成功响应，其中 1,104 个进入 720 轮完整搜索，另 5 个对应中断前未提交的初稿。[回放与恢复](reliability_checks.json)记录了恢复前缀、重复调用、一次完整回放、一次关键采纳回放和另一份入选配方的严格重训。搜索日志中的节点评价包含全部有效训练种子的预测。测试特征与推理服务的本地密钥不打包。

## 首版封存记录

正式运行的 [终测清单](holdout_plan.json) 在首次打开 MOSI 测试分片之前已写入本地提交 `a1e3201`。该清单锁定 15 条谱系、20 次节点复测和训练种子 100–104。重复出现的同一根节点不算独立模型。随机搜索中途被中断的四个候选另存于 `interrupted-*`，逐文件核对恢复前后源码一致，没有把未完成的尝试当作额外提案。

[服务核对记录](service.json)显示，服务端本地记录的 623 个成功响应与存档调用总数一致。其中主实验 398、补充策略 138、成对干预 37、合成示例 38、检活 12。HTTP 成功只说明返回了回复，不保证提案解析成功或通过评测。服务已关闭，不需要服务端密钥来阅读、验证或回放。

[全部重训记录](retraining.json)覆盖了 15 次根模型、450 个候选中能通过评测的 344 个模型。每个节点都在另一个 Git 副本中用相同三个训练种子独立重训，要求分数、诊断、每个 epoch 的损失与分数、验证与置零预测最大绝对差为零。记录中的 `final: 0` 表示独立搜索复现过程不检查终测，与另行保存的终测结果相互隔离。

```bash
# 只安装 requirements-audit.txt，复算存档和重建图表
bash scripts/verify_study.sh

# 需完整评测环境和准备好的数据，重新训练所有可执行节点
python audit.py runs/_verified/{full,score_only,no_meta,random,guided}{,_s1,_s2} \
  --with-data --retrain-all --atol 0
```

后一个命令计算量大。先验证某个具体节点可以使用 `python audit.py runs/_verified/full_s2 --with-data --retrain 0 10 --atol 0`。

## 流程验证

```bash
python -m scripts.evidence restore evidence/smoke.tar.xz --into runs/_examples
python audit.py runs/_examples/mosi_smoke
```

[离线浏览](smoke.html)覆盖以下四次流程测试。

| 名称 | 数据与提案方式 | 轮次 | 验证目的 |
|---|---|---:|---|
| `smoke` | 合成数据，Mock | 8 | 修复、两次策略更新、跨代继承和谱系终测 |
| `smoke_random` | 合成数据，随机 | 4 | 独立重采样和新种子终测 |
| `mosi_smoke` | MOSI，Mock | 8 | 真实评测器、连续反馈、窗口回退和配方继承 |
| `mosi_smoke_random` | MOSI，随机 | 4 | 真实数据与无反馈算子的接口一致性 |

这四组预算较短且不完全匹配，只用于工程核验。两个 MOSI 流程测试均未读取原始测试特征。`mosi-smoke-retraining.json` 记录对其中 14 个节点的独立重训，允许绝对误差为零。要重做这项检查，先按仓库说明准备数据和完整 CPU 环境。

```bash
python audit.py runs/_examples/mosi_smoke runs/_examples/mosi_smoke_random \
  --with-data --retrain-all --atol 0
```

## 如何区分核验的强度

1. 摘要校验能检测文件是否与这一版 Git 中的记录一致。
2. `audit.py` 从实际输入和回复重建动作，再从逐样本预测复算指标、门槛、父子关系与策略选择。
3. `--with-data` 从独立的训练、验证文件重新估计诊断探针。`--retrain-all` 重新训练已成功执行的候选。
4. `scripts/replay.py` 在每一步比对新算出的提示与存档提示。只有匹配后才释放原回复，不需要模型权重。
5. 重新运行语言模型生成新的轨迹会受到采样、量化方式和运行时影响。它检验重复实验的稳定性，并不替代逐条回放。

归档不打包特征矩阵、模型权重、密钥或虚拟环境。为了能独立复算，评测记录保留了逐样本分数、标签、匿名视频组及少量验证错例转录。对外分享前应按数据使用条款检查这些记录。

## 独立重训

[random-retraining.json](random-retraining.json) 记录 3 组随机对照共 93 个节点的独立核验。另一个本地 Git 副本中仅复制了训练、验证文件和清单，每个节点重新调用独立进程训练。与归档逐值比较了验证分、诊断、验证及置零预测、每轮训练损失与分数。复核范围包括被拒绝的节点，未将临时中断计作额外提案。

对应记录可在还原正式归档并准备 MOSI 后，通过以下命令复查。

```bash
python audit.py runs/_verified/random runs/_verified/random_s1 runs/_verified/random_s2 \
  --with-data --retrain-all --atol 0
```

## 从根节点重新运行整个闭环

[逐轮回放核验](replay-checks.json)覆盖默认解码检活、两条合成轨迹和真实的 `score_only_s1`。这些回放在另一个 Git 副本从头训练。原服务不参与回放。以真实的 30 轮轨迹为例，43 次交互全部匹配，其中 8 次修复提示只需规范化堆栈里的目录前缀。有效节点的 17,862 个验证预测最大绝对差为零。重演不访问测试分片或测试结果，原始推理模型是否能重新采样出相同程序由另一项成对实验检验。

```bash
python scripts/replay.py runs/_verified/score_only_s1 --out runs/replay_score_only_s1
```

命令完成后查看回放目录中的 `replay_check.json`。没有原始特征时，可按[短示例](../docs/demo.md)用合成数据达到相同的复核目的。

完整诊断运行 `full_s2` 的 30 轮也已独立重演。43 次交互、8 次修复提示、6 版策略、6 个无效节点和 17,175 个验证输出全部匹配。可先只重演到关键的第 10 轮。

```bash
python scripts/replay.py runs/_verified/full_s2 --out runs/replay_full_s2 --through 10
```

# RSI-MSA 实验记录

主指标为 `acc2_f1`，数值越大越好。曲线仅更新已接受节点，计数不含根。

**使用合成数据，分数不能外推到真实 MOSI 任务。**

| 实验 | 数据 | 轮次 | 起点 | 所选 | 验证分 | 变化 | 收/拒/无效 | 修复 | 调用 | 完成 epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demo_guided | synthetic | 12 | 73.177 | #7 | 88.353 | +15.176 | 3/8/1 | 2 | 17 | 192 |
| demo | synthetic | 12 | 73.177 | #0 | 73.177 | +0.000 | 0/8/4 | 6 | 21 | 144 |

![比较](fig_compare.png)

## demo_guided

![验证轨迹](fig_demo_guided_trajectory.png)

### 最优谱系

| 节点 | 父 | 策略 | 类别 | 验证分 | 增量 | 门槛 | 提案自述 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | — | 0 | baseline | 73.177 | — | — | Initial late fusion |
| 1 | 0 | 0 | optimization | 76.807 | +3.629 | 2.112 | Increased base learning rate from 0.001 to 0.002 to improve convergence speed and reduce early overfitting. |
| 2 | 1 | 0 | loss | 87.649 | +10.842 | 2.112 | Replaced L1 loss with MSE loss to increase penalty on large errors, targeting improved correlation and stability on weak sentiment samples. |
| 7 | 2 | 2 | fusion | 88.353 | +0.704 | 0.509 | Replaced the flawed multi-head attention block (which assumed uniform dimensions and failed due to shape mismatch) with a Gated Fusion module that projects each modality to a common hidden space and uses a gating mechanism to dynamically blend them, ensuring compatibility with arbitrary input dimensions while maintaining the hypothesis of dynamic modality weighting. |

### 新种子重训

![迁移](fig_demo_guided_lineage_test.png)

| 节点 | 验证分 | 测试分 ± 总体标准差 | Acc2 | F1 | MAE | 相关系数 | Acc7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 73.877 | 79.292 ± 1.073 | 0.7935 | 0.7924 | 1.0393 | 0.7151 | 0.2969 |
| 1 | 75.995 | 82.032 ± 1.667 | 0.8207 | 0.8200 | 0.8688 | 0.7407 | 0.3542 |
| 2 | 83.317 | 85.873 ± 1.087 | 0.8587 | 0.8588 | 0.6711 | 0.8353 | 0.4688 |
| 7 | 88.353 | 86.416 ± 0.544 | 0.8641 | 0.8642 | 0.6505 | 0.8695 | 0.4688 |

终点相对根节点的测试分差为 **+7.124**。按 96 个组配对重采样 10000 次，95% 百分位区间为 [-1.535, +15.818]。区间以当前已训练模型为条件，未重做搜索。

### 改动类别

| 类别 | 接受 | 拒绝 | 无效 |
| --- | --- | --- | --- |
| fusion | 1 | 1 | 1 |
| loss | 1 | 5 | 0 |
| optimization | 1 | 0 | 0 |
| regularization | 0 | 2 | 0 |

### 策略演化

| 轮次 | 策略 | 基底 | 接受率 | 无效率 | mean_norm_delta | raw_efficiency | 入选基底 decayed_score | hard_reverted | 入选 | 回退 | 动作 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–3 | 0 | — | 0.67 | 0.00 | -0.343 | +0.162 | +0.162 | False | 0 | False | update |
| 4–6 | 1 | 0 | 0.00 | 0.00 | -2.074 | -1.037 | +0.138 | False | 0 | True | update |
| 7–9 | 2 | 0 | 0.33 | 0.33 | +0.824 | +0.412 | +0.117 | True | 0 | True | update |
| 10–12 | 3 | 0 | 0.00 | 0.00 | -3.986 | -1.993 | +0.099 | False | 0 | True | close |

最后完整窗口仅评估，未写入未使用的新版本。不足一个窗口的尾部不参与回退判决。

## demo

![验证轨迹](fig_demo_trajectory.png)

### 最优谱系

| 节点 | 父 | 策略 | 类别 | 验证分 | 增量 | 门槛 | 提案自述 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | — | 0 | baseline | 73.177 | — | — | Initial late fusion |

### 新种子重训

![迁移](fig_demo_lineage_test.png)

| 节点 | 验证分 | 测试分 ± 总体标准差 | Acc2 | F1 | MAE | 相关系数 | Acc7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 73.877 | 79.292 ± 1.073 | 0.7935 | 0.7924 | 1.0393 | 0.7151 | 0.2969 |

终点相对根节点的测试分差为 **+0.000**。按 96 个组配对重采样 10000 次，95% 百分位区间为 [+0.000, +0.000]。区间以当前已训练模型为条件，未重做搜索。

### 改动类别

| 类别 | 接受 | 拒绝 | 无效 |
| --- | --- | --- | --- |
| architecture | 0 | 0 | 1 |
| fusion | 0 | 0 | 1 |
| loss | 0 | 8 | 2 |

### 策略演化

| 轮次 | 策略 | 基底 | 接受率 | 无效率 | mean_norm_delta | raw_efficiency | 入选基底 decayed_score | hard_reverted | 入选 | 回退 | 动作 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–3 | 0 | — | 0.00 | 0.67 | +0.000 | -0.333 | -0.333 | True | 0 | False | update |
| 4–6 | 1 | 0 | 0.00 | 0.00 | +0.000 | +0.000 | +0.000 | False | 1 | False | update |
| 7–9 | 2 | 1 | 0.00 | 0.33 | +0.000 | -0.167 | +0.000 | True | 1 | True | update |
| 10–12 | 3 | 1 | 0.00 | 0.33 | +0.000 | -0.167 | +0.000 | True | 1 | True | close |

最后完整窗口仅评估，未写入未使用的新版本。不足一个窗口的尾部不参与回退判决。

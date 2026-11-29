# 实验记录总表

> **填写与校验规则**
> 1. **数据同源**：所有得分、$Q_{\text{bias}}$ 及耗时指标均由 `logs/<exp_id>/eval_metrics.jsonl` 通过统计脚本自动汇总生成，禁止手抄估算；
> 2. **版本可追溯**：`Commit Hash` 须为实际运行实验时的精确提交哈希，严禁使用 `-dirty` 工作区运行正式实验；
> 3. **全量重跑原则**：若修改了环境 Wrapper 或超参数，必须清空旧日志并全量重跑受影响的实验组。

---

## 1. 本地软硬件环境快照

| 硬件 / 软件组件 | 实际配置信息（待填入） | 备注 |
| :--- | :--- | :--- |
| **GPU 型号与显存** | | `float32` 训练 |
| **CPU 型号与核心数** | | 向量化环境路数：`num_envs = ` |
| **系统内存 (RAM)** | | Replay Buffer 容量与数据类型： |
| **操作系统与 Python** | | |
| **核心依赖版本** | `torch==`, `gymnasium==`, `ale-py==`, `rliable==` | 锁定于 `requirements.txt` |

---

## 2. 冒烟自检与随机策略基线记录

| 实验 ID | Commit Hash | 训练预算 (`env frames`) | 实测吞吐率 (`FPS`) | 实测耗时 | 随机策略基准 (100 eps IQM) | 冒烟末期得分 (Raw) | 工程核验状态 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `smoke_dqn` | | 1,000,000 | | | | | `[ ]` 单次跳帧(4) `[ ]` 失命清栈 `[ ]` MaxPool 生效 |

---

## 3. 核心对比与消融实验总表（全组 40M `env frames` × 3 Seeds `{0, 1, 2}`）

| 实验编号 | 模型 / 变体名称 | Commit Hash | Final IQM Score (95% CI) | Steps-to-Threshold (350 / 500) | Best Eval Score (参考) | Held-out $Q_{\text{bias}}$ (末期) | 单组平均耗时 (h) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Exp-1` | **Vanilla DQN**（基线：单流 + Max + Uniform） | | | | | | |
| `Exp-2` | **Double DQN**（单流 + Double + Uniform） | | | | | | |
| `Exp-3` | **Dueling DQN**（双流 $V+A$ + Max + Uniform） | | | | | | |
| `Exp-4` | **D3QN**（双流 $V+A$ + Double + Uniform，基座） | | | | | | |
| `Abl-1b` | **D3QN + PER**（$\alpha=0.6, \beta: 0.4 \to 1.0$） | | | | | | |
| `Abl-1c` | **D3QN + PER w/o IS**（$\alpha=0.6, \beta=0$） | | | | | | |
| `Abl-2a` | **D3QN w/o Max-Pooling**（仅取跳帧最后 1 帧） | | | | | | |

> 注：`Abl-1a`（D3QN 均匀采样对照）直接复用 `Exp-4` 成绩，无需重复训练。

---

## 4. 统计检验与因子交互项汇总（由 `rliable` 自动计算）

| 对比 / 因子效应项 | 对应 RQ | 效应量定义 | 绝对差值 / 交互项 (95% Bootstrap CI) | 概率性提升 $P(X > Y)$ | 统计判定（CI 不跨 0 或 $P \ge 0.95$） |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Double 净效应** | RQ1 | $\text{Exp-2} - \text{Exp-1}$ | | | |
| **Dueling 净效应** | RQ2 | $\text{Exp-3} - \text{Exp-1}$ | | | |
| **架构 $2\times 2$ 协同交互项** | RQ3 | $\Delta_{\text{int}} = (\text{Exp-4}-\text{Exp-3}) - (\text{Exp-2}-\text{Exp-1})$ | | | |
| **PER 完整净增益** | RQ4 | $\text{Abl-1b} - \text{Exp-4}$ | | | |
| **IS 偏差修正净贡献** | RQ4 | $\Delta_{\text{IS}} = \text{Abl-1b} - \text{Abl-1c}$ | | | |
| **Max-Pooling 缺失损失** | RQ5 | $\text{Abl-2a} - \text{Exp-4}$ | | | |

---

## 5. 基础行为与内部机理辅助统计（评估最后 50 回合均值）

| 实验编号 | 单回合均分 (Raw) | 单条命均分 | 平均存活步数 (`agent steps`) | 射击类动作占比 (`FIRE` 系) | 纯移动/静止占比 | 末期平均 TD-Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Random Agent` | | | | | | — |
| `Exp-1 (Vanilla)` | | | | | | |
| `Exp-2 (Double)` | | | | | | |
| `Exp-3 (Dueling)` | | | | | | |
| `Exp-4 (D3QN)` | | | | | | |
| `Abl-1b (D3QN+PER)` | | | | | | |
| `Abl-1c (w/o IS)` | | | | | | |
| `Abl-2a (w/o MaxPool)` | | | | | | |
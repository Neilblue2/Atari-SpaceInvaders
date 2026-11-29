# 基于 DQN 的 Atari Space Invaders 强化学习项目：基线与消融实验设计方案（轻量务实版）

## 一、 项目定位与轻量化核心约束

本方案面向单卡 GPU（$\ge 6\text{ GB}$ 显存）环境与个人开发周期，在保留学术严谨性（统一计量口径、全因子对照、Held-out $Q_{\text{bias}}$ 诊断、`rliable` 统计）的前提下，精简训练步数与冗余消融，确保在 **3\~5 天**内可完整复现并交付高质量实验报告。

| 约束维度 | 锁定设定（轻量务实版） | 工程与统计说明 | 
| ----- | ----- | ----- | 
| **硬件配置** | 单卡 GPU $\ge 6\text{ GB}$ 显存；内存 $\ge 16\text{ GB}$（推荐 32 GB） | 显存占用约 $1.5\text{ GB}$；启用 8 路 `AsyncVectorEnv` 并行采样；Replay Buffer 存 `uint8`（`250k` 约占 $7\text{ GB}$ RAM，`500k` 约占 $14\text{ GB}$）。 | 
| **训练预算** | **全组统一 10 M `env frames`**（$= 2.5\text{ M}$ `agent steps` $= 2.5\text{ M}$ 次梯度更新） | 单次 10M 训练（8 路向量化）约需 **4\~6 小时**；全量 21 次训练总计约 **3.5\~5 天**。 | 
| **计量口径** | 全文统一以 `env frames` 计量 | `1 agent step = 4 env frames = 1 gradient update`；训练用 episodic life（失命即 `done`），评估用完整 3 条命回合。 | 
| **统计标准** | 每组固定 **3 个随机种子** `{0, 1, 2}`，报告 **IQM + 95% Bootstrap CI** | 显著性定义为 **95% CI 不跨 0** 或 **$P(X > Y) \ge 0.95$**；短预算（10M）下若差异不显著，如实报告效应量与置信区间。 | 

---

## 二、 研究问题与可证伪假设

| 编号 | 研究问题 (RQ) | 可证伪假设 | 对照实验组 | 主判定指标 | 
| ----- | ----- | ----- | ----- | ----- | 
| **RQ1** | Double 更新能否抑制 Q 值过估计并改善得分？ | 固定 held-out 集上 Double 的 $Q_{\text{bias}}$ 显著小于 Vanilla，且 IQM 得分正向提升 | `Exp-1` vs `Exp-2` | $Q_{\text{bias}}$、IQM raw score | 
| **RQ2** | Dueling 结构能否提升样本效率与得分？ | 双流价值+优势分解在 10M 预算下优于单流网络 | `Exp-1` vs `Exp-3` | Steps-to-Threshold、IQM | 
| **RQ3** | Double 与 Dueling 是否存在协同效应？ | $2 \times 2$ 交互项 $\Delta_{\text{int}} = (\text{Exp-4} - \text{Exp-3}) - (\text{Exp-2} - \text{Exp-1})$ 显著大于 0 | `Exp-1~4` 全因子 | 交互项 $\Delta_{\text{int}}$ + 95% CI | 
| **RQ4** | PER 的收益来自非均匀采样还是 IS 偏差修正？ | 完整 PER（$\alpha=0.6, \beta$ 退火）优于关闭 IS 修正（$\alpha=0.6, \beta=0$）与均匀采样 | `Abl-1a / 1b / 1c` | IQM、后期学习曲线斜率 | 
| **RQ5** | 帧最大池化（Max-Pooling）对 *Space Invaders* 是否关键？ | 关闭 Max-Pooling（丢弃奇数帧闪烁子弹）导致得分显著下降 | `Abl-2a` vs `Exp-4` | IQM 差值 + 95% CI | 

---

## 三、 统一环境与超参数基线（控制变量）

### 3.1 环境封装锁定规范

* **基础环境**：`gymnasium.make("ALE/SpaceInvaders-v5", frameskip=1, repeat_action_probability=0.0, full_action_space=False)`（Minimal 6 动作）。

* **预处理流水线**：`AtariPreprocessing(frame_skip=4, screen_size=84, grayscale_obs=True, scale_obs=True)`（完成 4 帧跳帧与最近 2 帧像素最大值池化） + `FrameStackObservation(num_stack=4)`，输入维度 `(4, 84, 84)`。

* **开局与训练封装**：开启 1\~30 步随机 `No-op starts`；显式关闭 Sticky Actions（`repeat_action_probability=0.0`）；训练期启用 `EpisodicLifeEnv`（失命清空 frame stack）与 `ClipRewardEnv`（裁剪至 $\{-1, 0, +1\}$），评估期二者全部关闭以记录真实原始得分（`raw score`）。

### 3.2 超参数配置表（适配 10M 轻量预算）

| 类别 | 参数名称 | 锁定值 | 备注说明 | 
| ----- | ----- | ----- | ----- | 
| **网络结构** | 卷积主干 + 全连接头 | `Conv(32,8×8,s4) → Conv(64,4×4,s2) → Conv(64,3×3,s1) → FC(512)`；单流 `FC(512→6)`；双流 $V(1)+A(6)$ 均值聚合 | $Q(s,a) = V(s) + [A(s,a) - \frac{1}{6}\sum_{a'} A(s,a')]$ | 
| **优化设置** | Loss & Optimizer | `Huber Loss (δ=1.0)`；`Adam(lr=1e-4, eps=1.5e-4)`，梯度裁剪 `10.0` | 折扣因子 $\gamma = 0.99$ | 
| **更新频率** | Batch & Target 同步 | `Batch Size = 32`；每 `1 agent step`（4 `env frames`）更新 1 次；每 `10,000` 次梯度更新硬同步 Target Net | 10M frames 共执行 `2.5M` 次梯度更新 | 
| **回放缓冲区** | 容量与预热 | 容量 `250,000` transitions (`uint8`，约占 $7\text{ GB}$ RAM)；`learning_starts = 25,000` `agent steps`（`100,000` `env frames`） | 若内存 $\ge 32\text{ GB}$ 可锁定 `500,000` | 
| **探索策略** | 训练与评估 $\epsilon$ | 训练：`1.0 → 0.01` 线性退火（覆盖前 `500k agent steps = 2M env frames`），之后恒定 `0.01`；评估：`ε_eval = 0.05` | 适配 10M 预算加快前期探索收敛 | 
| **PER 参数** | Proportional PER | $p_i = |\delta_i| + 10^{-2}$，$\alpha = 0.6$，$\beta: 0.4 \to 1.0$ 线性退火至训练结束 | 使用 Sum-Tree 实现 | 

---

## 四、 精简实验矩阵与算力安排（共 7 组，21 次训练）

所有实验均运行 **10M `env frames` × 3 seeds `{0, 1, 2}`**，预先指定 `Exp-4 (D3QN)` 为消融实验标准基座：

| 实验编号 | 模型 / 变体名称 | 网络头 | 目标算子 | 经验回放与预处理设定 | 验证目标 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Exp-1** | **Vanilla DQN（基线）** | 单流 | Max | Uniform + Max-Pooling 开 | 建立基线与过估计参照 | 
| **Exp-2** | **Double DQN** | 单流 | Double | Uniform + Max-Pooling 开 | 验证 Double 抑偏效果（RQ1） | 
| **Exp-3** | **Dueling DQN** | 双流 | Max | Uniform + Max-Pooling 开 | 验证 Dueling 结构增益（RQ2） | 
| **Exp-4** | **D3QN（组合基座）** | 双流 | Double | Uniform + Max-Pooling 开 | 验证协同交互项 $\Delta_{\text{int}}$（RQ3） | 
| **Abl-1b** | **D3QN + PER** | 双流 | Double | Proportional PER（$\alpha=0.6, \beta: 0.4\to 1.0$） | 验证标准 PER 净增益（RQ4） | 
| **Abl-1c** | **D3QN + PER (w/o IS)** | 双流 | Double | 有偏 PER（$\alpha=0.6, \beta=0$，关闭 IS 权重） | 验证 IS 偏差修正必要性（RQ4） | 
| **Abl-2a** | **D3QN (w/o MaxPool)** | 双流 | Double | Uniform + **关闭 Max-Pooling**（仅取跳帧最后 1 帧） | 验证子弹闪烁感知丢失影响（RQ5） | 

> 注：`Abl-1a`（D3QN 均匀采样对照）直接复用 `Exp-4` 结果（通过配置切 $\alpha=0$ 实现，无需重复训练）。

---

## 五、 标准化评估、轻量指标与四步执行计划

### 5.1 评估协议与轻量零成本指标

* **评估频率**：每 `250,000` `env frames`（10M 共 40 个评估点）在独立环境中评估 **10 个完整回合**（3 条命），记录平均 `raw score`。

* **核心量化指标**（全部直接由 `env.step()` 返回值与模型前向推理计算，无需任何额外图像识别）：

  1. **Final IQM Score（主指标）**：最后 50 个评估回合 `raw score` 的跨 seed 四分位距均值 + 95% Bootstrap CI。

  2. **Steps-to-Threshold（样本效率指标）**：首次连续 3 个评估点超过 `350` / `500` 分所需的 `env frames`。

  3. **Held-out $Q_{\text{bias}}$（机理指标）**：在训练前冻结的 1,000 个随机 `(s, a)` 状态对上，计算 $Q_{\text{pred}} - Q_{\text{ref}}$，直接检验过估计抑制效果。

  4. **基础行为指标（直接从 `step()` 统计）**：单条命平均得分、平均存活步数（`agent steps`）、动作选择频率分布（`NOOP` / 移动 / 射击占比）。

### 5.2 精简四步执行路线（总计约 4\~5 天）

1. **Day 1（冒烟自检与基准）**：运行 100 回合随机策略测得 `Random` 基准分；运行 `Exp-1` 1 seed / `1M` frames 冒烟测试，核验单次跳帧、帧栈清空与吞吐 FPS。

2. **Day 2\~3（架构演进 `Exp-1 ~ Exp-4`）**：运行 4 组架构对比实验（各 3 seeds，10M frames），生成图 1（学习曲线）与图 3（$Q_{\text{bias}}$ 曲线）。

3. **Day 3\~4（核心消融 `Abl-1b, 1c, 2a`）**：基于 D3QN 运行 3 组消融实验（各 3 seeds，10M frames），生成图 2（消融曲线）。

4. **Day 5（统计汇总与报告撰写）**：运行 `rliable` 统计脚本计算 IQM 与交互项置信区间，录制 `Exp-1` 与最优模型的对比对战 GIF，完成结题分析报告。
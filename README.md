# Atari Space Invaders 强化学习实验

本项目使用 Gymnasium、ALE 和 PyTorch 训练 Space Invaders 智能体，提供 DQN、Double DQN、Dueling DQN、D3QN 以及优先经验回放和最大池化消融实验。实验设计和指标定义分别见 [实验方案](docs/dqn_atari_space_invaders.md) 和 [实验记录表](docs/code_artifact%20.md)。

## 项目结构

- `run_experiments.py` 批量运行实验组和随机种子。
- `train_dqn.py` 运行单次训练、恢复训练或评估模型。
- `random_baseline.py` 测量随机策略的完整回合得分。
- `summarize_experiments.py` 汇总评估日志，生成统计结果和曲线。
- `scripts/record_gameplay.py` 录制模型的游戏过程。
- `scripts/` 中的其他模块负责环境、网络、经验回放、训练更新、评估、Q-bias、指标和检查点。
- `tests/` 包含现有单元测试。

## 配置环境

在项目根目录创建并激活虚拟环境，安装 CUDA 版 PyTorch 和其他依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.2.2+cu121' --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

PyTorch 安装包包含 CUDA 12.1 运行时。验证 PyTorch 是否识别 GPU。

```bash
python -c 'import torch; print("PyTorch", torch.__version__, "CUDA 可用", torch.cuda.is_available()); print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "无")'
```

训练命令使用 `--device cuda` 时要求 GPU 可用。默认的 `--device auto` 在 CUDA 可用时选择 GPU，否则使用 CPU。

## 实验流程

正式实验前检查 Git 状态，提交实验代码并保持工作区干净。训练配置会记录提交号、工作区状态和依赖版本。修改环境封装或实验超参数后，使用新的输出目录重新运行受影响的实验。

```bash
git status --short
python random_baseline.py --episodes 100
python run_experiments.py --device cuda
python summarize_experiments.py runs/experiments
```

随机策略结果保存在 `runs/experiments/random.json`。批量运行器默认依次运行以下七组，每组使用种子 `0、1、2`。

| 实验组 | 配置 |
| --- | --- |
| Exp-1 | Vanilla DQN，均匀回放 |
| Exp-2 | Double DQN，均匀回放 |
| Exp-3 | Dueling DQN，均匀回放 |
| Exp-4 | Double + Dueling DQN，均匀回放 |
| Abl-1b | Exp-4 加优先经验回放和重要性采样修正 |
| Abl-1c | Exp-4 加优先经验回放，关闭重要性采样修正 |
| Abl-2a | Exp-4 关闭帧最大池化 |

Exp-4 同时作为优先回放消融的均匀采样对照。每次训练默认运行 1000 万个智能体步，对应约 4000 万环境帧。每次动作重复 4 帧，训练环境有 8 路并行实例，回放容量为 50 万条 transition，预热 2.5 万步，批量大小为 32。每 200000 个智能体步（80 万环境帧）进行一次评估，每次评估 10 个完整回合。向量步长可能使评估点向后取整，最多偏移 7 个智能体步。每次训练约有 50 个评估点。Q-bias 使用 1000 个固定状态计算，较耗时，默认每 100 万个智能体步测量一次（`--q-bias-interval`）。优先回放的 β 从 0.4 线性退火到训练结束时的 1.0。

回放缓冲区以 `uint8` 存储单帧并重建帧栈，50 万条容量的图像数据约占 3.5 GB 内存。具体运行时间取决于采样、梯度更新、评估和硬件负载。

### 冒烟检查

以下命令运行短训练、评估和 Q-bias 检查。输出保存在独立目录，短训练结果不满足正式汇总要求。

```bash
python run_experiments.py \
  --output-dir runs/check \
  --experiments Exp-1 Abl-2a \
  --seeds 0 --num-envs 2 \
  --total-steps 20 --eval-interval 20 --eval-episodes 1 \
  --replay-capacity 32 --learning-starts 2 --batch-size 2 \
  --held-out-count 2 --held-out-horizon 10 --device cuda

python -m unittest discover -s tests -q
```

实验方案中的 100 万环境帧冒烟训练可用以下命令运行。

```bash
python run_experiments.py --output-dir runs/smoke --experiments Exp-1 \
  --seeds 0 --total-steps 250000 --device cuda
```

### 运行指定实验

可以选择实验组、种子、预算和并行环境数。

```bash
python run_experiments.py --experiments Exp-1 Exp-4 --seeds 0 1 2 \
  --total-steps 10000000 --num-envs 8 --device cuda
```

`--total-steps`、`--eval-interval` 和 `--learning-starts` 以智能体步计量。批量运行器会跳过已完成的运行，并从已有 `latest.pt` 恢复未完成的运行。恢复时模型和优化器状态会加载，回放缓冲区及环境状态会重新建立，因此训练轨迹可能与不中断运行不同。继续原实验时应保持其预算和配置一致。

## 单次训练和评估

`train_dqn.py` 可直接运行单组训练。它的默认参数与批量实验方案不同，批量对照实验使用 `run_experiments.py`。

```bash
python train_dqn.py --algorithm dqn --device cuda \
  --output-dir runs/spaceinvaders_dqn

python train_dqn.py --resume runs/spaceinvaders_dqn/latest.pt \
  --eval-only --eval-episodes 5 --device cuda
```

单次训练可通过 `--algorithm` 选择 `dqn`、`double-dqn`、`dueling-dqn` 或 `d3qn`，通过 `--replay-sampling prioritized` 启用优先经验回放。`--total-steps` 是目标全局步数，继续训练时设置为大于检查点中已完成的步数。恢复和单独评估其他算法时，传入与检查点一致的 `--algorithm`，并保持评估种子及回合数与已有最佳检查点一致。

```bash
python train_dqn.py --algorithm double-dqn --seed 42 --device cuda \
  --output-dir runs/double_dqn --total-steps 2000000

python train_dqn.py --algorithm double-dqn --seed 42 --device cuda \
  --output-dir runs/double_dqn --total-steps 3000000 \
  --resume runs/double_dqn/latest.pt
```

## 结果与指标

每次批量运行的结果保存在 `runs/experiments/<实验组>/seed_<种子>/`。

- `config.json` 保存参数、软件环境和 Git 信息。
- `metrics.csv` 保存训练和评估记录。
- `eval_metrics.jsonl` 保存每次评估的原始得分、动作统计、耗时、Q-bias 和平均绝对 TD-error。
- `latest.pt` 保存最近的训练检查点，`best.pt` 保存评估平均得分最高的检查点。

汇总脚本在 `runs/experiments/` 生成 `summary.json`、`report.md`、`learning_curves.png`、`ablation_curves.png` 和 `q_bias_curves.png`。每组需要三个种子，每个种子的最后五个评估点合计 50 个回合。汇总包含 IQM 和 95% bootstrap 区间、得分阈值、组间差异、因子交互、Q-bias、动作分布和行为指标。阈值记录首次连续三个评估点超过 350 或 500 分时的环境帧数。

Q-bias 使用训练前按固定随机种子采集的状态，默认每 100 万个智能体步测量一次。参考回报从固定首动作开始，随后按评估策略累计裁剪奖励，失命或回合结束时停止，达到 `--held-out-horizon` 时使用网络估计补尾。该估计包含蒙特卡洛噪声和截断误差。评估中的 `max_wave` 是根据画面估算的波次。

## 录制游戏

使用模型检查点录制完整回合，输出为 MP4。以下示例使用 Exp-1 的种子 0。

```bash
python -m scripts.record_gameplay \
  --checkpoint runs/experiments/Exp-1/seed_0/best.pt \
  --output runs/experiments/exp1_gameplay.mp4 --device cuda
```

将检查点路径替换为选定的实验组和种子，即可录制其他模型。录像保存底层 Atari 原始画面，帧率为 60 FPS。

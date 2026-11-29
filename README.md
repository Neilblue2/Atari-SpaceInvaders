# Space Invaders DQN

This project trains a convolutional DQN agent to play Atari Space Invaders with
Gymnasium and ALE. It uses 84x84 grayscale observations, four-frame stacking,
experience replay, a target network, clipped rewards, and epsilon-greedy
exploration. CUDA is selected automatically when available.

## Project structure

The training entry point stays at the project root; reusable components and
the video-recording entry point are grouped under `scripts/`:

- `train_dqn.py` parses options and coordinates training/resume.
- `scripts/record_gameplay.py` records a complete greedy-policy game.
- `scripts/model.py` defines the Q-network.
- `scripts/environment.py` builds the Atari environment and captures raw
  frames for video.
- `scripts/replay.py` implements uniform replay and SumTree prioritized
  replay.
- `scripts/learning.py` contains action selection and DQN update logic.
- `scripts/evaluation.py` runs deterministic-seed evaluations.
- `scripts/metrics.py` tracks estimated waves and writes evaluation data.
- `scripts/checkpoints.py` manages latest, archived, and best checkpoints.
- `tests/` contains focused unit tests for these components.

## Environment setup

The existing machine environment is named `rl_basics` (with one `a` in
`basics`). From the project directory:

```powershell
conda activate rl_basics
python -m pip install -r requirements.txt
```

## Train

```powershell
python train_dqn.py
```

The default run is 1,000,000 agent steps. Each step repeats the selected action
for four emulator frames. Atari training can take many hours; a strong policy
may require several million agent steps. Increase the budget, for example:

```powershell
python train_dqn.py --total-steps 5000000
```

Training metrics are appended to `runs/spaceinvaders_dqn/metrics.csv`, and
`runs/spaceinvaders_dqn/latest.pt` is periodically overwritten (every 100,000
steps by default, configurable with `--checkpoint-interval`, and again when
training finishes). Independently, a separate full checkpoint is archived every
5,000,000 steps as `checkpoint_<step>.pt`, for example
`checkpoint_5000000.pt`. To continue from a checkpoint, run:

The `fps` metric reports steps per second for the current training session, so
resuming from a checkpoint does not inflate it using the already completed
global steps.

```powershell
python train_dqn.py --resume runs/spaceinvaders_dqn/latest.pt
```

Uniform replay is the default. To use proportional prioritized replay, pass
`--replay-sampling prioritized`. Priorities are stored in a SumTree and are
proportional to `(abs(TD error) + 1e-6) ** alpha`; importance-sampling weights
use `--priority-alpha` (default `0.6`). Beta starts at `0.4` and anneals to
`1.0` over the first 5,000,000 global steps by default, then remains at `1.0`
regardless of the total training budget. Configure the schedule with
`--priority-beta-start` and `--priority-beta-anneal-steps`.
For a fair comparison, keep the other training arguments and seed the same,
and use separate output directories:

```powershell
python train_dqn.py --algorithm double-dqn --seed 42 --replay-sampling uniform --output-dir runs/spaceinvaders_uniform
python train_dqn.py --algorithm double-dqn --seed 42 --replay-sampling prioritized --output-dir runs/spaceinvaders_prioritized
```

The model and optimizer are restored on resume; the replay buffer is
intentionally rebuilt from new experience. `--total-steps` is the target
global step, so set it higher than the checkpoint's saved step when continuing.
`latest.pt` is the most recently saved training state. `best.pt` is updated
only when the greedy evaluation mean score improves. Evaluations use the same
seed set throughout a run, and the checkpoint records its evaluation score,
seed, and episode count. On resume, the loaded checkpoint is evaluated first
so it can establish or improve `best.pt`; use the same evaluation episode count
and seed when continuing in an output directory that already has `best.pt`.
To evaluate a saved checkpoint without further training:

```powershell
python train_dqn.py --resume runs/spaceinvaders_dqn/latest.pt --eval-only --eval-episodes 10
```

To train a separate Double DQN run with the same seed and training budget:

```powershell
python train_dqn.py --algorithm double-dqn --total-steps 5000000 --seed 42 --replay-capacity 100000 --batch-size 32 --learning-starts 5000 --train-frequency 4 --target-update-frequency 10000 --epsilon-anneal-steps 5000000 --eval-interval 250000 --eval-episodes 5 --checkpoint-interval 250000 --output-dir runs/spaceinvaders_double_dqn
```

Its checkpoint and metrics are kept under `runs/spaceinvaders_double_dqn/`,
separate from the original DQN run.

To record one complete game of the greedy policy:

```powershell
python -m scripts.record_gameplay
```

Recording continues until the game ends and the player's lives are exhausted.
The recorder saves every underlying Atari frame at 60 fps (rather than
repeating the policy's frame-skipped observation), making fast enemy shots
easier to see. The MP4 is saved to `runs/spaceinvaders_dqn/gameplay.mp4` by
default. Use `--output path\to\video.mp4` to choose another location.
To record a selected best checkpoint, pass it explicitly, for example:

```powershell
python -m scripts.record_gameplay --checkpoint runs/spaceinvaders_double_dqn/best.pt --output runs/spaceinvaders_double_dqn/best_gameplay.mp4
```

Useful options include `--device cpu`, `--seed 123`, `--eval-interval 50000`,
and `--output-dir runs/experiment_1`. Set `--eval-interval 0` to disable
periodic evaluation.

Evaluation reports `max_wave`, where wave 1 is the initial alien formation.
The evaluator detects a sustained near-empty playfield followed by a new
formation; it ignores terminal frames and life-loss transitions. This is a
visual estimate because ALE does not expose a Space Invaders wave counter.
New evaluation rows in `metrics.csv` include `max_wave`; older rows are kept
with that field blank.

## 实验方案运行入口

在 `rl_basics` 环境运行以下命令。正式实验应先提交代码并确保 Git 工作区干净，训练日志会记录提交号和工作区状态。

```powershell
conda activate rl_basics
python -m pip install -r requirements.txt
python random_baseline.py
python run_experiments.py
python summarize_experiments.py runs/experiments
```

`run_experiments.py` 默认执行七组、每组三个种子，每组 250 万 agent transitions，按每 transition 4 个 ALE 帧计为 1000 万 env frames。批量实验默认每个向量步并行推进 8 个 transitions，并执行 8 次梯度更新。评估间隔设为 62500 transitions，向量步长为 8，因此评估点最多向后取整 7 transitions。每次评估 10 局，并使用 1000 个固定 held-out 状态计算 Q-bias。结果保存在 `runs/experiments/<实验名>/seed_<种子>/`，统计结果和曲线保存在 `runs/experiments/`。回放只保存每次观测的最新 uint8 灰度帧，250000 容量约需 1.8 GB 图像内存。

批量运行器会跳过已完成组，并从最近保存的 `latest.pt` 继续未完成组。继续训练会重建回放缓存和环境状态，训练轨迹不会与不中断的单次运行严格一致。恢复时需保持该组原有预算和参数不变。单次训练命令默认使用 1 路环境，可通过 `--num-envs 8` 改为 8 路。

例如可用缩短预算检查环境与训练链路，短预算的日志不满足最终 50 局统计要求。

```powershell
python run_experiments.py --output-dir runs/check --experiments Exp-1 Abl-2a --seeds 0 --num-envs 2 --total-steps 20 --eval-interval 20 --eval-episodes 1 --replay-capacity 32 --learning-starts 2 --batch-size 2 --held-out-count 2 --held-out-horizon 10
python -m unittest discover -s tests -q
```

Q-bias 的固定数据由种子 202600 的随机策略在训练前收集，固定首动作后使用评估时的 ε=0.05 策略继续，累计裁剪奖励的折扣回报，失命或游戏终止时结束。超过 `--held-out-horizon` 时使用当前网络的 ε-greedy 期望 Q 值补尾。此参考值包含蒙特卡洛噪声与截断估计误差，评估会增加大量时间。吞吐量及完成时间取决于本机配置。单次训练命令可通过 `--num-envs` 配置并行环境数。

结果文件包含各动作的频率数组，动作顺序按 ALE 的 minimal action set。IQM 使用 rliable，差值与交互项区间按训练种子重采样。`eval_metrics.jsonl` 记录 raw score、帧数、耗时、Q-bias 与末期平均绝对 TD-error。较早章节中对默认训练参数与评估 ε 的说明适用于旧的单次训练命令，运行方案矩阵时以上述入口参数为准。

# Space Invaders DQN

This project trains a convolutional DQN agent to play Atari Space Invaders with
Gymnasium and ALE. It uses 84x84 grayscale observations, four-frame stacking,
experience replay, a target network, clipped rewards, and epsilon-greedy
exploration. CUDA is selected automatically when available.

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
python record_gameplay.py
```

Recording continues until the game ends and the player's lives are exhausted.
The recorder saves every underlying Atari frame at 60 fps (rather than
repeating the policy's frame-skipped observation), making fast enemy shots
easier to see. The MP4 is saved to `runs/spaceinvaders_dqn/gameplay.mp4` by
default. Use `--output path\to\video.mp4` to choose another location.
To record a selected best checkpoint, pass it explicitly, for example:

```powershell
python record_gameplay.py --checkpoint runs/spaceinvaders_double_dqn/best.pt --output runs/spaceinvaders_double_dqn/best_gameplay.mp4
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

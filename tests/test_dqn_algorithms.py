import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts.checkpoints import (
    save_periodic_checkpoints,
    update_best_checkpoint,
)
from scripts.learning import (
    bootstrap_q_values,
    optimize,
    priority_beta_at,
)
from scripts.metrics import EvaluationResult
from scripts.model import QNetwork
from scripts.replay import FrameReplayBuffer
from train_dqn import parse_args


class FixedQNetwork(nn.Module):
    def __init__(self, values: list[float]) -> None:
        super().__init__()
        self.register_buffer("values", torch.tensor(values))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.values.expand(observations.shape[0], -1)


class TrainableQNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.values = nn.Parameter(torch.zeros(2))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.values.expand(observations.shape[0], -1)


class DoubleDQNTests(unittest.TestCase):
    def test_latest_checkpoint_interval_keeps_its_default(self) -> None:
        with patch("sys.argv", ["train_dqn.py"]):
            args = parse_args()

        self.assertEqual(args.checkpoint_interval, 100_000)
        self.assertEqual(args.replay_sampling, "uniform")
        self.assertEqual(args.priority_beta_anneal_steps, 5_000_000)

    def test_priority_beta_reaches_one_after_fixed_anneal_steps(self) -> None:
        self.assertEqual(priority_beta_at(0, beta_start=0.4, anneal_steps=5_000_000), 0.4)
        self.assertAlmostEqual(
            priority_beta_at(2_500_000, beta_start=0.4, anneal_steps=5_000_000),
            0.7,
        )
        self.assertEqual(
            priority_beta_at(5_000_000, beta_start=0.4, anneal_steps=5_000_000),
            1.0,
        )
        self.assertEqual(
            priority_beta_at(30_000_000, beta_start=0.4, anneal_steps=5_000_000),
            1.0,
        )

    def test_prioritized_replay_options_are_configurable(self) -> None:
        with patch(
            "sys.argv",
            [
                "train_dqn.py",
                "--replay-sampling",
                "prioritized",
                "--priority-alpha",
                "0.7",
                "--priority-beta-start",
                "0.5",
                "--priority-beta-anneal-steps",
                "7000000",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.replay_sampling, "prioritized")
        self.assertEqual(args.priority_alpha, 0.7)
        self.assertEqual(args.priority_beta_start, 0.5)
        self.assertEqual(args.priority_beta_anneal_steps, 7_000_000)

    def test_prioritized_optimizer_updates_sumtree_priorities(self) -> None:
        replay = FrameReplayBuffer(capacity=4, seed=0, prioritized=True)
        observation = np.zeros((4, 84, 84), dtype=np.uint8)
        replay.start(observation)
        replay.add(0, 3.0, True, observation)
        replay.start_episode(observation)
        replay.add(1, 3.0, True, observation)
        online = TrainableQNetwork()
        target = TrainableQNetwork()
        optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)

        loss = optimize(
            online,
            target,
            optimizer,
            replay,
            batch_size=2,
            gamma=0.99,
            device=torch.device("cpu"),
            replay_sampling="prioritized",
            priority_beta=0.4,
        )

        self.assertTrue(np.isfinite(loss))
        np.testing.assert_allclose(replay.priorities[:2], [3.000001, 3.000001])

    def test_uniform_optimizer_keeps_mean_loss_path(self) -> None:
        replay = FrameReplayBuffer(capacity=4, seed=0)
        observation = np.zeros((4, 84, 84), dtype=np.uint8)
        replay.start(observation)
        replay.add(0, 0.0, True, observation)
        replay.start_episode(observation)
        replay.add(1, 0.0, True, observation)
        online = TrainableQNetwork()
        target = TrainableQNetwork()
        optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)

        loss = optimize(
            online,
            target,
            optimizer,
            replay,
            batch_size=2,
            gamma=0.99,
            device=torch.device("cpu"),
        )

        self.assertTrue(np.isfinite(loss))

    @patch("scripts.checkpoints.save_checkpoint")
    def test_five_million_step_archive_does_not_replace_latest_schedule(
        self, save_checkpoint_mock
    ) -> None:
        online = QNetwork(action_count=2)
        target = QNetwork(action_count=2)
        optimizer = torch.optim.Adam(online.parameters())
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            save_periodic_checkpoints(
                output_dir,
                online,
                target,
                optimizer,
                5_000_000,
                2,
                "double-dqn",
                250_000,
            )

        paths = [call.args[0].name for call in save_checkpoint_mock.call_args_list]
        self.assertEqual(paths, ["latest.pt", "checkpoint_5000000.pt"])

        save_checkpoint_mock.reset_mock()
        with tempfile.TemporaryDirectory() as temp_dir:
            save_periodic_checkpoints(
                Path(temp_dir),
                online,
                target,
                optimizer,
                5_250_000,
                2,
                "double-dqn",
                250_000,
            )

        self.assertEqual(
            [call.args[0].name for call in save_checkpoint_mock.call_args_list],
            ["latest.pt"],
        )

    def test_double_dqn_selects_with_online_and_evaluates_with_target(self) -> None:
        online = FixedQNetwork([3.0, 2.0, 1.0])
        target = FixedQNetwork([10.0, 20.0, 30.0])
        next_states = torch.zeros((2, 1))

        standard_values = bootstrap_q_values(online, target, next_states, False)
        double_values = bootstrap_q_values(online, target, next_states, True)

        torch.testing.assert_close(standard_values, torch.tensor([30.0, 30.0]))
        torch.testing.assert_close(double_values, torch.tensor([10.0, 10.0]))

    def test_best_checkpoint_keeps_highest_fixed_seed_evaluation(self) -> None:
        online = QNetwork(action_count=2)
        target = QNetwork(action_count=2)
        optimizer = torch.optim.Adam(online.parameters())
        results = [
            EvaluationResult(score=100.0, length=20, max_wave=1),
            EvaluationResult(score=200.0, length=30, max_wave=2),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "best.pt"
            improved, best_return = update_best_checkpoint(
                path, online, target, optimizer, 100, 2, "double-dqn", results, 123
            )
            self.assertTrue(improved)
            self.assertEqual(best_return, 150.0)

            improved, best_return = update_best_checkpoint(
                path,
                online,
                target,
                optimizer,
                200,
                2,
                "double-dqn",
                [
                    EvaluationResult(score=100.0, length=20, max_wave=1),
                    EvaluationResult(score=180.0, length=30, max_wave=1),
                ],
                123,
            )
            self.assertFalse(improved)
            self.assertEqual(best_return, 150.0)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["step"], 100)
            self.assertEqual(checkpoint["evaluation"]["episodes"], 2)


if __name__ == "__main__":
    unittest.main()

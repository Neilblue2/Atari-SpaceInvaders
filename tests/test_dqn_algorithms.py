import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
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


def observation(value: int) -> np.ndarray:
    return np.full((4, 84, 84), value, dtype=np.uint8)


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


class RewardTransformTests(unittest.TestCase):
    class _FakeALE:
        def lives(self) -> int:
            return 3

        def getRAM(self) -> np.ndarray:
            return np.zeros(128, dtype=np.uint8)

    class ConstantRewardEnv(gym.Env):
        def __init__(self, reward: float, terminated: bool = False) -> None:
            self.reward = reward
            self.terminated = terminated
            self.ale = RewardTransformTests._FakeALE()
            self.observation_space = gym.spaces.Box(
                0, 255, (4, 84, 84), dtype=np.uint8
            )
            self.action_space = gym.spaces.Discrete(1)

        def reset(self, **kwargs):
            return np.zeros((4, 84, 84), dtype=np.uint8), {}

        def step(self, action):
            return (
                np.zeros((4, 84, 84), dtype=np.uint8),
                self.reward,
                self.terminated,
                False,
                {},
            )

        def close(self):
            pass

    def _transform(self, reward: float, clip: float | None) -> tuple[float, float]:
        from scripts.environment import RewardTransform

        env = RewardTransform(
            self.ConstantRewardEnv(reward),
            reward_mode="magnitude",
            reward_scale=10.0,
            reward_clip=clip,
        )
        env.reset()
        _, train_reward, _, _, info = env.step(0)
        return train_reward, info["raw_reward"]

    def test_magnitude_clips_before_scaling(self) -> None:
        train_reward, raw_reward = self._transform(300.0, clip=30.0)
        self.assertAlmostEqual(train_reward, 3.0)
        self.assertAlmostEqual(raw_reward, 300.0)

    def test_magnitude_without_clip_keeps_outliers(self) -> None:
        train_reward, raw_reward = self._transform(300.0, clip=None)
        self.assertAlmostEqual(train_reward, 30.0)
        self.assertAlmostEqual(raw_reward, 300.0)

    def _survival_reward(self, terminated: bool) -> float:
        from scripts.environment import RewardTransform

        env = RewardTransform(
            self.ConstantRewardEnv(0.0, terminated=terminated),
            reward_mode="sign",
            survival_bonus=0.02,
        )
        env.reset()
        _, train_reward, _, _, _ = env.step(0)
        return train_reward

    def test_survival_bonus_added_on_nonterminal_step(self) -> None:
        self.assertAlmostEqual(self._survival_reward(terminated=False), 0.02)

    def test_survival_bonus_skipped_on_terminal_step(self) -> None:
        self.assertAlmostEqual(self._survival_reward(terminated=True), 0.0)

    def test_wave_clear_potential_bonus_only_on_clear(self) -> None:
        from scripts.environment import WaveClearPotential

        potential = WaveClearPotential(weight=1.0, gamma=0.99)
        potential.reset(36)
        # Individual kills do not advance the potential.
        self.assertAlmostEqual(potential.step(35), 0.0)
        self.assertAlmostEqual(potential.step(0), 0.0)
        # Clearing the wave restores the invader count and emits ~weight.
        self.assertAlmostEqual(potential.step(36), 0.99, places=6)
        # In the next wave the potential drifts by -(1 - gamma) * phi.
        self.assertAlmostEqual(potential.step(35), -0.01, places=6)

    def test_wave_boundary_through_episodic_life(self):
        from scripts.environment import EpisodicLife, RewardTransform

        for lives, game_over, timeout, expected in (
            (2, False, False, -1.0),  # life loss
            (0, True, False, -1.0),   # game over
            (0, True, True, -1.0),    # termination takes precedence
            (3, False, True, 0.98),   # timeout on another wave clear
        ):
            with self.subTest(lives=lives, game_over=game_over, timeout=timeout):
                base = self.ConstantRewardEnv(0)
                env = RewardTransform(EpisodicLife(base), shaping="wave", shaping_weight=1)
                ram = np.zeros(128, dtype=np.uint8)
                with patch.object(base.ale, "getRAM", return_value=ram):
                    env.reset()
                    ram[17] = 36
                    self.assertAlmostEqual(env.step(0)[1], 0.99)
                    ram[17] = 0
                    self.assertAlmostEqual(env.step(0)[1], -0.01)
                    ram[17] = 36
                    obs = observation(0)
                    with patch.object(base.ale, "lives", return_value=lives), patch.object(
                        base, "step", return_value=(obs, 0, game_over, timeout, {})
                    ):
                        _, reward, terminated, truncated, _ = env.step(0)
                    self.assertEqual(terminated, lives < 3)
                    self.assertEqual(truncated, timeout)
                    self.assertAlmostEqual(reward, expected)
                    self.assertEqual(env.potential.phi, 0 if terminated else 2)

    def test_death_penalty_applied_on_life_loss(self) -> None:
        from scripts.environment import RewardTransform

        class FakeALE:
            def __init__(self) -> None:
                self._lives = 3

            def lives(self) -> int:
                return self._lives

            def getRAM(self) -> np.ndarray:
                return np.zeros(128, dtype=np.uint8)

        class LiveEnv(gym.Env):
            def __init__(self) -> None:
                self.ale = FakeALE()
                self.observation_space = gym.spaces.Box(
                    0, 255, (4, 84, 84), dtype=np.uint8
                )
                self.action_space = gym.spaces.Discrete(1)

            def reset(self, **kwargs):
                return np.zeros((4, 84, 84), dtype=np.uint8), {}

            def step(self, action):
                return (
                    np.zeros((4, 84, 84), dtype=np.uint8),
                    0.0,
                    False,
                    False,
                    {},
                )

            def close(self):
                pass

        env = RewardTransform(LiveEnv(), reward_mode="sign", death_penalty=1.0)
        env.reset()
        # Normal step with no life loss: no penalty.
        _, reward, _, _, _ = env.step(0)
        self.assertAlmostEqual(reward, 0.0)
        # Lose a life: the penalty is subtracted once.
        env.unwrapped.ale._lives = 2
        _, reward, _, _, _ = env.step(0)
        self.assertAlmostEqual(reward, -1.0)
        # Same life count afterwards: no further penalty.
        _, reward, _, _, _ = env.step(0)
        self.assertAlmostEqual(reward, 0.0)


class NStepTests(unittest.TestCase):
    def test_nstep_returns_discount_and_flush_at_terminal(self) -> None:
        from collections import deque

        from train_dqn import _add_nstep_transitions

        gamma = 0.99
        replay = FrameReplayBuffer(capacity=16, seed=0, num_envs=1, n_step=3)
        replay.start(observation(0))
        queues = [deque()]
        actions = np.zeros(1, dtype=np.int64)
        next_observations = np.zeros((1, 4, 84, 84), dtype=np.uint8)

        def step(value: int, reward: float, done: bool) -> None:
            next_observations[0] = observation(value)
            _add_nstep_transitions(
                replay,
                queues,
                actions,
                np.asarray([reward], dtype=np.float64),
                np.asarray([done], dtype=np.bool_),
                next_observations,
                gamma,
            )

        step(1, 1.0, False)
        step(2, 1.0, False)
        self.assertEqual(replay.size, 0)
        step(3, 1.0, False)
        self.assertEqual(replay.size, 1)
        self.assertAlmostEqual(
            float(replay.rewards[0]), 1 + gamma + gamma**2, places=4
        )
        self.assertEqual(int(replay.transition_frame_ids[0]), 0)
        self.assertEqual(int(replay.transition_next_frame_ids[0]), 3)
        self.assertFalse(bool(replay.dones[0]))

        step(4, 1.0, False)
        self.assertEqual(replay.size, 2)
        self.assertEqual(int(replay.transition_frame_ids[1]), 1)
        self.assertEqual(int(replay.transition_next_frame_ids[1]), 4)

        step(5, 2.0, True)
        # The caller passes already-transformed rewards; n-step accumulation
        # does not clip them. Windows starting at steps 3, 4 and 5 are flushed
        # with done=True.
        self.assertEqual(replay.size, 5)
        self.assertAlmostEqual(
            float(replay.rewards[2]),
            1 + gamma + gamma**2 * 2.0,
            places=4,
        )
        self.assertAlmostEqual(
            float(replay.rewards[3]), 1 + gamma * 2.0, places=4
        )
        self.assertAlmostEqual(float(replay.rewards[4]), 2.0, places=4)
        for slot in (2, 3, 4):
            self.assertTrue(bool(replay.dones[slot]))
            self.assertEqual(int(replay.transition_next_frame_ids[slot]), 5)
        self.assertEqual(len(queues[0]), 0)

    def test_timeout_bootstraps_from_final_observation_at_actual_horizon(self):
        from collections import deque
        from train_dqn import _add_nstep_transitions, _replay_observations

        terminated = np.array([False])
        truncated = np.array([True])
        reset_obs = observation(99)[None]
        final = _replay_observations(
            reset_obs, terminated, truncated, {"final_obs": [observation(2)]}
        )
        self.assertEqual(int(reset_obs.max()), 99)
        for n in (1, 3):
            replay = FrameReplayBuffer(capacity=8, seed=0, n_step=n)
            replay.start(observation(0))
            actions, rewards = np.array([0]), np.array([1.0])
            if n == 1:
                replay.add_batch(actions, rewards, terminated, final)
            else:
                queues = [deque()]
                _add_nstep_transitions(replay, queues, actions, rewards, terminated,
                                       observation(1)[None], 0.9)
                _add_nstep_transitions(replay, queues, actions, rewards, truncated,
                                       final, 0.9, terminated=terminated)
                self.assertFalse(queues[0])
                np.testing.assert_array_equal(replay.partial_horizons[:2], [2, 1])
                np.testing.assert_allclose(replay.rewards[:2], [1.9, 1])
            replay.start_episode(reset_obs[0], timeout=True)
            _, _, _, next_states, dones = replay._build_batch(np.arange(replay.size))
            self.assertFalse(dones.any())
            np.testing.assert_array_equal(next_states[:, -1], 2)

    def test_native_ale_timeout_returns_current_screen(self) -> None:
        import cv2
        from contextlib import closing
        from gymnasium.vector import AutoresetMode, SyncVectorEnv
        from scripts.environment import make_env
        from train_dqn import _replay_observations

        real_make = gym.make

        def make_limited(game, **kwargs):
            return real_make(game, max_num_frames_per_episode=107, **kwargs)

        with patch("scripts.environment.gym.make", side_effect=make_limited):
            env = make_env(42, training=True, shaping="wave")

        final_screen = np.empty((210, 160), dtype=np.uint8)
        base_env = env.unwrapped
        original_step = base_env.step

        def capture_timeout(action):
            result = original_step(action)
            if result[3]:
                base_env.ale.getScreenGrayscale(final_screen)
            return result

        with patch.object(base_env, "step", side_effect=capture_timeout):
            with closing(SyncVectorEnv(
                [lambda: env], autoreset_mode=AutoresetMode.SAME_STEP
            )) as vector:
                observations, _ = vector.reset(seed=42)
                replay = FrameReplayBuffer(capacity=64, seed=42)
                replay.start(observations[0])
                actions = np.array([4])
                for _ in range(40):
                    observations, rewards, terminated, truncated, infos = vector.step(actions)
                    frames = _replay_observations(observations, terminated, truncated, infos)
                    replay.add_batch(actions, rewards, terminated, frames)
                    if terminated[0] or truncated[0]:
                        break
                self.assertTrue(truncated[0])
                self.assertFalse(terminated[0])
                replay.start_episode(observations[0], timeout=True)
                _, _, _, next_states, dones = replay._build_batch(np.array([replay.size - 1]))

        expected = cv2.resize(final_screen, (84, 84), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(next_states[0, -1], expected)
        self.assertFalse(dones[0])

    def test_info_values_prefers_final_info_on_autoreset(self) -> None:
        from train_dqn import _info_values

        infos = {
            "raw_reward": np.array([1.0, 7.0]),
            "final_info": {"raw_reward": np.array([3.0, 0.0])},
            "_final_info": np.array([True, False]),
        }
        values = _info_values(infos, "raw_reward", 2)
        np.testing.assert_allclose(values, [3.0, 7.0])

    def test_invaders_progress_potential_is_continuous_across_waves(self) -> None:
        from scripts.environment import InvadersProgressPotential

        potential = InvadersProgressPotential(weight=0.5, gamma=0.99)
        potential.reset(36)
        self.assertAlmostEqual(potential.step(36), 0.0)
        self.assertAlmostEqual(potential.step(35), 0.5 * 0.99, places=6)
        for invaders_left in range(34, -1, -1):
            potential.step(invaders_left)
        # Restoring a full wave must not create a large negative penalty.
        wave_transition_shaping = potential.step(36)
        self.assertGreater(wave_transition_shaping, -0.5)

    def test_optimize_bootstraps_with_gamma_to_the_n_step(self) -> None:
        from scripts.learning import optimize

        gamma = 0.99
        replay = FrameReplayBuffer(capacity=4, seed=0)
        obs = observation(0)
        replay.start(obs)
        replay.add(0, 0.0, False, obs)

        online = TrainableQNetwork()
        target = TrainableQNetwork()
        with torch.no_grad():
            online.values.fill_(1.0)
            target.values.fill_(1.0)
        optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)

        loss = optimize(
            online,
            target,
            optimizer,
            replay,
            batch_size=1,
            gamma=gamma,
            device=torch.device("cpu"),
            n_step=3,
        )
        expected = torch.nn.functional.smooth_l1_loss(
            torch.tensor([1.0]), torch.tensor([gamma**3])
        ).item()
        self.assertAlmostEqual(loss, expected, places=5)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from scripts.replay import FrameReplayBuffer, SumTree


def observation(value: int) -> np.ndarray:
    return np.full((4, 84, 84), value, dtype=np.uint8)


class FrameReplayBufferTests(unittest.TestCase):
    def test_vectorized_transitions_use_their_own_next_observation(self) -> None:
        replay = FrameReplayBuffer(capacity=8, seed=0, num_envs=2)
        replay.start(observation(10), env_id=0)
        replay.start(observation(100), env_id=1)

        replay.add_batch(
            np.asarray([0, 1]),
            np.asarray([0.0, 0.0]),
            np.asarray([False, False]),
            np.stack([observation(20), observation(110)]),
        )

        states, _, _, next_states, _ = replay._build_batch(
            np.asarray([0, 1])
        )
        np.testing.assert_array_equal(states[:, -1, 0, 0], [10, 100])
        np.testing.assert_array_equal(next_states[:, -1, 0, 0], [20, 110])

    def test_vectorized_lanes_keep_independent_frame_stacks(self) -> None:
        replay = FrameReplayBuffer(capacity=16, seed=0, num_envs=2)
        replay.start(observation(10), env_id=0)
        replay.start(observation(100), env_id=1)
        replay.add_batch(
            np.asarray([0, 1]),
            np.asarray([0.0, 0.0]),
            np.asarray([False, False]),
            np.stack([observation(20), observation(110)]),
        )
        replay.start_episode(observation(200), env_id=1)
        replay.add_batch(
            np.asarray([2, 3]),
            np.asarray([0.0, 0.0]),
            np.asarray([False, False]),
            np.stack([observation(30), observation(210)]),
        )

        np.testing.assert_array_equal(
            replay._stack(int(replay.transition_frame_ids[2]))[:, 0, 0],
            [10, 10, 10, 20],
        )
        np.testing.assert_array_equal(
            replay._stack(int(replay.transition_frame_ids[3]))[:, 0, 0],
            [200, 200, 200, 200],
        )

    def test_reset_starts_a_fresh_repeated_frame_stack(self) -> None:
        replay = FrameReplayBuffer(capacity=8, seed=0)
        replay.start(observation(10))
        replay.add(0, 1.0, True, observation(20))
        replay.start_episode(observation(30))
        replay.add(1, 0.0, False, observation(40))

        state, _, _, next_state, _ = replay.sample(batch_size=1)
        self.assertEqual(state.shape, (1, 4, 84, 84))
        self.assertEqual(next_state.shape, (1, 4, 84, 84))
        self.assertEqual(int(replay._stack(1).min()), 30)
        self.assertEqual(int(replay._stack(1).max()), 30)
        np.testing.assert_array_equal(
            replay._stack(2),
            np.stack(
                [
                    np.full((84, 84), 30, dtype=np.uint8),
                    np.full((84, 84), 30, dtype=np.uint8),
                    np.full((84, 84), 30, dtype=np.uint8),
                    np.full((84, 84), 40, dtype=np.uint8),
                ]
            ),
        )

    def test_circular_buffer_keeps_recent_stacks_available(self) -> None:
        replay = FrameReplayBuffer(capacity=8, seed=0)
        replay.start(observation(0))
        for value in range(1, 13):
            replay.add(value % 6, 0.0, False, observation(value))

        states, _, _, next_states, _ = replay.sample(batch_size=4)
        self.assertEqual(states.shape, (4, 4, 84, 84))
        self.assertEqual(next_states.shape, (4, 4, 84, 84))

    def test_prioritized_sampling_uses_sumtree_probabilities_and_weights(self) -> None:
        replay = FrameReplayBuffer(
            capacity=4,
            seed=7,
            prioritized=True,
            priority_alpha=1.0,
        )
        replay.start(observation(0))
        for value in range(1, 4):
            replay.add(value, 0.0, False, observation(value))
        replay.update_priorities(
            np.asarray([0, 1, 2]),
            np.asarray([1.0, 3.0, 6.0]),
        )

        batch, indices, weights = replay.sample_prioritized(batch_size=3, beta=0.5)

        self.assertEqual(batch[0].shape, (3, 4, 84, 84))
        self.assertEqual(batch[3].shape, (3, 4, 84, 84))
        self.assertEqual(indices.shape, (3,))
        scaled_priorities = replay.priorities[: replay.size] ** replay.priority_alpha
        total_priority = scaled_priorities.sum()
        sampled_probabilities = scaled_priorities[indices] / total_priority
        expected_weights = (replay.size * sampled_probabilities) ** -0.5
        expected_weights /= expected_weights.max()
        np.testing.assert_allclose(
            weights,
            expected_weights,
        )

    def test_new_transitions_start_with_current_max_priority(self) -> None:
        replay = FrameReplayBuffer(capacity=4, seed=0, prioritized=True)
        replay.start(observation(0))
        replay.add(0, 0.0, False, observation(1))
        replay.update_priorities(np.asarray([0]), np.asarray([5.0]))

        replay.add(1, 0.0, False, observation(2))

        self.assertAlmostEqual(replay.priorities[1], 5.000001)
        self.assertAlmostEqual(
            replay.sum_tree.tree[replay.sum_tree.leaf_capacity + 1],
            5.000001**replay.priority_alpha,
        )


class SumTreeTests(unittest.TestCase):
    def test_prefix_masses_select_leaves_by_proportional_ranges(self) -> None:
        tree = SumTree(capacity=3)
        for index, priority in enumerate((1.0, 3.0, 6.0)):
            tree.update(index, priority)

        self.assertEqual(tree.total, 10.0)
        self.assertEqual(tree.get(0.5), (0, 1.0))
        self.assertEqual(tree.get(1.5), (1, 3.0))
        self.assertEqual(tree.get(5.0), (2, 6.0))
        self.assertEqual(tree.get(9.9), (2, 6.0))

    def test_update_adjusts_the_total_priority(self) -> None:
        tree = SumTree(capacity=4)
        tree.update(0, 2.0)
        tree.update(1, 3.0)
        tree.update(0, 5.0)

        self.assertEqual(tree.total, 8.0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import numpy as np

from .model import OBSERVATION_SHAPE


class SumTree:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("SumTree capacity must be positive.")
        self.capacity = capacity
        self.leaf_capacity = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.leaf_capacity, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, index: int, priority: float) -> None:
        if not 0 <= index < self.capacity:
            raise IndexError("SumTree index is outside its capacity.")
        if not np.isfinite(priority) or priority < 0:
            raise ValueError("SumTree priorities must be finite and non-negative.")

        node = self.leaf_capacity + index
        change = priority - self.tree[node]
        while node > 0:
            self.tree[node] += change
            node //= 2

    def get(self, mass: float) -> tuple[int, float]:
        if not np.isfinite(mass) or mass < 0 or mass >= self.total:
            raise ValueError("SumTree mass must be within the current total priority.")

        node = 1
        while node < self.leaf_capacity:
            left = 2 * node
            if mass < self.tree[left]:
                node = left
            else:
                mass -= self.tree[left]
                node = left + 1

        index = node - self.leaf_capacity
        if index >= self.capacity:
            raise RuntimeError("SumTree selected an unused leaf.")
        return index, float(self.tree[node])


class FrameReplayBuffer:
    """Replay buffer storing one image per step instead of duplicate frame stacks."""

    def __init__(
        self,
        capacity: int,
        seed: int,
        prioritized: bool = False,
        priority_alpha: float = 0.6,
        priority_epsilon: float = 1e-6,
        num_envs: int = 1,
        n_step: int = 1,
    ) -> None:
        if capacity < 2:
            raise ValueError("Replay capacity must be at least 2.")
        if not np.isfinite(priority_alpha) or priority_alpha < 0:
            raise ValueError("Priority alpha must be finite and non-negative.")
        if num_envs <= 0:
            raise ValueError("Number of replay environments must be positive.")
        if n_step < 1:
            raise ValueError("Replay n-step must be at least 1.")
        self.capacity = capacity
        self.num_envs = num_envs
        self.n_step = n_step
        # Frames are written immediately but transitions are emitted up to
        # n_step - 1 steps late, so leave extra room for the delayed state
        # frames plus the 4-frame stack history.
        self.frame_capacity = capacity + (4 + n_step) * num_envs
        self.frames = np.empty((self.frame_capacity, 84, 84), dtype=np.uint8)
        self.timeout_stacks: dict[int, np.ndarray] = {}
        self.frame_ids = np.full(self.frame_capacity, -1, dtype=np.int64)
        self.previous_frame_ids = np.full(self.frame_capacity, -1, dtype=np.int64)
        self.frame_env_ids = np.full(self.frame_capacity, -1, dtype=np.int32)
        self.episode_starts = np.zeros(self.frame_capacity, dtype=np.bool_)
        self.transition_frame_ids = np.empty(capacity, dtype=np.int64)
        self.transition_next_frame_ids = np.empty(capacity, dtype=np.int64)
        self.transition_env_ids = np.empty(capacity, dtype=np.int32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.partial_horizons = np.empty(capacity, dtype=np.int32)
        self.dones = np.empty(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0
        self.inserted = 0
        self.current_frame_id = 0
        self.current_frame_ids = np.full(num_envs, -1, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.priority_epsilon = priority_epsilon
        self.priority_alpha = priority_alpha
        self.sum_tree = SumTree(capacity) if prioritized else None
        self.priorities = (
            np.zeros(capacity, dtype=np.float64) if prioritized else None
        )
        self.max_priority = 1.0

    @staticmethod
    def _latest_frame(observation: np.ndarray) -> np.ndarray:
        if observation.shape != OBSERVATION_SHAPE:
            raise ValueError(
                f"Expected observation shape {OBSERVATION_SHAPE}, got {observation.shape}."
            )
        return np.asarray(observation[-1], dtype=np.uint8)

    def _write_frame(
        self,
        frame_id: int,
        frame: np.ndarray,
        episode_start: bool,
        env_id: int,
        previous_frame_id: int,
    ) -> None:
        slot = frame_id % self.frame_capacity
        self.timeout_stacks.pop(int(self.frame_ids[slot]), None)
        self.frames[slot] = frame
        self.frame_ids[slot] = frame_id
        self.frame_env_ids[slot] = env_id
        self.previous_frame_ids[slot] = previous_frame_id
        self.episode_starts[slot] = episode_start

    def start(self, observation: np.ndarray, env_id: int = 0) -> None:
        """Store the initial observation before the first transition."""
        self._validate_env_id(env_id)
        if self.current_frame_ids[env_id] >= 0:
            raise RuntimeError("Replay environment has already been started.")
        frame_id = self.current_frame_id
        self.current_frame_id += 1
        self._write_frame(
            frame_id, self._latest_frame(observation), True, env_id, -1
        )
        self.current_frame_ids[env_id] = frame_id

    def start_episode(self, observation: np.ndarray, env_id: int = 0, *, timeout: bool = False) -> None:
        """Replace a terminal frame with the reset frame at the same time index."""
        self._validate_env_id(env_id)
        frame_id = int(self.current_frame_ids[env_id])
        if frame_id < 0:
            raise RuntimeError("Replay environment has not been started.")
        final_stack = self._stack(frame_id) if timeout else None
        self._write_frame(
            frame_id,
            self._latest_frame(observation),
            True,
            env_id,
            -1,
        )

        if final_stack is not None:
            self.timeout_stacks[frame_id] = final_stack

    def append_observation(self, observation: np.ndarray, env_id: int = 0) -> int:
        """Store the newest frame of an observation and return its frame id.

        This is the frame-writing half of :meth:`add_batch`, split out so that
        n-step transitions can reference frames that are older than the most
        recent one.
        """
        self._validate_env_id(env_id)
        state_frame_id = int(self.current_frame_ids[env_id])
        if state_frame_id < 0:
            raise RuntimeError("Replay environment has not been started.")
        frame_id = self.current_frame_id
        self.current_frame_id += 1
        self._write_frame(
            frame_id,
            self._latest_frame(observation),
            False,
            env_id,
            state_frame_id,
        )
        self.current_frame_ids[env_id] = frame_id
        return frame_id

    def add_transition(
        self,
        state_frame_id: int,
        next_frame_id: int,
        action: int,
        reward: float,
        done: bool,
        env_id: int = 0,
        horizon: int = 0,
    ) -> None:
        """Write a transition that references already-stored frames."""
        self._validate_env_id(env_id)
        slot = self.position
        self.transition_frame_ids[slot] = state_frame_id
        self.transition_next_frame_ids[slot] = next_frame_id
        self.transition_env_ids[slot] = env_id
        self.actions[slot] = action
        self.rewards[slot] = reward
        self.dones[slot] = done
        self.partial_horizons[slot] = horizon
        if self.sum_tree is not None and self.priorities is not None:
            self.priorities[slot] = self.max_priority
            self.sum_tree.update(slot, self.max_priority**self.priority_alpha)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.inserted += 1

    def add(
        self,
        action: int,
        reward: float,
        done: bool,
        next_observation: np.ndarray,
    ) -> None:
        self.add_batch(
            np.asarray([action]),
            np.asarray([reward]),
            np.asarray([done]),
            np.asarray(next_observation)[None, ...],
            np.asarray([0]),
        )

    def _validate_env_id(self, env_id: int) -> None:
        if not 0 <= env_id < self.num_envs:
            raise IndexError("Replay environment id is outside its configured range.")

    def add_batch(
        self,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        next_observations: np.ndarray,
        env_ids: np.ndarray | None = None,
    ) -> None:
        actions = np.asarray(actions)
        rewards = np.asarray(rewards)
        dones = np.asarray(dones, dtype=np.bool_)
        next_observations = np.asarray(next_observations)
        if env_ids is None:
            env_ids = np.arange(self.num_envs)
        env_ids = np.asarray(env_ids, dtype=np.int64)
        batch_size = len(env_ids)
        if (
            env_ids.ndim != 1
            or actions.shape != (batch_size,)
            or rewards.shape != (batch_size,)
            or dones.shape != (batch_size,)
            or next_observations.shape != (batch_size, *OBSERVATION_SHAPE)
        ):
            raise ValueError("Batched replay inputs have inconsistent shapes.")
        if len(np.unique(env_ids)) != batch_size:
            raise ValueError("Each environment may contribute at most one transition per batch.")
        for env_id in env_ids:
            self._validate_env_id(int(env_id))
            if self.current_frame_ids[env_id] < 0:
                raise RuntimeError("All replay environments must be started before adding.")

        for row, env_id_value in enumerate(env_ids):
            env_id = int(env_id_value)
            state_frame_id = int(self.current_frame_ids[env_id])
            next_frame_id = self.append_observation(next_observations[row], env_id)
            self.add_transition(
                state_frame_id,
                next_frame_id,
                actions[row],
                rewards[row],
                dones[row],
                env_id,
            )

    def _get_frame(self, frame_id: int) -> np.ndarray:
        slot = frame_id % self.frame_capacity
        if self.frame_ids[slot] != frame_id:
            raise RuntimeError(f"Replay frame {frame_id} has been overwritten.")
        return self.frames[slot]

    def _stack(self, frame_id: int) -> np.ndarray:
        frame_ids = [frame_id]
        while len(frame_ids) < 4:
            slot = frame_ids[-1] % self.frame_capacity
            if self.frame_ids[slot] != frame_ids[-1]:
                raise RuntimeError("Replay frame history has been overwritten.")
            if self.episode_starts[slot]:
                frame_ids.append(frame_ids[-1])
            else:
                previous_id = int(self.previous_frame_ids[slot])
                previous_slot = previous_id % self.frame_capacity
                if (
                    previous_id < 0
                    or self.frame_ids[previous_slot] != previous_id
                    or self.frame_env_ids[previous_slot] != self.frame_env_ids[slot]
                ):
                    raise RuntimeError("Replay frame history is incomplete.")
                frame_ids.append(previous_id)
        return np.stack([self._get_frame(item) for item in reversed(frame_ids)])

    def _validate_batch_size(self, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        if self.size < batch_size:
            raise ValueError(
                f"Need at least {batch_size} transitions, only have {self.size}."
            )

    def _build_batch(
        self, slots: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch_size = len(slots)
        state_ids = self.transition_frame_ids[slots]
        next_state_ids = self.transition_next_frame_ids[slots]
        states = np.empty((batch_size, *OBSERVATION_SHAPE), dtype=np.uint8)
        next_states = np.empty_like(states)
        for row, (state_id, next_state_id) in enumerate(
            zip(state_ids, next_state_ids)
        ):
            states[row] = self._stack(int(state_id))
            final_stack = self.timeout_stacks.get(int(next_state_id))
            next_states[row] = self._stack(int(next_state_id)) if final_stack is None else final_stack
        return (
            states,
            self.actions[slots],
            self.rewards[slots],
            next_states,
            self.dones[slots],
        )

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch, _ = self.sample_with_indices(batch_size)
        return batch

    def sample_with_indices(self, batch_size: int):
        self._validate_batch_size(batch_size)
        slots = self.rng.integers(0, self.size, size=batch_size)
        return self._build_batch(slots), slots

    def sample_prioritized(
        self, batch_size: int, beta: float
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        np.ndarray,
        np.ndarray,
    ]:
        self._validate_batch_size(batch_size)
        if self.sum_tree is None or self.priorities is None:
            raise RuntimeError("Prioritized sampling is not enabled for this buffer.")
        if not np.isfinite(beta) or not 0 <= beta <= 1:
            raise ValueError("Importance-sampling beta must be between 0 and 1.")

        total_priority = self.sum_tree.total
        if total_priority <= 0:
            raise RuntimeError("Cannot sample a replay buffer with zero total priority.")

        segment_size = total_priority / batch_size
        masses = (
            np.arange(batch_size, dtype=np.float64) + self.rng.random(batch_size)
        ) * segment_size
        masses = np.minimum(masses, np.nextafter(total_priority, 0.0))
        samples = [self.sum_tree.get(float(mass)) for mass in masses]
        slots = np.asarray([sample[0] for sample in samples], dtype=np.int64)
        probabilities = np.asarray(
            [sample[1] / total_priority for sample in samples],
            dtype=np.float64,
        )

        weights = (self.size * probabilities) ** -beta
        weights = (weights / np.max(weights)).astype(np.float32)
        return self._build_batch(slots), slots, weights

    def update_priorities(
        self, indices: np.ndarray, td_errors: np.ndarray
    ) -> None:
        if self.sum_tree is None or self.priorities is None:
            raise RuntimeError("Prioritized sampling is not enabled for this buffer.")

        indices = np.asarray(indices, dtype=np.int64)
        td_errors = np.asarray(td_errors, dtype=np.float64)
        if indices.ndim != 1 or td_errors.shape != indices.shape or indices.size == 0:
            raise ValueError(
                "Indices and TD errors must be non-empty 1D arrays of equal size."
            )
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("Priority update index is outside the active replay buffer.")
        if not np.all(np.isfinite(td_errors)):
            raise ValueError("TD errors must be finite.")

        new_priorities = np.abs(td_errors) + self.priority_epsilon
        for index in np.unique(indices):
            priority = float(np.max(new_priorities[indices == index]))
            self.priorities[index] = priority
            self.sum_tree.update(index, priority**self.priority_alpha)
        self.max_priority = max(self.max_priority, float(np.max(new_priorities)))

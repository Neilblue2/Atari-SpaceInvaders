from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from .model import QNetwork
from .replay import FrameReplayBuffer


def epsilon_at(step: int, anneal_steps: int) -> float:
    fraction = min(step / max(anneal_steps, 1), 1.0)
    return 1.0 + fraction * (0.01 - 1.0)


def priority_beta_at(step: int, beta_start: float, anneal_steps: int) -> float:
    if step < 0 or anneal_steps <= 0:
        raise ValueError("Step must be non-negative and beta anneal steps positive.")
    if not np.isfinite(beta_start) or not 0 <= beta_start <= 1:
        raise ValueError("Priority beta start must be between 0 and 1.")
    fraction = min(step / anneal_steps, 1.0)
    return beta_start + fraction * (1.0 - beta_start)


def choose_action(
    network: QNetwork,
    observation: np.ndarray,
    action_count: int,
    epsilon: float,
    device: torch.device,
) -> int:
    if epsilon > 0 and random.random() < epsilon:
        return random.randrange(action_count)
    state = torch.as_tensor(observation, device=device).unsqueeze(0).float().div_(255.0)
    with torch.no_grad():
        return int(network(state).argmax(dim=1).item())


def choose_actions(
    network: QNetwork,
    observations: np.ndarray,
    action_count: int,
    epsilon: float,
    device: torch.device,
    rng: np.random.Generator,
) -> np.ndarray:
    actions = rng.integers(action_count, size=len(observations), dtype=np.int64)
    explore = rng.random(len(observations)) < epsilon
    if np.any(~explore):
        states = torch.as_tensor(observations[~explore], device=device).float().div_(255.0)
        with torch.no_grad():
            actions[~explore] = network(states).argmax(dim=1).cpu().numpy()
    return actions


def bootstrap_q_values(
    online: nn.Module,
    target: nn.Module,
    next_states: torch.Tensor,
    double_dqn: bool,
) -> torch.Tensor:
    with torch.no_grad():
        target_values = target(next_states)
        if double_dqn:
            next_actions = online(next_states).argmax(dim=1, keepdim=True)
            return target_values.gather(1, next_actions).squeeze(1)
        return target_values.max(dim=1).values


def optimize(
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    replay: FrameReplayBuffer,
    batch_size: int,
    gamma: float,
    device: torch.device,
    double_dqn: bool = False,
    replay_sampling: str = "uniform",
    priority_beta: float = 0.4,
    td_errors_out: list[float] | None = None,
    n_step: int = 1,
) -> float:
    sample_indices = None
    importance_weights = None
    if replay_sampling == "prioritized":
        batch, sample_indices, importance_weights = replay.sample_prioritized(
            batch_size,
            beta=priority_beta,
        )
    elif replay_sampling == "uniform":
        batch, sample_indices = replay.sample_with_indices(batch_size)
    else:
        raise ValueError(f"Unknown replay sampling mode: {replay_sampling!r}.")
    states, actions, rewards, next_states, dones = batch
    state_tensor = torch.as_tensor(states, device=device).float().div_(255.0)
    next_state_tensor = torch.as_tensor(next_states, device=device).float().div_(255.0)
    action_tensor = torch.as_tensor(actions, device=device).unsqueeze(1)
    reward_tensor = torch.as_tensor(rewards, device=device)
    done_tensor = torch.as_tensor(dones, device=device, dtype=torch.float32)

    current_q = online(state_tensor).gather(1, action_tensor).squeeze(1)
    next_q = bootstrap_q_values(online, target, next_state_tensor, double_dqn)
    discount = gamma
    if n_step > 1:
        lengths = replay.partial_horizons[sample_indices]
        horizons = np.where(lengths > 0, lengths, n_step)
        discount = torch.as_tensor(gamma ** horizons, dtype=next_q.dtype, device=device)
    expected_q = reward_tensor + discount * (1.0 - done_tensor) * next_q

    td_errors = expected_q - current_q
    if td_errors_out is not None:
        td_errors_out.append(float(td_errors.detach().abs().mean().item()))
        if len(td_errors_out) > 1000:
            del td_errors_out[:-1000]
    if importance_weights is None:
        loss = nn.functional.smooth_l1_loss(current_q, expected_q)
    else:
        per_sample_loss = nn.functional.smooth_l1_loss(
            current_q,
            expected_q,
            reduction="none",
        )
        weight_tensor = torch.as_tensor(importance_weights, device=device)
        loss = (per_sample_loss * weight_tensor).mean()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), max_norm=10.0)
    optimizer.step()
    if importance_weights is not None:
        replay.update_priorities(
            sample_indices,
            td_errors.detach().abs().cpu().numpy(),
        )
    return float(loss.item())

"""
test_rewards.py — Tests for individual reward conditions and agent updates.

Tests reward for each event type:
  - Search success/fail (bin < FULL)
  - Search when bin FULL
  - Valid move
  - Wait
  - Recharge at A
  - Invalid action
  - Battery dead combined reward
  - Success (bin=full at A)
  - Success priority over battery_dead
  - Q-Learning update formula
  - SARSA update formula
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv
from recycling_robot.agents.q_learning import QLearningAgent
from recycling_robot.agents.sarsa import SARSAAgent


@pytest.fixture
def env():
    return RecyclingEnv()


# ──────────────────────────────────────────────
# Reward conditions
# ──────────────────────────────────────────────

def test_search_success_reward(env):
    """Search success (bin < FULL) → +8."""
    # Find a seed where search at C succeeds
    for seed in range(1000):
        env.reset(seed=seed)
        env.set_state(2, 4, 0)  # area=C, battery=4, bin=empty
        _, r, _, _, info = env.step(env.SEARCH)
        if info.get("found"):
            assert r == 8.0, f"Search success: expected +8, got {r}"
            return
    pytest.fail("Could not find seed for search success")


def test_search_fail_reward(env):
    """Search fail (bin < FULL) → -1."""
    # Find a seed where search at A fails (prob=0.2, failure likely)
    for seed in range(1000):
        env.reset(seed=seed)
        env.set_state(0, 4, 0)  # area=A, battery=4, bin=empty
        _, r, _, _, info = env.step(env.SEARCH)
        if info.get("found") is False:
            assert r == -1.0, f"Search fail: expected -1, got {r}"
            return
    pytest.fail("Could not find seed for search failure")


def test_search_bin_full_reward(env):
    """Search when bin==FULL → -2."""
    env.reset(seed=0)
    env.set_state(2, 4, 2)  # area=C, battery=4, bin=full
    _, r, _, _, info = env.step(env.SEARCH)
    assert r == -2.0, f"Search bin full: expected -2, got {r}"
    assert info.get("bin_already_full") is True


def test_valid_move_reward(env):
    """Valid move (left or right) → -1."""
    # move_right from A
    env.reset(seed=0)
    env.set_state(0, 4, 0)
    _, r, _, _, _ = env.step(env.MOVE_RIGHT)
    assert r == -1.0, f"Move right: expected -1, got {r}"

    # move_left from B
    env.reset(seed=0)
    env.set_state(1, 4, 0)
    _, r, _, _, _ = env.step(env.MOVE_LEFT)
    # move_left from B→A: bin=empty, area=A → not full so no success
    assert r == -1.0, f"Move left: expected -1, got {r}"


def test_wait_reward(env):
    """Wait → -0.5."""
    env.reset(seed=0)
    env.set_state(1, 4, 0)  # area=B
    _, r, _, _, _ = env.step(env.WAIT)
    assert r == -0.5, f"Wait: expected -0.5, got {r}"


def test_recharge_at_A_reward(env):
    """Recharge at A → +1."""
    env.reset(seed=0)
    env.set_state(0, 2, 0)  # area=A, battery=2
    _, r, _, _, _ = env.step(env.RECHARGE)
    assert r == 1.0, f"Recharge: expected +1, got {r}"
    assert env.battery == 4


def test_invalid_action_reward(env):
    """Invalid action → -4."""
    # move_left at A
    env.reset(seed=0)
    env.set_state(0, 4, 0)
    _, r, _, _, _ = env.step(env.MOVE_LEFT)
    assert r == -4.0, f"Invalid move_left at A: expected -4, got {r}"

    # move_right at D
    env.reset(seed=0)
    env.set_state(3, 4, 0)
    _, r, _, _, _ = env.step(env.MOVE_RIGHT)
    assert r == -4.0, f"Invalid move_right at D: expected -4, got {r}"

    # recharge at B
    env.reset(seed=0)
    env.set_state(1, 2, 0)
    _, r, _, _, _ = env.step(env.RECHARGE)
    assert r == -4.0, f"Invalid recharge at B: expected -4, got {r}"


def test_battery_dead_after_search_success(env):
    """Search success + battery→0: +8 + (-30) = -22."""
    for seed in range(1000):
        env.reset(seed=seed)
        env.set_state(2, 1, 0)  # area=C, battery=1, bin=empty
        _, r, terminated, _, info = env.step(env.SEARCH)
        if info.get("found"):
            assert r == -22.0, f"Expected -22, got {r}"
            assert terminated is True
            assert info.get("battery_dead") is True
            return
    pytest.fail("Could not find seed for search success with battery death")


def test_battery_dead_after_valid_move(env):
    """Valid move + battery→0: -1 + (-30) = -31."""
    env.reset(seed=0)
    env.set_state(1, 1, 0)  # area=B, battery=1, bin=empty
    _, r, terminated, _, info = env.step(env.MOVE_RIGHT)
    assert r == -31.0, f"Expected -31, got {r}"
    assert terminated is True
    assert info.get("battery_dead") is True


def test_success_bin_full_at_A(env):
    """bin=full at A → +20, terminated=True, info['success']=True."""
    env.reset(seed=0)
    env.set_state(0, 3, 2)  # area=A, battery=3, bin=full
    _, r, terminated, _, info = env.step(env.WAIT)
    assert terminated is True
    assert info.get("success") is True
    assert r == -0.5 + 20.0  # wait(-0.5) + success(+20) = 19.5


def test_success_priority_battery_zero(env):
    """bin=full, area=B→A, battery=1→0: success wins.
    reward = -1 + 20 = 19, info['success']=True."""
    env.reset(seed=0)
    env.set_state(1, 1, 2)  # area=B, battery=1, bin=full
    _, r, terminated, _, info = env.step(env.MOVE_LEFT)
    assert r == 19.0, f"Expected 19, got {r}"
    assert terminated is True
    assert info.get("success") is True
    assert info.get("battery_dead") is not True


# ──────────────────────────────────────────────
# Q-Learning update formula
# ──────────────────────────────────────────────

def test_q_learning_update_non_terminal():
    """Non-terminal: Q(s,a) += alpha * (r + gamma * max_Q_next - Q(s,a))"""
    agent = QLearningAgent(n_states=60, n_actions=5, alpha=0.1, gamma=0.97)

    # Set some initial Q-values
    agent.Q[12, 0] = 2.0   # Q(s=12, a=search) = 2.0
    agent.Q[18, 0] = 5.0   # Q(s=18, search) = 5.0
    agent.Q[18, 1] = 3.0   # Q(s=18, move_left) = 3.0
    agent.Q[18, 2] = 7.0   # Q(s=18, move_right) = 7.0 ← max

    s, a, r, s_next = 12, 0, 8.0, 18
    valid_next = [0, 1, 2, 3]  # valid actions at s_next
    done = False

    q_old = agent.Q[s, a]
    max_q_next = np.max(agent.Q[s_next, valid_next])  # 7.0
    expected_target = r + agent.gamma * max_q_next     # 8 + 0.97*7 = 14.79
    expected_new = q_old + agent.alpha * (expected_target - q_old)
    # = 2.0 + 0.1 * (14.79 - 2.0) = 2.0 + 1.279 = 3.279

    agent.update(s, a, r, s_next, done, valid_next)

    assert abs(agent.Q[s, a] - expected_new) < 1e-10, \
        f"Q-Learning non-terminal: expected {expected_new}, got {agent.Q[s, a]}"


def test_q_learning_update_terminal():
    """Terminal: Q(s,a) += alpha * (r - Q(s,a)). NO gamma * max_Q_next."""
    agent = QLearningAgent(n_states=60, n_actions=5, alpha=0.1, gamma=0.97)

    agent.Q[30, 1] = 5.0
    s, a, r = 30, 1, 20.0
    s_next = 0  # doesn't matter
    done = True
    valid_next = [0, 3]

    q_old = agent.Q[s, a]
    expected_target = r  # 20.0 (no bootstrapping)
    expected_new = q_old + agent.alpha * (expected_target - q_old)
    # = 5.0 + 0.1 * (20 - 5) = 5.0 + 1.5 = 6.5

    agent.update(s, a, r, s_next, done, valid_next)

    assert abs(agent.Q[s, a] - expected_new) < 1e-10, \
        f"Q-Learning terminal: expected {expected_new}, got {agent.Q[s, a]}"


# ──────────────────────────────────────────────
# SARSA update formula
# ──────────────────────────────────────────────

def test_sarsa_update_non_terminal():
    """Non-terminal: Q(s,a) += alpha * (r + gamma * Q(s', a_next) - Q(s,a))"""
    agent = SARSAAgent(n_states=60, n_actions=5, alpha=0.1, gamma=0.97)

    agent.Q[12, 0] = 2.0   # Q(s=12, a=search)
    agent.Q[18, 2] = 4.5   # Q(s=18, a=move_right) ← a_next

    s, a, r, s_next, a_next = 12, 0, 8.0, 18, 2
    done = False

    q_old = agent.Q[s, a]
    q_next = agent.Q[s_next, a_next]  # 4.5
    expected_target = r + agent.gamma * q_next  # 8 + 0.97*4.5 = 12.365
    expected_new = q_old + agent.alpha * (expected_target - q_old)
    # = 2.0 + 0.1 * (12.365 - 2.0) = 2.0 + 1.0365 = 3.0365

    agent.update(s, a, r, s_next, a_next, done)

    assert abs(agent.Q[s, a] - expected_new) < 1e-10, \
        f"SARSA non-terminal: expected {expected_new}, got {agent.Q[s, a]}"


def test_sarsa_update_terminal():
    """Terminal: Q(s,a) += alpha * (r - Q(s,a)). NO gamma * Q(s', a_next)."""
    agent = SARSAAgent(n_states=60, n_actions=5, alpha=0.1, gamma=0.97)

    agent.Q[30, 1] = 5.0
    s, a, r = 30, 1, 20.0
    s_next, a_next = 0, 0
    done = True

    q_old = agent.Q[s, a]
    expected_target = r  # 20.0
    expected_new = q_old + agent.alpha * (expected_target - q_old)
    # = 5.0 + 0.1 * (20 - 5) = 6.5

    agent.update(s, a, r, s_next, a_next, done)

    assert abs(agent.Q[s, a] - expected_new) < 1e-10, \
        f"SARSA terminal: expected {expected_new}, got {agent.Q[s, a]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

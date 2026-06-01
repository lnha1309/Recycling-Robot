"""
test_env.py — Comprehensive tests for RecyclingEnv.

Tests cover:
  1. Encode/decode round-trip for all 60 states
  2. Fixed start state
  3. Invalid move at boundaries
  4. Invalid recharge outside A
  5. Battery decrease on valid actions
  6. Terminal battery zero with combined reward
  7. Bin transitions (empty→half→full→full)
  8. Terminal success (bin=full at A)
  9. Success priority over battery_dead
  10. Seed reproducibility
  11. Search probability distribution
  12. Search when bin full penalty
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv


@pytest.fixture
def env():
    """Create a fresh RecyclingEnv instance."""
    return RecyclingEnv()


# ──────────────────────────────────────────────
# Test 1: encode/decode round-trip
# ──────────────────────────────────────────────
def test_encode_decode(env):
    """decode(encode(area, battery, bin_level)) == (area, battery, bin_level)
    for all 60 valid states."""
    for area_idx in range(4):
        for battery in range(5):
            for bin_level in range(3):
                encoded = env.encode_state(area_idx, battery, bin_level)
                decoded = env.decode_state(encoded)
                assert decoded == (area_idx, battery, bin_level), \
                    f"Round-trip failed for ({area_idx}, {battery}, {bin_level})"


# ──────────────────────────────────────────────
# Test 2: fixed start state
# ──────────────────────────────────────────────
def test_fixed_start_state(env):
    """After reset(), state must be encode(0, 4, 0) = 12."""
    state = env.reset(seed=0)
    assert state == 12, f"Expected initial state 12, got {state}"
    assert env.decode_state(state) == (0, 4, 0)

    # Different seeds should give same start state
    state2 = env.reset(seed=999)
    assert state2 == 12


# ──────────────────────────────────────────────
# Test 3: invalid move at boundary
# ──────────────────────────────────────────────
def test_invalid_move_at_boundary(env):
    """move_left at A and move_right at D are invalid:
    reward=-4, state unchanged, battery unchanged."""

    # move_left at A
    env.reset(seed=0)
    env.set_state(0, 3, 0)  # area=A, battery=3, bin=empty
    state_before = env.get_current_state_int()
    s_next, r, terminated, truncated, info = env.step(env.MOVE_LEFT)
    assert r == -4.0, f"Expected reward -4, got {r}"
    assert s_next == state_before, "State should not change"
    assert env.battery == 3, "Battery should not decrease"
    assert terminated is False

    # move_right at D
    env.set_state(3, 3, 0)  # area=D, battery=3, bin=empty
    state_before = env.get_current_state_int()
    s_next, r, terminated, truncated, info = env.step(env.MOVE_RIGHT)
    assert r == -4.0, f"Expected reward -4, got {r}"
    assert s_next == state_before, "State should not change"
    assert env.battery == 3, "Battery should not decrease"
    assert terminated is False


# ──────────────────────────────────────────────
# Test 4: invalid recharge outside A
# ──────────────────────────────────────────────
def test_invalid_recharge_outside_A(env):
    """Recharge at B, C, D: reward=-4, state unchanged, battery unchanged."""
    for area_idx in [1, 2, 3]:  # B, C, D
        env.reset(seed=0)
        env.set_state(area_idx, 2, 0)
        state_before = env.get_current_state_int()
        s_next, r, terminated, truncated, info = env.step(env.RECHARGE)
        assert r == -4.0, f"At area {area_idx}: expected reward -4, got {r}"
        assert s_next == state_before, f"At area {area_idx}: state should not change"
        assert env.battery == 2, f"At area {area_idx}: battery should not decrease"
        assert terminated is False


# ──────────────────────────────────────────────
# Test 5: battery decreases on valid actions
# ──────────────────────────────────────────────
def test_battery_decreases_on_valid_action(env):
    """Valid search, move decrease battery by 1. Wait/recharge do not."""

    # search at B (bin=empty): battery decreases by 1
    env.reset(seed=42)
    env.set_state(1, 4, 0)  # area=B, battery=4, bin=empty
    env.step(env.SEARCH)
    assert env.battery == 3, f"Search: expected battery 3, got {env.battery}"

    # move_right at A: battery decreases by 1
    env.reset(seed=42)
    env.set_state(0, 4, 0)  # area=A, battery=4, bin=empty
    env.step(env.MOVE_RIGHT)
    assert env.battery == 3, f"Move right: expected battery 3, got {env.battery}"

    # move_left at B: battery decreases by 1
    env.reset(seed=42)
    env.set_state(1, 4, 0)  # area=B, battery=4, bin=empty
    env.step(env.MOVE_LEFT)
    assert env.battery == 3, f"Move left: expected battery 3, got {env.battery}"

    # wait: battery unchanged
    env.reset(seed=42)
    env.set_state(1, 4, 0)
    env.step(env.WAIT)
    assert env.battery == 4, f"Wait: expected battery 4, got {env.battery}"

    # recharge at A: battery to 4
    env.reset(seed=42)
    env.set_state(0, 2, 0)  # area=A, battery=2
    env.step(env.RECHARGE)
    assert env.battery == 4, f"Recharge: expected battery 4, got {env.battery}"


# ──────────────────────────────────────────────
# Test 6: terminal battery zero with combined reward
# ──────────────────────────────────────────────
def test_terminal_battery_zero_with_combined_reward(env):
    """Battery dying adds -30 ON TOP of action reward."""

    # Case 1: move_right at B with battery=1 → -1 + (-30) = -31
    env.reset(seed=0)
    env.set_state(1, 1, 0)  # area=B, battery=1, bin=empty
    s_next, r, terminated, truncated, info = env.step(env.MOVE_RIGHT)
    assert env.battery == 0
    assert r == -31.0, f"Expected -31, got {r}"
    assert terminated is True
    assert info.get("battery_dead") is True

    # Case 2: search at C, success, battery=1 → +8 + (-30) = -22
    # We need to mock RNG so search succeeds
    env.reset(seed=0)
    env.set_state(2, 1, 0)  # area=C, battery=1, bin=empty

    # Find a seed where search at C succeeds (prob 0.7, very likely)
    found_success_seed = None
    for test_seed in range(1000):
        test_env = RecyclingEnv()
        test_env.reset(seed=test_seed)
        test_env.set_state(2, 1, 0)
        _, test_r, _, _, test_info = test_env.step(test_env.SEARCH)
        if test_info.get("found") is True:
            found_success_seed = test_seed
            break

    assert found_success_seed is not None, "Could not find seed for successful search"

    env.reset(seed=found_success_seed)
    env.set_state(2, 1, 0)
    s_next, r, terminated, truncated, info = env.step(env.SEARCH)
    assert info.get("found") is True, "Search should succeed"
    assert r == -22.0, f"Expected -22 (+8 - 30), got {r}"
    assert terminated is True
    assert info.get("battery_dead") is True


# ──────────────────────────────────────────────
# Test 7: bin transitions
# ──────────────────────────────────────────────
def test_bin_transition(env):
    """At area C, with always-successful search:
    empty→half(+8), half→full(+8), full→full(-2)."""

    # Find seed where search at C always succeeds (3 consecutive times)
    for test_seed in range(10000):
        test_env = RecyclingEnv()
        test_env.reset(seed=test_seed)
        test_env.set_state(2, 4, 0)  # area=C, battery=4, bin=empty
        all_success = True
        for _ in range(2):
            _, r, _, _, info = test_env.step(test_env.SEARCH)
            if not info.get("found", False):
                all_success = False
                break
        if all_success:
            good_seed = test_seed
            break
    else:
        pytest.skip("Could not find seed with 2 consecutive successes")

    # Run with the good seed
    env.reset(seed=good_seed)
    env.set_state(2, 4, 0)  # area=C, battery=4, bin=empty

    # Search 1: empty → half
    s1, r1, _, _, info1 = env.step(env.SEARCH)
    assert env.bin_level == env.HALF, f"Expected HALF, got {env.bin_level}"
    assert r1 == 8.0, f"Expected +8, got {r1}"
    assert info1.get("found") is True

    # Search 2: half → full
    s2, r2, _, _, info2 = env.step(env.SEARCH)
    assert env.bin_level == env.FULL, f"Expected FULL, got {env.bin_level}"
    assert r2 == 8.0, f"Expected +8, got {r2}"
    assert info2.get("found") is True

    # Search 3: full → full (penalty)
    s3, r3, _, _, info3 = env.step(env.SEARCH)
    assert env.bin_level == env.FULL, f"Expected FULL, got {env.bin_level}"
    assert r3 == -2.0, f"Expected -2, got {r3}"
    assert info3.get("bin_already_full") is True


# ──────────────────────────────────────────────
# Test 8: terminal success (bin=full at A)
# ──────────────────────────────────────────────
def test_terminal_success_bin_full_at_A(env):
    """When bin=full and area=A, episode ends with success (+20)."""
    env.reset(seed=0)
    env.set_state(0, 3, 2)  # area=A, battery=3, bin=full

    # wait keeps area=A and doesn't use battery
    s_next, r, terminated, truncated, info = env.step(env.WAIT)
    assert terminated is True
    assert info.get("success") is True
    # wait reward = -0.5, success bonus = +20 → total = 19.5
    assert r == 19.5, f"Expected 19.5 (-0.5 + 20), got {r}"


# ──────────────────────────────────────────────
# Test 9: success priority over battery_dead
# ──────────────────────────────────────────────
def test_success_priority_over_battery_dead(env):
    """When move_left from B to A with bin=full and battery=1:
    area→A, battery→0, bin=full.
    SUCCESS takes priority: reward = -1 + 20 = 19, info['success']=True."""
    env.reset(seed=0)
    env.set_state(1, 1, 2)  # area=B, battery=1, bin=full

    s_next, r, terminated, truncated, info = env.step(env.MOVE_LEFT)
    assert terminated is True
    assert r == 19.0, f"Expected 19 (-1 + 20), got {r}"
    assert info.get("success") is True
    assert info.get("battery_dead") is not True, \
        "battery_dead should NOT be set when success takes priority"


# ──────────────────────────────────────────────
# Test 10: seed reproducibility
# ──────────────────────────────────────────────
def test_seed_reproducibility(env):
    """Same seed + same actions → same rewards and states."""
    actions = [0, 2, 0, 0, 1, 0]  # search, right, search, search, left, search

    # Run 1
    env.reset(seed=42)
    results1 = []
    for a in actions:
        s_next, r, terminated, truncated, info = env.step(a)
        results1.append((s_next, r, terminated, truncated))
        if terminated or truncated:
            break

    # Run 2
    env.reset(seed=42)
    results2 = []
    for a in actions:
        s_next, r, terminated, truncated, info = env.step(a)
        results2.append((s_next, r, terminated, truncated))
        if terminated or truncated:
            break

    assert results1 == results2, \
        f"Results differ!\nRun1: {results1}\nRun2: {results2}"


# ──────────────────────────────────────────────
# Test 11: search probability
# ──────────────────────────────────────────────
def test_search_probability(env):
    """At area C (prob=0.7), over 2000 searches, success rate ≈ 0.7 ± 0.05."""
    n_trials = 2000
    successes = 0

    for i in range(n_trials):
        env.reset(seed=i * 7)  # Different seed each time
        env.set_state(2, 4, 0)  # area=C, battery=4, bin=empty
        _, r, _, _, info = env.step(env.SEARCH)
        if info.get("found", False):
            successes += 1

    rate = successes / n_trials
    assert abs(rate - 0.7) < 0.05, \
        f"Search success rate at C: {rate:.3f}, expected ~0.7 ± 0.05"


# ──────────────────────────────────────────────
# Test 12: search when bin full penalty
# ──────────────────────────────────────────────
def test_search_bin_full_penalty(env):
    """Search when bin=full: battery-=1, bin stays full, reward=-2."""
    env.reset(seed=0)
    env.set_state(2, 3, 2)  # area=C, battery=3, bin=full

    s_next, r, terminated, truncated, info = env.step(env.SEARCH)
    assert env.battery == 2, f"Expected battery 2, got {env.battery}"
    assert env.bin_level == env.FULL, "Bin should stay FULL"
    assert r == -2.0, f"Expected -2, got {r}"
    assert info.get("bin_already_full") is True
    # Should not be terminated (not at A)
    assert terminated is False


# ──────────────────────────────────────────────
# Test 13: search at A always fails (SEARCH_PROB['A'] == 0.0)
# ──────────────────────────────────────────────
def test_search_at_A_always_fails(env):
    """Area A is a charging/return station — search can never find material.

    Expected outcomes regardless of seed:
      - battery decreases from 4 to 3
      - bin_level stays empty (== 0)
      - reward == -1  (search cost, no find bonus)
      - info['found'] is False
      - terminated is False
    """
    for seed in range(200):
        env.reset(seed=seed)
        env.set_state(0, 4, 0)  # area=A, battery=4, bin=empty
        _, r, terminated, truncated, info = env.step(env.SEARCH)
        assert env.battery == 3, \
            f"seed={seed}: battery should drop 4→3, got {env.battery}"
        assert env.bin_level == env.EMPTY, \
            f"seed={seed}: bin should stay empty, got {env.bin_level}"
        assert r == -1.0, \
            f"seed={seed}: reward should be -1 (failed search), got {r}"
        assert info.get("found") is False, \
            f"seed={seed}: info['found'] should be False, got {info.get('found')}"
        assert terminated is False, \
            f"seed={seed}: episode should not terminate, got terminated={terminated}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

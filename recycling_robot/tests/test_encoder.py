"""
test_encoder.py — Tests for state encoding/decoding.

Tests:
  - Round-trip for all 60 states
  - No collision: different states → different encodings
  - encode(0, 4, 0) == 12
  - All encodings in range [0, 59]
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv


@pytest.fixture
def env():
    return RecyclingEnv()


def test_encode_decode_all_states(env):
    """Round-trip encode→decode for all 60 valid states."""
    count = 0
    for area_idx in range(4):
        for battery in range(5):
            for bin_level in range(3):
                encoded = env.encode_state(area_idx, battery, bin_level)
                decoded = env.decode_state(encoded)
                assert decoded == (area_idx, battery, bin_level), \
                    f"Failed for ({area_idx}, {battery}, {bin_level}) → {encoded} → {decoded}"
                count += 1
    assert count == 60, f"Expected 60 states, tested {count}"


def test_no_collision(env):
    """All 60 states must have unique encodings."""
    encodings = set()
    for area_idx in range(4):
        for battery in range(5):
            for bin_level in range(3):
                encoded = env.encode_state(area_idx, battery, bin_level)
                assert encoded not in encodings, \
                    f"Collision at ({area_idx}, {battery}, {bin_level}) → {encoded}"
                encodings.add(encoded)
    assert len(encodings) == 60


def test_initial_state_encoding(env):
    """encode(0, 4, 0) must equal 12."""
    assert env.encode_state(0, 4, 0) == 12


def test_encoding_range(env):
    """All encodings must be in [0, 59]."""
    for area_idx in range(4):
        for battery in range(5):
            for bin_level in range(3):
                encoded = env.encode_state(area_idx, battery, bin_level)
                assert 0 <= encoded <= 59, \
                    f"Encoding {encoded} out of range for ({area_idx}, {battery}, {bin_level})"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

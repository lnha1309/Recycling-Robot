"""
recycling_env.py — Recycling Robot Environment with Battery and Search Areas.

Robot navigates 4 areas (A-B-C-D) linearly to collect recyclable materials.
Each episode: start at A (battery=4, bin=empty) → fill bin → return to A.

Area roles:
  A: Trạm sạc và điểm hoàn thành nhiệm vụ — xác suất tìm vật liệu = 0.0
  B: Khu vực tìm kiếm — xác suất = 0.5
  C: Khu vực tìm kiếm (mật độ cao nhất) — xác suất = 0.7
  D: Khu vực tìm kiếm — xác suất = 0.4

State space: (area, battery, bin_level) → 4 × 5 × 3 = 60 states
Action space: search(0), move_left(1), move_right(2), wait(3), recharge(4)
"""

import numpy as np
from .base_env import BaseEnv


class RecyclingEnv(BaseEnv):
    """Tabular environment for the Recycling Robot problem."""

    # --- Area layout (linear: A ↔ B ↔ C ↔ D) ---
    AREAS = ['A', 'B', 'C', 'D']
    # A = trạm sạc / điểm hoàn thành, KHÔNG phải khu vực tìm kiếm (prob=0.0)
    # B, C, D là khu vực tìm kiếm với xác suất 0.5, 0.7, 0.4
    SEARCH_PROB = {'A': 0.0, 'B': 0.5, 'C': 0.7, 'D': 0.4}
    MAX_BATTERY = 4
    MAX_STEPS = 200  # truncated if exceeded

    # --- Action indices ---
    SEARCH = 0
    MOVE_LEFT = 1
    MOVE_RIGHT = 2
    WAIT = 3
    RECHARGE = 4

    ACTION_NAMES = ['search', 'move_left', 'move_right', 'wait', 'recharge']

    # --- Bin level constants ---
    EMPTY = 0
    HALF = 1
    FULL = 2
    BIN_NAMES = ['empty', 'half', 'full']

    # --- State / action space sizes ---
    N_STATES = 60
    N_ACTIONS = 5

    def __init__(self):
        self.area_idx = 0        # A=0, B=1, C=2, D=3
        self.battery = 4
        self.bin_level = 0       # EMPTY
        self.step_count = 0
        self.rng = np.random.default_rng(seed=None)

    # ──────────────────────────────────────────────
    # reset
    # ──────────────────────────────────────────────
    def reset(self, seed=None):
        """Reset to fixed start: area=A, battery=4, bin=empty.

        Seed only controls internal RNG for search randomness,
        NOT the starting state.

        Returns:
            state_int: encode(0, 4, 0) = 12
        """
        self.area_idx = 0
        self.battery = self.MAX_BATTERY
        self.bin_level = self.EMPTY
        self.step_count = 0
        self.rng = np.random.default_rng(seed=seed)
        return self.encode_state(self.area_idx, self.battery, self.bin_level)

    # ──────────────────────────────────────────────
    # step
    # ──────────────────────────────────────────────
    def step(self, action):
        """Execute one action.

        Processing order:
          1. Check validity → invalid: reward=-4, no state change
          2. Execute valid action (update state, compute base reward)
          3. Check terminal: SUCCESS first, then BATTERY_DEAD
          4. Check truncation (step count ≥ MAX_STEPS)

        Returns:
            (next_state_int, reward, terminated, truncated, info)
        """
        info = {}
        terminated = False
        truncated = False

        valid_actions = self.get_valid_actions(
            self.encode_state(self.area_idx, self.battery, self.bin_level)
        )

        # ── 1. Invalid action check ──
        if action not in valid_actions:
            reward = -4.0
            state_int = self.encode_state(
                self.area_idx, self.battery, self.bin_level
            )
            self.step_count += 1
            # Check truncation even for invalid actions
            if self.step_count >= self.MAX_STEPS:
                truncated = True
            return state_int, reward, terminated, truncated, info

        # ── 2. Execute valid action ──
        reward = 0.0
        self.step_count += 1

        if action == self.SEARCH:
            self.battery -= 1
            area_name = self.AREAS[self.area_idx]

            if self.bin_level == self.FULL:
                # Search when bin is already full → penalty
                reward = -2.0
                info["bin_already_full"] = True
            else:
                # Attempt to find recyclable material
                if self.rng.random() < self.SEARCH_PROB[area_name]:
                    # Found material
                    self.bin_level += 1  # empty→half or half→full
                    reward = 8.0
                    info["found"] = True
                else:
                    # Search failed
                    reward = -1.0
                    info["found"] = False

        elif action == self.MOVE_LEFT:
            self.battery -= 1
            self.area_idx -= 1
            reward = -1.0

        elif action == self.MOVE_RIGHT:
            self.battery -= 1
            self.area_idx += 1
            reward = -1.0

        elif action == self.WAIT:
            # No battery cost
            reward = -0.5

        elif action == self.RECHARGE:
            # Only valid at A (checked above)
            self.battery = self.MAX_BATTERY
            reward = 1.0

        # ── 3. Terminal checks (SUCCESS first, then BATTERY_DEAD) ──

        # 3a. SUCCESS: bin full AND at area A
        if self.bin_level == self.FULL and self.area_idx == 0:
            reward += 20.0
            terminated = True
            info["success"] = True
            state_int = self.encode_state(
                self.area_idx, self.battery, self.bin_level
            )
            return state_int, reward, terminated, truncated, info

        # 3b. BATTERY DEAD: battery == 0 and not yet completed
        if self.battery == 0:
            reward += -30.0
            terminated = True
            info["battery_dead"] = True
            state_int = self.encode_state(
                self.area_idx, self.battery, self.bin_level
            )
            return state_int, reward, terminated, truncated, info

        # ── 4. Truncation check ──
        if self.step_count >= self.MAX_STEPS:
            truncated = True

        state_int = self.encode_state(
            self.area_idx, self.battery, self.bin_level
        )
        return state_int, reward, terminated, truncated, info

    # ──────────────────────────────────────────────
    # render
    # ──────────────────────────────────────────────
    def render(self):
        """Print human-readable state.

        Example: [ *A ]  B   C   D  | BAT ####. 4/4 | BIN half
        """
        import sys

        # Check if stdout supports unicode
        try:
            use_emoji = sys.stdout.encoding and sys.stdout.encoding.lower() in (
                'utf-8', 'utf8'
            )
        except Exception:
            use_emoji = False

        areas_str = ""
        robot_icon = "\U0001f916" if use_emoji else "*"
        bat_icon = "\U0001f50b" if use_emoji else "BAT"
        bin_icon = "\U0001f4e6" if use_emoji else "BIN"
        bar_full = "\u2588" if use_emoji else "#"
        bar_empty = "\u2591" if use_emoji else "."

        for i, name in enumerate(self.AREAS):
            if i == self.area_idx:
                areas_str += f"[ {robot_icon}{name} ] "
            else:
                areas_str += f" {name}  "

        battery_bar = bar_full * self.battery + bar_empty * (self.MAX_BATTERY - self.battery)
        bin_name = self.BIN_NAMES[self.bin_level]

        line = (
            f"{areas_str}"
            f"| {bat_icon} {battery_bar} {self.battery}/{self.MAX_BATTERY} "
            f"| {bin_icon} {bin_name}"
        )
        print(line)
        return line

    # ──────────────────────────────────────────────
    # encode / decode
    # ──────────────────────────────────────────────
    def encode_state(self, area_idx, battery, bin_level):
        """encode(area, battery, bin_level) = area*15 + battery*3 + bin_level"""
        return area_idx * 15 + battery * 3 + bin_level

    def decode_state(self, state_int):
        """Decode integer state into (area_idx, battery, bin_level)."""
        area_idx = state_int // 15
        battery = (state_int % 15) // 3
        bin_level = state_int % 3
        return area_idx, battery, bin_level

    # ──────────────────────────────────────────────
    # get_valid_actions
    # ──────────────────────────────────────────────
    def get_valid_actions(self, state_int):
        """Return list of valid action indices for the given state.

        - search (0):     always valid
        - move_left (1):  invalid when area == A (index 0)
        - move_right (2): invalid when area == D (index 3)
        - wait (3):       always valid
        - recharge (4):   only valid when area == A (index 0) AND battery < MAX
        """
        area_idx, battery, bin_level = self.decode_state(state_int)
        area_name = self.AREAS[area_idx]

        # search is only valid where there's actually something to find
        valid = [self.WAIT]
        if self.SEARCH_PROB[area_name] > 0.0:
            valid.append(self.SEARCH)

        if area_idx > 0:
            valid.append(self.MOVE_LEFT)
        if area_idx < 3:
            valid.append(self.MOVE_RIGHT)
        if area_idx == 0 and battery < self.MAX_BATTERY:
            valid.append(self.RECHARGE)

        return sorted(valid)

    # ──────────────────────────────────────────────
    # helpers
    # ──────────────────────────────────────────────
    def set_state(self, area_idx, battery, bin_level):
        """Directly set internal state (useful for testing)."""
        self.area_idx = area_idx
        self.battery = battery
        self.bin_level = bin_level

    def get_current_state_int(self):
        """Return the current encoded state."""
        return self.encode_state(self.area_idx, self.battery, self.bin_level)

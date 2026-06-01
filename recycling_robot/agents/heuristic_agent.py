"""
heuristic_agent.py — Heuristic Agent for Recycling Robot.

Strategy: safe cycling between A (recharge) and B (search, p=0.5).

Safe cycle (1 search per trip):
  A(bat=4) → move_right → B(bat=3) → search → B(bat=2) → move_left → A(bat=1) → recharge → A(bat=4)

  - If search succeeds: empty→half or half→full
  - When bin=full at B: move_left immediately to A for success bonus
  
Key insight: if bin=full, can move from B to A even with bat=1→0
because success priority means battery_dead is NOT triggered.

This is intentionally simple — the RL agents should outperform it.
"""


class HeuristicAgent:
    """Agent using hand-crafted priority rules."""

    def __init__(self):
        self.name = "Heuristic"

    def select_action(self, state, valid_actions, eval_mode=False):
        """Select action using heuristic priority rules.

        The safe strategy:
        - At A: recharge if battery < 4, then move_right
        - At B with battery >= 3: search (need 2 for return after search)
        - At B with battery < 3: move_left (return to A)
        - At B with bin=full: move_left (head home for success)
        - If somehow at C or D: move_left

        Args:
            state: Current encoded state integer.
            valid_actions: List of valid action indices.
            eval_mode: Ignored for heuristic agent.

        Returns:
            action: Selected action index based on rules.
        """
        # Decode state
        area_idx = state // 15
        battery = (state % 15) // 3
        bin_level = state % 3

        # Constants
        SEARCH = 0
        MOVE_LEFT = 1
        MOVE_RIGHT = 2
        RECHARGE = 4
        FULL = 2

        # ── At area A ──
        if area_idx == 0:
            # If bin is full at A → wait to trigger success
            # (success check happens after action)
            if bin_level == FULL:
                # Any action that keeps us at A triggers success
                # wait is safe (no battery cost)
                return 3  # WAIT

            # Recharge if battery not full
            if battery < 4 and RECHARGE in valid_actions:
                return RECHARGE

            # Battery full → head to B
            return MOVE_RIGHT

        # ── At area B ──
        if area_idx == 1:
            # If bin is full → head home (success!)
            if bin_level == FULL:
                return MOVE_LEFT

            # Safe to search: need battery >= 3
            # (1 for search, 1 for move_left, arrive at A with bat >= 1)
            if battery >= 3:
                return SEARCH

            # Not safe to search → return to A
            return MOVE_LEFT

        # ── At area C or D → head back ──
        return MOVE_LEFT

    def update(self, *args, **kwargs):
        """No-op: heuristic agent does not learn."""
        pass

    def decay_epsilon(self):
        """No-op: heuristic agent has no epsilon."""
        pass

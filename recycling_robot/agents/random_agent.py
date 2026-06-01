"""
random_agent.py — Random Agent for Recycling Robot.

Selects uniformly at random from valid actions only.
Never selects an invalid action.
"""

import numpy as np


class RandomAgent:
    """Agent that chooses uniformly at random from valid actions."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed=seed)
        self.name = "Random"

    def select_action(self, state, valid_actions, eval_mode=False):
        """Select a random valid action.

        Args:
            state: Current encoded state (unused).
            valid_actions: List of valid action indices.
            eval_mode: Ignored for random agent.

        Returns:
            action: Randomly chosen valid action index.
        """
        return self.rng.choice(valid_actions)

    def update(self, *args, **kwargs):
        """No-op: random agent does not learn."""
        pass

    def decay_epsilon(self):
        """No-op: random agent has no epsilon."""
        pass

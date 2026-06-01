"""
base_env.py — Abstract Base Class for Recycling Robot Environments.

Defines the interface that all environment implementations must follow.
"""

from abc import ABC, abstractmethod


class BaseEnv(ABC):
    """Abstract base class for tabular RL environments."""

    @abstractmethod
    def reset(self, seed=None):
        """Reset the environment and return the initial encoded state.

        Args:
            seed: Optional random seed for reproducibility.
                  Controls internal RNG (e.g., search outcomes),
                  NOT the starting state.

        Returns:
            state_int: Integer-encoded initial state.
        """
        ...

    @abstractmethod
    def step(self, action):
        """Execute one action in the environment.

        Args:
            action: Integer action index.

        Returns:
            Tuple of (next_state_int, reward, terminated, truncated, info).
        """
        ...

    @abstractmethod
    def render(self):
        """Print a human-readable representation of the current state."""
        ...

    @abstractmethod
    def encode_state(self, *args):
        """Encode a tuple of state variables into a single integer.

        Returns:
            state_int: Integer-encoded state.
        """
        ...

    @abstractmethod
    def decode_state(self, state_int):
        """Decode an integer state into its component variables.

        Args:
            state_int: Integer-encoded state.

        Returns:
            Tuple of state variables.
        """
        ...

    @abstractmethod
    def get_valid_actions(self, state_int):
        """Return a list of valid action indices for the given state.

        Args:
            state_int: Integer-encoded state.

        Returns:
            List of valid action integers.
        """
        ...

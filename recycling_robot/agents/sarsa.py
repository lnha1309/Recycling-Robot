"""
sarsa.py — SARSA Agent (On-Policy TD Control).

Uses epsilon-greedy exploration over valid actions only.
Update rule: Q(s,a) += alpha * (r + gamma * Q(s', a_next) - Q(s, a))
Terminal: target = r (no bootstrapping).

Key difference from Q-Learning: uses the ACTUAL next action a_next
(chosen by the policy) instead of max over next actions.
"""

import numpy as np


class SARSAAgent:
    """On-policy SARSA agent with epsilon-greedy exploration."""

    def __init__(self, n_states=60, n_actions=5,
                 alpha=0.1, gamma=0.97,
                 epsilon_start=1.0, epsilon_end=0.05,
                 epsilon_decay=0.995):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.Q = np.zeros((n_states, n_actions))
        self.name = "SARSA"
        self.rng = np.random.default_rng(seed=None)

    def set_seed(self, seed):
        """Set RNG seed for reproducibility."""
        self.rng = np.random.default_rng(seed=seed)

    def select_action(self, state, valid_actions, eval_mode=False):
        """Epsilon-greedy action selection over valid actions only.

        Args:
            state: Current encoded state integer.
            valid_actions: List of valid action indices.
            eval_mode: If True, epsilon=0 (always greedy).

        Returns:
            action: Selected action index.
        """
        if not eval_mode and self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)
        else:
            q_values = self.Q[state, valid_actions]
            max_q = np.max(q_values)
            best_actions = [a for a, q in zip(valid_actions, q_values)
                           if q == max_q]
            return self.rng.choice(best_actions)

    def update(self, s, a, r, s_next, a_next, done):
        """SARSA update (on-policy).

        If done:   target = r
        Else:      target = r + gamma * Q(s', a_next)

        Q(s, a) += alpha * (target - Q(s, a))

        Args:
            s: Current state (int).
            a: Action taken (int).
            r: Reward received (float).
            s_next: Next state (int).
            a_next: Next action actually chosen (int).
            done: Whether episode terminated or truncated.
        """
        if done:
            target = r
        else:
            target = r + self.gamma * self.Q[s_next, a_next]

        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def decay_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_end,
                          self.epsilon * self.epsilon_decay)

    def reset_epsilon(self):
        """Reset epsilon to initial value."""
        self.epsilon = self.epsilon_start

    def print_qtable(self, env):
        """Print Q-table in readable format grouped by (area, battery, bin_level)."""
        print("\n" + "=" * 80)
        print("Q-TABLE (SARSA)")
        print("=" * 80)
        for s in range(self.n_states):
            area_idx, battery, bin_level = env.decode_state(s)
            area_name = env.AREAS[area_idx]
            bin_name = env.BIN_NAMES[bin_level]

            q_strs = []
            for a in range(self.n_actions):
                action_name = env.ACTION_NAMES[a]
                q_strs.append(f"{action_name}={self.Q[s, a]:7.2f}")

            print(f"  State ({area_name}, bat={battery}, bin={bin_name:5s}): "
                  f"{', '.join(q_strs)}")
        print("=" * 80 + "\n")

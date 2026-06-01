"""
q_learning.py — Q-Learning Agent (Off-Policy TD Control).

Uses epsilon-greedy exploration over valid actions only.
Update rule: Q(s,a) += alpha * (r + gamma * max_{a' in valid} Q(s',a') - Q(s,a))
Terminal: target = r (no bootstrapping).
"""

import numpy as np


class QLearningAgent:
    """Off-policy Q-Learning agent with epsilon-greedy exploration."""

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
        self.name = "Q-Learning"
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
            # Explore: random valid action
            return self.rng.choice(valid_actions)
        else:
            # Exploit: greedy over valid actions
            q_values = self.Q[state, valid_actions]
            # Break ties randomly
            max_q = np.max(q_values)
            best_actions = [a for a, q in zip(valid_actions, q_values)
                           if q == max_q]
            return self.rng.choice(best_actions)

    def update(self, s, a, r, s_next, done, valid_next_actions):
        """Q-Learning update (off-policy).

        If done:   target = r
        Else:      target = r + gamma * max_{a' in valid_next} Q(s', a')

        Q(s, a) += alpha * (target - Q(s, a))

        Args:
            s: Current state (int).
            a: Action taken (int).
            r: Reward received (float).
            s_next: Next state (int).
            done: Whether episode terminated or truncated.
            valid_next_actions: Valid actions at s_next.
        """
        if done:
            target = r
        else:
            max_q_next = np.max(self.Q[s_next, valid_next_actions])
            target = r + self.gamma * max_q_next

        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def decay_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_end,
                          self.epsilon * self.epsilon_decay)

    def reset_epsilon(self):
        """Reset epsilon to initial value."""
        self.epsilon = self.epsilon_start

    def print_qtable(self, env):
        """Print Q-table in readable format grouped by (area, battery, bin_level).

        Example line:
          State (A, bat=4, bin=empty): search=1.23, move_left=-4.00, ...
        """
        print("\n" + "=" * 80)
        print("Q-TABLE")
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

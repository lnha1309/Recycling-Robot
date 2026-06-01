"""
train.py — Training script for Q-Learning and SARSA agents.

Loads config from configs.yaml, trains each agent for n_episodes,
logs rewards per episode, saves Q-tables as .npy files, and prints
the final Q-table.
"""

import os
import sys
import yaml
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv
from recycling_robot.agents.q_learning import QLearningAgent
from recycling_robot.agents.sarsa import SARSAAgent


def load_config():
    """Load configuration from configs.yaml."""
    config_path = os.path.join(os.path.dirname(__file__), 'configs.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train_q_learning(env, config, seed=0, verbose=True):
    """Train Q-Learning agent.

    Args:
        env: RecyclingEnv instance.
        config: Dict with hyperparameters.
        seed: Random seed for reproducibility.
        verbose: Whether to print progress.

    Returns:
        agent: Trained QLearningAgent.
        rewards_log: List of total rewards per episode.
        epsilon_log: List of epsilon values per episode.
    """
    cfg = config['q_learning']
    agent = QLearningAgent(
        n_states=env.N_STATES,
        n_actions=env.N_ACTIONS,
        alpha=cfg['alpha'],
        gamma=cfg['gamma'],
        epsilon_start=cfg['epsilon_start'],
        epsilon_end=cfg['epsilon_end'],
        epsilon_decay=cfg['epsilon_decay']
    )
    agent.set_seed(seed)

    n_episodes = cfg['n_episodes']
    rewards_log = []
    epsilon_log = []

    for ep in range(n_episodes):
        s = env.reset(seed=seed + ep * 1000)
        total_reward = 0.0
        done = False

        while not done:
            valid = env.get_valid_actions(s)
            a = agent.select_action(s, valid)
            s_next, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            valid_next = env.get_valid_actions(s_next)
            agent.update(s, a, r, s_next, done, valid_next)
            s = s_next
            total_reward += r

        agent.decay_epsilon()
        rewards_log.append(total_reward)
        epsilon_log.append(agent.epsilon)

        if verbose and (ep + 1) % 500 == 0:
            recent = np.mean(rewards_log[-50:])
            print(f"  [Q-Learning] Episode {ep+1}/{n_episodes} | "
                  f"Recent Avg: {recent:.2f} | Epsilon: {agent.epsilon:.4f}")

    return agent, rewards_log, epsilon_log


def train_sarsa(env, config, seed=0, verbose=True):
    """Train SARSA agent (on-policy).

    Uses the SARSA training pattern:
      s = reset(); a = select()
      while not done:
          s', r, done = step(a)
          a' = select(s')
          update(s, a, r, s', a', done)
          s, a = s', a'

    Args:
        env: RecyclingEnv instance.
        config: Dict with hyperparameters.
        seed: Random seed for reproducibility.
        verbose: Whether to print progress.

    Returns:
        agent: Trained SARSAAgent.
        rewards_log: List of total rewards per episode.
        epsilon_log: List of epsilon values per episode.
    """
    cfg = config['sarsa']
    agent = SARSAAgent(
        n_states=env.N_STATES,
        n_actions=env.N_ACTIONS,
        alpha=cfg['alpha'],
        gamma=cfg['gamma'],
        epsilon_start=cfg['epsilon_start'],
        epsilon_end=cfg['epsilon_end'],
        epsilon_decay=cfg['epsilon_decay']
    )
    agent.set_seed(seed)

    n_episodes = cfg['n_episodes']
    rewards_log = []
    epsilon_log = []

    for ep in range(n_episodes):
        s = env.reset(seed=seed + ep * 1000)
        valid = env.get_valid_actions(s)
        a = agent.select_action(s, valid)
        total_reward = 0.0
        done = False

        while not done:
            s_next, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            valid_next = env.get_valid_actions(s_next)
            a_next = agent.select_action(s_next, valid_next)
            agent.update(s, a, r, s_next, a_next, done)
            s, a = s_next, a_next
            total_reward += r
            if truncated:
                break

        agent.decay_epsilon()
        rewards_log.append(total_reward)
        epsilon_log.append(agent.epsilon)

        if verbose and (ep + 1) % 500 == 0:
            recent = np.mean(rewards_log[-50:])
            print(f"  [SARSA] Episode {ep+1}/{n_episodes} | "
                  f"Recent Avg: {recent:.2f} | Epsilon: {agent.epsilon:.4f}")

    return agent, rewards_log, epsilon_log


def save_qtable(agent, save_dir, name):
    """Save Q-table as .npy file."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}_qtable.npy")
    np.save(path, agent.Q)
    print(f"  Saved Q-table to {path}")
    return path


def main():
    """Main training pipeline."""
    config = load_config()
    env = RecyclingEnv()
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')

    print("=" * 60)
    print("TRAINING Q-LEARNING AGENT")
    print("=" * 60)
    q_agent, q_rewards, q_epsilons = train_q_learning(env, config, seed=42, verbose=True)
    save_qtable(q_agent, save_dir, "q_learning")
    q_agent.print_qtable(env)

    print("\n" + "=" * 60)
    print("TRAINING SARSA AGENT")
    print("=" * 60)
    sarsa_agent, sarsa_rewards, sarsa_epsilons = train_sarsa(env, config, seed=42, verbose=True)
    save_qtable(sarsa_agent, save_dir, "sarsa")
    sarsa_agent.print_qtable(env)

    # Save reward logs
    np.save(os.path.join(save_dir, "q_learning_rewards.npy"), q_rewards)
    np.save(os.path.join(save_dir, "sarsa_rewards.npy"), sarsa_rewards)
    np.save(os.path.join(save_dir, "q_learning_epsilons.npy"), q_epsilons)
    np.save(os.path.join(save_dir, "sarsa_epsilons.npy"), sarsa_epsilons)

    print("\nTraining complete! Reward logs and Q-tables saved.")


if __name__ == "__main__":
    main()

"""
evaluate.py — Evaluation script comparing 4 agents across 10 seeds.

For each seed (0-9):
  1. Train RL agents (Q-Learning, SARSA)
  2. Evaluate all 4 agents (Random, Heuristic, Q-Learning, SARSA)
     for 100 episodes each with eval_mode=True (epsilon=0)
  3. Collect metrics: total_reward, success_rate, battery_dead_rate, avg_steps

Output: comparison table with mean ± std across seeds.
"""

import os
import sys
import yaml
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv
from recycling_robot.agents.random_agent import RandomAgent
from recycling_robot.agents.heuristic_agent import HeuristicAgent
from recycling_robot.agents.q_learning import QLearningAgent
from recycling_robot.agents.sarsa import SARSAAgent
from recycling_robot.experiments.train import train_q_learning, train_sarsa, load_config


def evaluate_agent(env, agent, n_eval_episodes=100, seed_base=10000):
    """Evaluate an agent for n_eval_episodes with eval_mode=True.

    Args:
        env: RecyclingEnv instance.
        agent: Agent with select_action(state, valid_actions, eval_mode).
        n_eval_episodes: Number of evaluation episodes.
        seed_base: Base seed for evaluation episodes.

    Returns:
        dict with keys: rewards, successes, battery_deads, steps
    """
    rewards = []
    successes = []
    battery_deads = []
    steps = []

    for ep in range(n_eval_episodes):
        s = env.reset(seed=seed_base + ep)
        total_reward = 0.0
        done = False
        step_count = 0
        ep_success = False
        ep_battery_dead = False

        while not done:
            valid = env.get_valid_actions(s)
            a = agent.select_action(s, valid, eval_mode=True)
            s_next, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            total_reward += r
            step_count += 1
            s = s_next

            if info.get("success", False):
                ep_success = True
            if info.get("battery_dead", False):
                ep_battery_dead = True

        rewards.append(total_reward)
        successes.append(ep_success)
        battery_deads.append(ep_battery_dead)
        steps.append(step_count)

    return {
        'rewards': np.array(rewards),
        'successes': np.array(successes),
        'battery_deads': np.array(battery_deads),
        'steps': np.array(steps)
    }


def run_full_evaluation():
    """Run complete evaluation: 10 seeds × 4 agents × 100 eval episodes each."""
    config = load_config()
    eval_cfg = config['evaluation']
    n_seeds = eval_cfg['n_seeds']
    n_eval_episodes = eval_cfg['n_eval_episodes']

    # Collect results per agent across seeds
    agent_names = ['Random', 'Heuristic', 'Q-Learning', 'SARSA']
    all_results = {name: {'mean_rewards': [], 'success_rates': [],
                          'battery_dead_rates': [], 'avg_steps': []}
                   for name in agent_names}

    for seed in range(n_seeds):
        print(f"\n{'='*50}")
        print(f"Seed {seed}/{n_seeds - 1}")
        print(f"{'='*50}")

        env = RecyclingEnv()

        # --- Train RL agents for this seed ---
        print("  Training Q-Learning...")
        q_agent, _, _ = train_q_learning(env, config, seed=seed, verbose=False)

        print("  Training SARSA...")
        sarsa_agent, _, _ = train_sarsa(env, config, seed=seed, verbose=False)

        # --- Create all agents ---
        random_agent = RandomAgent(seed=seed + 9999)
        heuristic_agent = HeuristicAgent()

        agents = {
            'Random': random_agent,
            'Heuristic': heuristic_agent,
            'Q-Learning': q_agent,
            'SARSA': sarsa_agent
        }

        # --- Evaluate each agent ---
        for name, agent in agents.items():
            results = evaluate_agent(env, agent, n_eval_episodes,
                                     seed_base=seed * 10000 + 50000)

            mean_r = np.mean(results['rewards'])
            success_rate = np.mean(results['successes'])
            battery_dead_rate = np.mean(results['battery_deads'])
            avg_steps = np.mean(results['steps'])

            all_results[name]['mean_rewards'].append(mean_r)
            all_results[name]['success_rates'].append(success_rate)
            all_results[name]['battery_dead_rates'].append(battery_dead_rate)
            all_results[name]['avg_steps'].append(avg_steps)

            print(f"  {name:12s}: reward={mean_r:7.2f}, "
                  f"success={success_rate:.2%}, "
                  f"battery_dead={battery_dead_rate:.2%}, "
                  f"steps={avg_steps:.1f}")

    # ── Print final comparison table ──
    print("\n" + "=" * 85)
    print("FINAL COMPARISON (across 10 seeds)")
    print("=" * 85)
    print(f"{'Agent':<12} | {'Mean Reward +- Std':>20} | {'Success Rate':>13} | "
          f"{'Battery Dead':>13} | {'Avg Steps':>10}")
    print("-" * 85)

    for name in agent_names:
        r = all_results[name]['mean_rewards']
        s = all_results[name]['success_rates']
        b = all_results[name]['battery_dead_rates']
        st = all_results[name]['avg_steps']

        print(f"{name:<12} | {np.mean(r):8.2f} +- {np.std(r):5.2f}     | "
              f"{np.mean(s):11.2%}  | "
              f"{np.mean(b):11.2%}  | "
              f"{np.mean(st):8.1f}")

    print("=" * 85)

    return all_results


def main():
    results = run_full_evaluation()

    # Save results for visualization
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "eval_results.npy"), results)
    print(f"\nResults saved to {save_dir}")


if __name__ == "__main__":
    main()

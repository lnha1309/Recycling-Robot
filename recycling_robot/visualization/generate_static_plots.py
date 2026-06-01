"""
generate_static_plots.py — Script to generate and save all static figures from training/evaluation runs.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv
from recycling_robot.visualization.plots import learning_curve, compare_agents, policy_table, qtable_heatmap


class MockAgent:
    def __init__(self, name, q_table_path):
        self.name = name
        self.Q = np.load(q_table_path)

    def select_action(self, state, valid_actions, eval_mode=True):
        q_vals = self.Q[state, valid_actions]
        return valid_actions[np.argmax(q_vals)]


def main():
    figures_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures'))
    
    print(f"Generating static plots in: {figures_dir}")
    
    # 1. Learning Curves
    q_rewards_path = os.path.join(figures_dir, "q_learning_rewards.npy")
    sarsa_rewards_path = os.path.join(figures_dir, "sarsa_rewards.npy")
    
    if os.path.exists(q_rewards_path) and os.path.exists(sarsa_rewards_path):
        print("  Plotting learning curves...")
        q_rewards = np.load(q_rewards_path)
        sarsa_rewards = np.load(sarsa_rewards_path)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        learning_curve(q_rewards, window=50, title="Q-Learning Learning Curve (Seed 42)", 
                       label="Q-Learning", ax=axes[0])
        learning_curve(sarsa_rewards, window=50, title="SARSA Learning Curve (Seed 42)", 
                       label="SARSA", ax=axes[1])
        
        plt.tight_layout()
        lc_path = os.path.join(figures_dir, "learning_curves.png")
        plt.savefig(lc_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {lc_path}")
    else:
        print("  Warning: Training reward logs not found. Skip learning curves.")

    # 2. Agent Comparison Bar Chart
    eval_results_path = os.path.join(figures_dir, "eval_results.npy")
    if os.path.exists(eval_results_path):
        print("  Plotting agent comparison bar chart...")
        results_dict = np.load(eval_results_path, allow_pickle=True).item()
        
        # Plot comparison
        compare_agents(results_dict, save_path=os.path.join(figures_dir, "agent_comparison.png"))
    else:
        print("  Warning: Evaluation results not found. Skip agent comparison.")

    # 3. Policy Tables and Heatmaps
    env = RecyclingEnv()
    q_table_q = os.path.join(figures_dir, "q_learning_qtable.npy")
    q_table_sarsa = os.path.join(figures_dir, "sarsa_qtable.npy")
    
    for name, q_path in [("Q-Learning", q_table_q), ("SARSA", q_table_sarsa)]:
        if os.path.exists(q_path):
            print(f"  Plotting policy & heatmap for {name}...")
            agent = MockAgent(name, q_path)
            
            # Policy Table
            policy_table(agent, env, save_path=os.path.join(figures_dir, f"{name.lower().replace('-', '_')}_policy_table.png"))
            
            # Heatmaps for each bin level (empty, half, full)
            for bl in [0, 1, 2]:
                bin_name = env.BIN_NAMES[bl]
                qtable_heatmap(agent, env, bin_level=bl, 
                               save_path=os.path.join(figures_dir, f"{name.lower().replace('-', '_')}_heatmap_bin_{bin_name}.png"))
        else:
            print(f"  Warning: Q-table for {name} not found. Skip Q-table plots.")
            
    print("Static plots generation finished successfully!")


if __name__ == "__main__":
    main()

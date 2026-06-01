"""
plots.py — Visualization utilities for Recycling Robot experiments.

1. learning_curve: reward vs episode with smoothed line
2. compare_agents: bar chart comparing 4 agents
3. policy_table: grid showing best action per state
4. qtable_heatmap: heatmap of max Q-values
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures


def learning_curve(rewards, window=50, title="Learning Curve",
                   save_path=None, label=None, ax=None):
    """Plot reward per episode with smoothed rolling mean.

    Args:
        rewards: List/array of total rewards per episode.
        window: Rolling window size for smoothing.
        title: Plot title.
        save_path: If given, save figure to this path.
        label: Legend label for the smoothed line.
        ax: Matplotlib axes to plot on (creates new if None).
    """
    show_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))

    rewards = np.array(rewards)
    episodes = np.arange(len(rewards))

    # Raw rewards (faint)
    ax.plot(episodes, rewards, alpha=0.15, color='steelblue')

    # Smoothed rolling mean
    if len(rewards) >= window:
        smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax.plot(np.arange(window - 1, len(rewards)), smoothed,
                color='darkblue', linewidth=2, label=label or f"Smoothed (w={window})")
    else:
        ax.plot(episodes, rewards, color='darkblue', linewidth=2,
                label=label or "Reward")

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if save_path and show_fig:
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()

    return ax


def compare_agents(results_dict, save_path=None):
    """Bar chart comparing mean ± std total reward for 4 agents.

    Args:
        results_dict: Dict with agent_name → dict containing 'mean_rewards' list.
        save_path: If given, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    names = list(results_dict.keys())
    means = [np.mean(results_dict[n]['mean_rewards']) for n in names]
    stds = [np.std(results_dict[n]['mean_rewards']) for n in names]

    colors = ['#e74c3c', '#f39c12', '#2ecc71', '#3498db']
    bars = ax.bar(names, means, yerr=stds, capsize=8, color=colors[:len(names)],
                  edgecolor='black', linewidth=0.8, alpha=0.85)

    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.5,
                f'{mean:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax.set_ylabel("Mean Total Reward", fontsize=12)
    ax.set_title("Agent Comparison (10 seeds)", fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)

    if save_path:
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()

    return fig, ax


def policy_table(agent, env, save_path=None):
    """Visualize greedy policy as a table.

    Rows: (area, battery)
    Columns: bin_level {empty, half, full}
    Cell: name of greedy action.

    Args:
        agent: Agent with select_action(state, valid_actions, eval_mode=True).
        env: RecyclingEnv instance.
        save_path: If given, save figure to this path.
    """
    areas = env.AREAS
    batteries = range(env.MAX_BATTERY + 1)
    bin_levels = [env.EMPTY, env.HALF, env.FULL]
    bin_names = ['empty', 'half', 'full']

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.axis('off')

    # Build table data
    col_labels = bin_names
    row_labels = []
    cell_data = []

    for area_idx, area_name in enumerate(areas):
        for bat in batteries:
            row_labels.append(f"{area_name}, bat={bat}")
            row = []
            for bl in bin_levels:
                s = env.encode_state(area_idx, bat, bl)
                valid = env.get_valid_actions(s)
                action = agent.select_action(s, valid, eval_mode=True)
                row.append(env.ACTION_NAMES[action])
            cell_data.append(row)

    # Color mapping for actions
    action_colors = {
        'search': '#b3e5fc',
        'move_left': '#ffccbc',
        'move_right': '#c8e6c9',
        'wait': '#fff9c4',
        'recharge': '#d1c4e9',
    }

    table = ax.table(cellText=cell_data, rowLabels=row_labels,
                     colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)

    # Color cells by action
    for i, row in enumerate(cell_data):
        for j, action_name in enumerate(row):
            color = action_colors.get(action_name, '#ffffff')
            table[i + 1, j].set_facecolor(color)

    ax.set_title(f"Policy Table — {getattr(agent, 'name', 'Agent')}",
                 fontsize=14, fontweight='bold', pad=20)

    if save_path:
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()

    return fig, ax


def qtable_heatmap(agent, env, bin_level=0, save_path=None):
    """Heatmap of max Q-value by area × battery for a fixed bin_level.

    Args:
        agent: Agent with Q attribute (numpy array).
        env: RecyclingEnv instance.
        bin_level: 0=empty, 1=half, 2=full.
        save_path: If given, save figure to this path.
    """
    areas = env.AREAS
    batteries = list(range(env.MAX_BATTERY + 1))

    # Build value matrix: rows=battery (high to low), cols=area
    value_matrix = np.zeros((len(batteries), len(areas)))

    for a_idx, area_name in enumerate(areas):
        for b_idx, bat in enumerate(batteries):
            s = env.encode_state(a_idx, bat, bin_level)
            valid = env.get_valid_actions(s)
            max_q = np.max(agent.Q[s, valid])
            value_matrix[b_idx, a_idx] = max_q

    # Flip so high battery is at top
    value_matrix = value_matrix[::-1]
    battery_labels = [str(b) for b in reversed(batteries)]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(value_matrix, cmap='RdYlGn', aspect='auto')

    ax.set_xticks(range(len(areas)))
    ax.set_xticklabels(areas, fontsize=12)
    ax.set_yticks(range(len(batteries)))
    ax.set_yticklabels(battery_labels, fontsize=12)
    ax.set_xlabel("Area", fontsize=12)
    ax.set_ylabel("Battery Level", fontsize=12)

    bin_name = env.BIN_NAMES[bin_level]
    ax.set_title(f"Max Q-Value Heatmap (bin={bin_name}) — {getattr(agent, 'name', 'Agent')}",
                 fontsize=13, fontweight='bold')

    # Add value annotations
    for i in range(len(batteries)):
        for j in range(len(areas)):
            ax.text(j, i, f"{value_matrix[i, j]:.1f}",
                    ha='center', va='center', fontsize=9,
                    color='black' if abs(value_matrix[i, j]) < 15 else 'white')

    plt.colorbar(im, ax=ax, label="Max Q-value")

    if save_path:
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()

    return fig, ax

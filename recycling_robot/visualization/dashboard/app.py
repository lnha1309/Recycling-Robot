"""
app.py — Streamlit Dashboard for Recycling Robot.

Three tabs:
  Tab 1: Simulation — interactive robot animation with step/auto-play/reset
  Tab 2: Q-Table & Policy — Q-values, policy table, heatmap
  Tab 3: Learning Curves — training curves, battery dead rate, agent comparison
"""

import os
import sys
import time
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from recycling_robot.envs.recycling_env import RecyclingEnv
from recycling_robot.agents.random_agent import RandomAgent
from recycling_robot.agents.heuristic_agent import HeuristicAgent
from recycling_robot.agents.q_learning import QLearningAgent
from recycling_robot.agents.sarsa import SARSAAgent
from recycling_robot.experiments.train import train_q_learning, train_sarsa, load_config


# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Recycling Robot RL",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# Premium Theme Config & CSS (Light Mode Only)
# ─────────────────────────────────────────
st.session_state.theme = 'light'

# Beautiful, premium Light theme
bg_app = "linear-gradient(135deg, #f4f6f9 0%, #eef1f6 50%, #f4f6f9 100%)"
bg_sidebar = "linear-gradient(180deg, #ffffff 0%, #eef1f6 100%)"
border_color = "#d0d7de"
text_primary = "#24292f"
text_secondary = "#57606a"
text_muted = "#6e7781"
text_white = "#ffffff"  # Still white text for active elements/badges
bg_card = "linear-gradient(135deg, #ffffff, #f6f8fa)"
bg_cell = "#ffffff"
bg_cell_active = "linear-gradient(135deg, #10b981, #059669)"
bg_cell_charging = "linear-gradient(135deg, #ffedd5, #fff7ed)"
bg_path_trace = "#f6f8fa"
bg_path_node = "#ffffff"
bg_widget = "#ffffff"
border_widget = "#d0d7de"
bg_dropdown = "#ffffff"
bg_dropdown_hover = "#f6f8fa"
bg_sidebar_sec = "rgba(0,0,0,0.02)"
hero_header_bg = "linear-gradient(135deg, #e0f2fe 0%, #dbeafe 50%, #eff6ff 100%)"
hero_title_gradient = "linear-gradient(90deg, #0284c7, #2563eb, #7c3aed)"
success_box_bg = "rgba(22, 163, 74, 0.08)"
success_box_border = "rgba(22, 163, 74, 0.3)"
info_box_bg = "rgba(2, 132, 199, 0.08)"
info_box_border = "rgba(2, 132, 199, 0.3)"
info_box_text = "#0284c7"
text_accent = "#0969da"
text_warning = "#c2410c"
text_success = "#16a34a"
text_danger = "#d32f2f"

st.markdown(f"""
<style>
    /* ── CSS Variables ── */
    :root {{
        --bg-app: {bg_app};
        --bg-sidebar: {bg_sidebar};
        --border-color: {border_color};
        --text-primary: {text_primary};
        --text-secondary: {text_secondary};
        --text-muted: {text_muted};
        --text-white: {text_white};
        --bg-card: {bg_card};
        --bg-cell: {bg_cell};
        --bg-cell-active: {bg_cell_active};
        --bg-cell-charging: {bg_cell_charging};
        --bg-path-trace: {bg_path_trace};
        --bg-path-node: {bg_path_node};
        --bg-widget: {bg_widget};
        --border-widget: {border_widget};
        --bg-dropdown: {bg_dropdown};
        --bg-dropdown-hover: {bg_dropdown_hover};
        --bg-sidebar-sec: {bg_sidebar_sec};
        --hero-header-bg: {hero_header_bg};
        --hero-title-gradient: {hero_title_gradient};
        --success-box-bg: {success_box_bg};
        --success-box-border: {success_box_border};
        --info-box-bg: {info_box_bg};
        --info-box-border: {info_box_border};
        --info-box-text: {info_box_text};
        --text-accent: {text_accent};
        --text-warning: {text_warning};
        --text-success: {text_success};
        --text-danger: {text_danger};
    }}

    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    /* ── Hide Streamlit default chrome ── */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* ── App background ── */
    .stApp {{
        background: var(--bg-app);
    }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background: var(--bg-sidebar);
        border-right: 1px solid var(--border-color);
    }}
    [data-testid="stSidebar"] * {{
        color: var(--text-primary) !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-top: 1px solid var(--border-color) !important;
    }}

    /* ── Hero header ── */
    .hero-header {{
        background: var(--hero-header-bg);
        border: 1px solid var(--border-color);
        border-radius: 20px;
        padding: 28px 36px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }}
    .hero-header::before {{
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(0,210,100,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }}
    .hero-title {{
        font-size: 28px;
        font-weight: 800;
        background: var(--hero-title-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0 0 6px 0;
    }}
    .hero-subtitle {{
        color: var(--text-secondary);
        font-size: 14px;
        margin: 0;
        font-weight: 400;
    }}
    .hero-badge {{
        display: inline-block;
        background: rgba(0, 210, 106, 0.15);
        border: 1px solid rgba(0, 210, 106, 0.4);
        color: #00d26a;
        font-size: 11px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 20px;
        margin-top: 10px;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }}

    /* ── Tab bar ── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
        background: var(--bg-widget);
        border-radius: 12px;
        padding: 6px;
        border: 1px solid var(--border-color);
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 44px;
        background: transparent;
        border-radius: 8px;
        padding: 8px 24px;
        font-weight: 600;
        font-size: 13px;
        color: var(--text-secondary);
        border: none;
        transition: all 0.2s ease;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
        color: var(--text-white) !important;
        box-shadow: 0 4px 15px rgba(31, 111, 235, 0.35);
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        display: none;
    }}
    .stTabs [data-baseweb="tab-border"] {{
        display: none;
    }}

    /* ── Section heading ── */
    .section-title {{
        font-size: 18px;
        font-weight: 700;
        color: var(--text-primary);
        margin: 20px 0 12px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .section-title::after {{
        content: '';
        flex: 1;
        height: 1px;
        background: linear-gradient(90deg, var(--border-color), transparent);
        margin-left: 12px;
    }}

    /* ── Metric cards ── */
    .metric-card {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 18px 20px;
        text-align: center;
        transition: border-color 0.2s ease;
    }}
    .metric-card:hover {{ border-color: #388bfd; }}
    .metric-label {{
        font-size: 11px;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 6px;
    }}
    .metric-value {{
        font-size: 26px;
        font-weight: 800;
        color: var(--text-primary);
    }}
    .metric-sub {{
        font-size: 11px;
        color: var(--text-muted);
        margin-top: 4px;
    }}

    /* ── Robot grid ── */
    .robot-grid {{
        display: flex;
        justify-content: center;
        gap: 16px;
        margin: 20px 0 10px 0;
    }}
    .area-cell {{
        width: 140px;
        height: 140px;
        border: 2px solid var(--border-color);
        border-radius: 18px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: var(--bg-cell);
        color: var(--text-primary);
        transition: all 0.3s ease;
        position: relative;
    }}
    .area-cell:hover {{ border-color: #388bfd; }}
    .area-cell.active {{
        border-color: #00d26a;
        background: var(--bg-cell-active);
        box-shadow: 0 0 24px rgba(0, 210, 106, 0.3), inset 0 0 24px rgba(0, 210, 106, 0.05);
        transform: translateY(-4px) scale(1.04);
    }}
    .area-cell.charging {{
        border-color: #f0883e;
        background: var(--bg-cell-charging);
    }}
    .area-connector {{
        width: 32px;
        height: 2px;
        background: linear-gradient(90deg, var(--border-color), #388bfd, var(--border-color));
        border-radius: 2px;
        align-self: center;
        flex-shrink: 0;
    }}
    .grid-wrapper {{
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 0;
        margin: 20px 0 10px 0;
    }}

    /* ── Path trace ── */
    .path-trace {{
        display: flex;
        justify-content: flex-start;
        align-items: center;
        flex-wrap: nowrap;
        overflow-x: auto;
        gap: 4px;
        margin: 12px auto;
        padding: 10px 18px;
        background: var(--bg-path-trace);
        border: 1px solid var(--border-color);
        border-radius: 10px;
        max-width: 700px;
        font-size: 12px;
        font-family: 'JetBrains Mono', 'Courier New', monospace;
        color: var(--text-secondary);
        white-space: nowrap;
    }}
    .path-node {{
        background: var(--bg-path-node);
        color: #00d26a;
        padding: 2px 8px;
        border-radius: 5px;
        border: 1px solid var(--border-color);
        font-weight: 700;
        font-size: 12px;
    }}

    /* ── Status badges ── */
    .badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    .badge-green  {{ background: rgba(0,210,106,0.15); color: var(--text-success); border: 1px solid rgba(0,210,106,0.4); }}
    .badge-blue   {{ background: rgba(56,139,253,0.15); color: var(--text-accent); border: 1px solid rgba(56,139,253,0.4); }}
    .badge-orange {{ background: rgba(240,136,62,0.15); color: var(--text-warning); border: 1px solid rgba(240,136,62,0.4); }}
    .badge-red    {{ background: rgba(248,81,73,0.15); color: var(--text-danger); border: 1px solid rgba(248,81,73,0.4); }}
    .badge-purple {{ background: rgba(188,140,255,0.15); color: #bc8cff; border: 1px solid rgba(188,140,255,0.4); }}

    /* ── Info / warning boxes ── */
    .info-box {{
        background: var(--info-box-bg);
        border: 1px solid var(--info-box-border);
        border-radius: 10px;
        padding: 14px 18px;
        color: var(--info-box-text);
        font-size: 13px;
        margin: 10px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .success-box {{
        background: var(--success-box-bg);
        border: 1px solid var(--success-box-border);
        border-radius: 10px;
        padding: 14px 18px;
        color: var(--text-success);
        font-size: 13px;
        margin: 10px 0;
    }}

    /* ── Sidebar controls ── */
    .sidebar-section {{
        background: var(--bg-sidebar-sec);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 16px;
        margin: 12px 0;
    }}
    .sidebar-section-title {{
        font-size: 11px;
        font-weight: 700;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }}

    /* ── Dataframe ── */
    .stDataFrame {{
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid var(--border-color);
    }}

    /* ── Button overrides ── */
    .stButton > button {{
        background: var(--bg-widget);
        border: 1px solid var(--border-widget);
        color: var(--text-primary);
        border-radius: 10px;
        font-weight: 600;
        font-size: 13px;
        transition: all 0.2s ease;
    }}
    .stButton > button:hover {{
        background: var(--bg-dropdown-hover);
        border-color: var(--text-secondary);
        transform: translateY(-1px);
    }}

    /* ── Divider ── */
    hr {{
        border: none;
        border-top: 1px solid var(--border-color);
        margin: 16px 0;
    }}

    /* ── Select/slider ── */
    .stSelectbox label, .stSlider label, .stRadio label {{
        color: var(--text-secondary) !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    /* ── Selectbox input box ── */
    [data-testid="stSelectbox"] > div > div {{
        background: var(--bg-widget) !important;
        border: 1px solid var(--border-widget) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
    }}
    /* Text inside selectbox trigger */
    [data-testid="stSelectbox"] > div > div > div {{
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }}
    /* Dropdown arrow icon */
    [data-testid="stSelectbox"] svg {{
        fill: var(--text-secondary) !important;
    }}

    /* ── Dropdown list (popover) ── */
    [data-baseweb="popover"] {{
        background: var(--bg-dropdown) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        box-shadow: 0 8px 32px rgba(0,0,0,0.15) !important;
    }}
    /* Each option row */
    [data-baseweb="menu"] li {{
        background: var(--bg-dropdown) !important;
        color: var(--text-primary) !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        padding: 10px 14px !important;
        transition: background 0.15s ease !important;
    }}
    [data-baseweb="menu"] li:hover {{
        background: var(--bg-dropdown-hover) !important;
        color: var(--text-primary) !important;
    }}
    /* Selected / highlighted option */
    [data-baseweb="menu"] li[aria-selected="true"] {{
        background: rgba(56, 139, 253, 0.15) !important;
        color: #388bfd !important;
        font-weight: 700 !important;
    }}
    /* Option text span */
    [data-baseweb="menu"] li span {{
        color: inherit !important;
    }}

    /* ── Radio button labels (Q-Learning / SARSA options) ── */
    /* Option text next to each radio circle */
    [data-testid="stRadio"] label {{
        color: var(--text-primary) !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        cursor: pointer;
        user-select: none !important;
        -webkit-user-select: none !important;
        -moz-user-select: none !important;
        -ms-user-select: none !important;
    }}
    /* Ensure the text paragraph inside the label has a transparent background */
    [data-testid="stRadio"] label p {{
        background: transparent !important;
        background-color: transparent !important;
    }}
    /* Group title / question label */
    [data-testid="stRadio"] > label {{
        color: var(--text-secondary) !important;
        font-size: 11px !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }}
    /* Radio circle — unselected */
    [data-testid="stRadio"] input[type="radio"] + div {{
        border-color: var(--border-widget) !important;
    }}
    /* Hover state */
    [data-testid="stRadio"] label:hover {{
        color: var(--text-primary) !important;
    }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Pre-train loader
# ─────────────────────────────────────────
def _try_load_pretrained():
    """Try to load pre-trained Q-tables from reports/figures/ saved by train.py."""
    figures_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'reports', 'figures')
    figures_dir = os.path.normpath(figures_dir)

    q_path   = os.path.join(figures_dir, 'q_learning_qtable.npy')
    sar_path = os.path.join(figures_dir, 'sarsa_qtable.npy')
    qr_path  = os.path.join(figures_dir, 'q_learning_rewards.npy')
    sr_path  = os.path.join(figures_dir, 'sarsa_rewards.npy')

    if not (os.path.exists(q_path) and os.path.exists(sar_path)):
        return None, None, [], []

    try:
        env = RecyclingEnv()
        q_agent = QLearningAgent(
            n_states=env.N_STATES, n_actions=env.N_ACTIONS,
            alpha=0.1, gamma=0.97,
            epsilon_start=0.0, epsilon_end=0.0, epsilon_decay=1.0
        )
        q_agent.Q = np.load(q_path)

        sarsa_agent = SARSAAgent(
            n_states=env.N_STATES, n_actions=env.N_ACTIONS,
            alpha=0.1, gamma=0.97,
            epsilon_start=0.0, epsilon_end=0.0, epsilon_decay=1.0
        )
        sarsa_agent.Q = np.load(sar_path)

        q_rewards     = list(np.load(qr_path)) if os.path.exists(qr_path) else []
        sarsa_rewards = list(np.load(sr_path))  if os.path.exists(sr_path) else []

        return q_agent, sarsa_agent, q_rewards, sarsa_rewards
    except Exception as e:
        import traceback
        print(f"[_try_load_pretrained] ERROR: {e}")
        traceback.print_exc()
        return None, None, [], []


# ─────────────────────────────────────────
# Session state initialization
# ─────────────────────────────────────────
def init_session_state():
    if 'env' not in st.session_state:
        st.session_state.env = RecyclingEnv()
    if 'state' not in st.session_state:
        st.session_state.state = st.session_state.env.reset(seed=42)
    if 'total_reward' not in st.session_state:
        st.session_state.total_reward = 0.0
    if 'step_count' not in st.session_state:
        st.session_state.step_count = 0
    if 'episode_done' not in st.session_state:
        st.session_state.episode_done = False
    if 'action_log' not in st.session_state:
        st.session_state.action_log = []
    if 'auto_playing' not in st.session_state:
        st.session_state.auto_playing = False
    if 'episode_path' not in st.session_state:
        st.session_state.episode_path = ['A']

    if 'trained' not in st.session_state:
        q_agent, sarsa_agent, q_rewards, sarsa_rewards = _try_load_pretrained()
        if q_agent is not None:
            st.session_state.q_agent       = q_agent
            st.session_state.sarsa_agent   = sarsa_agent
            st.session_state.q_rewards     = q_rewards
            st.session_state.sarsa_rewards = sarsa_rewards
            st.session_state.trained       = True
        else:
            st.session_state.q_agent       = None
            st.session_state.sarsa_agent   = None
            st.session_state.q_rewards     = []
            st.session_state.sarsa_rewards = []
            st.session_state.trained       = False


init_session_state()


# ─────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────
def get_agent(agent_name):
    """Get the selected agent instance."""
    if agent_name == "Random":
        return RandomAgent(seed=42)
    elif agent_name == "Heuristic":
        return HeuristicAgent()
    elif agent_name == "Q-Learning":
        if st.session_state.q_agent is None:
            st.warning("Q-Learning agent not trained yet.")
            return RandomAgent(seed=42)
        return st.session_state.q_agent
    elif agent_name == "SARSA":
        if st.session_state.sarsa_agent is None:
            st.warning("SARSA agent not trained yet.")
            return RandomAgent(seed=42)
        return st.session_state.sarsa_agent
    return RandomAgent(seed=42)


def render_robot_html(area_idx, battery, bin_level, max_battery=4, show_full_path=False):
    """Create HTML visualization of the robot's current state."""
    areas     = ['A', 'B', 'C', 'D']
    bin_names = ['Trống', 'Nửa đầy', 'Đầy']
    bin_emojis = ['📭', '📬', '📦']
    bin_colors = ['var(--text-secondary)', 'var(--text-warning)', 'var(--text-success)']

    area_probs = {'A': '0%', 'B': '50%', 'C': '70%', 'D': '40%'}
    area_meta  = {
        'A': ('Trạm sạc', '⚡', 'var(--text-warning)', 'var(--bg-cell-charging)'),
        'B': ('Tìm kiếm', '🗑️', 'var(--text-accent)', 'var(--bg-cell)'),
        'C': ('Tìm kiếm', '🗑️🗑️', 'var(--text-accent)', 'var(--bg-cell)'),
        'D': ('Tìm kiếm', '🗑️', 'var(--text-accent)', 'var(--bg-cell)'),
    }

    last_action = ""
    if 'action_log' in st.session_state and st.session_state.action_log:
        last_action = st.session_state.action_log[-1]['action']

    action_icons = {
        'search':     '🔍',
        'move_left':  '⬅️',
        'move_right': '➡️',
        'wait':       '⏳',
        'recharge':   '⚡',
    }
    action_texts = {
        'search':     'Đang tìm kiếm',
        'move_left':  'Di chuyển trái',
        'move_right': 'Di chuyển phải',
        'wait':       'Đang chờ',
        'recharge':   'Đang sạc pin',
    }

    icon     = action_icons.get(last_action, '🤖')
    act_desc = action_texts.get(last_action, 'Bắt đầu')

    # Build grid cells with connectors between them
    grid_items = ""
    for i, name in enumerate(areas):
        label, role_icon, accent, bg = area_meta[name]
        prob_str = area_probs[name]

        if i == area_idx:
            cell = (
                f'<div class="area-cell active" style="width:140px;height:140px;">'
                f'<div style="font-size:10px;color:#00d26a;font-weight:700;letter-spacing:0.5px;margin-bottom:2px;">🤖 ROBOT</div>'
                f'<div style="font-size:28px;font-weight:800;color:#fff;line-height:1;">{name}</div>'
                f'<div style="font-size:11px;color:#a7f3d0;margin-top:4px;font-weight:500;">{icon} {act_desc}</div>'
                f'</div>'
            )
        elif name == 'A':
            cell = (
                f'<div class="area-cell charging" style="width:140px;height:140px;">'
                f'<div style="font-size:20px;">{role_icon}</div>'
                f'<div style="font-size:24px;font-weight:800;color:var(--text-warning);line-height:1.2;">{name}</div>'
                f'<div style="font-size:10px;color:var(--text-warning);margin-top:3px;font-weight:600;">{label}</div>'
                f'<div style="font-size:10px;color:var(--text-muted);margin-top:1px;">p = {prob_str}</div>'
                f'</div>'
            )
        else:
            cell = (
                f'<div class="area-cell" style="width:140px;height:140px;">'
                f'<div style="font-size:18px;">{role_icon}</div>'
                f'<div style="font-size:24px;font-weight:800;color:var(--text-primary);line-height:1.2;">{name}</div>'
                f'<div style="font-size:10px;color:{accent};margin-top:3px;font-weight:600;">{label}</div>'
                f'<div style="font-size:10px;color:var(--text-muted);margin-top:1px;">p = {prob_str}</div>'
                f'</div>'
            )

        grid_items += cell
        if i < len(areas) - 1:
            grid_items += '<div class="area-connector"></div>'

    # Path trace
    path_nodes = st.session_state.episode_path
    if len(path_nodes) > 12 and not show_full_path:
        visible = path_nodes[-11:]
        path_display = '<span style="color:var(--text-muted)">... </span>' + \
            ' <span style="color:var(--border-color)">▶</span> '.join(
                [f'<span class="path-node">{n}</span>' for n in visible])
    else:
        path_display = ' <span style="color:var(--border-color)">▶</span> '.join(
            [f'<span class="path-node">{n}</span>' for n in path_nodes])

    # Battery bar
    bat_pct   = battery / max_battery * 100
    bat_color = '#00d26a' if bat_pct > 60 else ('#f0883e' if bat_pct > 25 else '#f85149')
    bat_label = '🟢 Tốt' if bat_pct > 60 else ('🟡 Thấp' if bat_pct > 25 else '🔴 Nguy hiểm')

    # Bin
    bc = bin_colors[bin_level]

    html = f"""
<div style="font-family:'Inter',sans-serif;">
  <!-- Robot grid with connectors -->
  <div class="grid-wrapper">
    {grid_items}
  </div>

  <!-- Path trace -->
  <div class="path-trace">🐾 &nbsp; {path_display}</div>

  <!-- Status bar -->
  <div style="display:flex;justify-content:center;gap:24px;margin:16px 0 8px 0;flex-wrap:wrap;">
    <!-- Battery -->
    <div style="background:var(--bg-card);border:1px solid var(--border-color);border-radius:14px;padding:14px 22px;min-width:180px;text-align:center;">
      <div style="font-size:10px;font-weight:700;color:var(--text-secondary);text-transform:uppercase;letter-spacing:0.8px;margin-bottom:8px;">🔋 Battery</div>
      <div style="height:10px;background:var(--bg-widget);border-radius:6px;overflow:hidden;border:1px solid var(--border-color);">
        <div style="width:{bat_pct}%;height:100%;background:linear-gradient(90deg,{bat_color}aa,{bat_color});border-radius:6px;transition:width 0.4s ease;"></div>
      </div>
      <div style="margin-top:8px;font-size:20px;font-weight:800;color:{bat_color};">{battery}/{max_battery}</div>
      <div style="font-size:11px;color:var(--text-muted);margin-top:2px;">{bat_label}</div>
    </div>

    <!-- Bin -->
    <div style="background:var(--bg-card);border:1px solid var(--border-color);border-radius:14px;padding:14px 22px;min-width:160px;text-align:center;">
      <div style="font-size:10px;font-weight:700;color:var(--text-secondary);text-transform:uppercase;letter-spacing:0.8px;margin-bottom:8px;">📦 Giỏ chứa</div>
      <div style="font-size:32px;line-height:1;">{bin_emojis[bin_level]}</div>
      <div style="font-size:16px;font-weight:700;color:{bc};margin-top:6px;">{bin_names[bin_level]}</div>
    </div>
  </div>
</div>
"""
    return html


# ─────────────────────────────────────────
# Sidebar — Premium redesign
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 4px 4px 4px;">
      <div style="font-size:20px;font-weight:800;color:var(--text-primary);">♻️ Recycling Robot</div>
      <div style="font-size:11px;color:var(--text-muted);margin-top:2px;">Reinforcement Learning Dashboard</div>
    </div>
    <hr style="border-top:1px solid var(--border-color);margin:12px 0;">
    """, unsafe_allow_html=True)

    # Agent selector
    st.markdown('<div style="font-size:11px;font-weight:700;color:var(--text-secondary);text-transform:uppercase;letter-spacing:0.8px;margin-bottom:6px;">🤖 Agent</div>', unsafe_allow_html=True)
    agent_choice = st.selectbox(
        "agent_select",
        ["Random", "Heuristic", "Q-Learning", "SARSA"],
        index=2 if st.session_state.trained else 0,
        label_visibility="collapsed"
    )

    # Training status badge
    if st.session_state.trained:
        st.markdown('<div class="badge badge-green" style="margin:8px 0;">✓ Đã tải mô hình</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="badge badge-orange" style="margin:8px 0;">⚠ Chưa huấn luyện</div>', unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Training section
    st.markdown('<div style="font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:10px;">🏋️ Huấn luyện</div>', unsafe_allow_html=True)

    n_train_episodes = st.slider("Số episodes", 500, 10000, 3000, step=500, label_visibility="visible")

    if st.button("Bắt đầu Train", use_container_width=True):
        config = load_config()
        config['q_learning']['n_episodes'] = n_train_episodes
        config['sarsa']['n_episodes'] = n_train_episodes

        env = RecyclingEnv()
        progress = st.progress(0, text="Đang huấn luyện Q-Learning...")

        with st.spinner(""):
            q_agent, q_rewards, _ = train_q_learning(env, config, seed=42, verbose=False)
            progress.progress(50, text="Đang huấn luyện SARSA...")
            sarsa_agent, sarsa_rewards, _ = train_sarsa(env, config, seed=42, verbose=False)
            progress.progress(100, text="Hoàn thành!")

        st.session_state.q_agent       = q_agent
        st.session_state.sarsa_agent   = sarsa_agent
        st.session_state.q_rewards     = q_rewards
        st.session_state.sarsa_rewards = sarsa_rewards
        st.session_state.trained       = True
        st.success(f"Hoàn thành! ({n_train_episodes} episodes)")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Simulation controls
    st.markdown('<div style="font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:10px;">🎮 Mô phỏng</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        step_btn  = st.button("Step",  use_container_width=True)
    with col2:
        reset_btn = st.button("Reset", use_container_width=True)

    auto_play  = st.button("Auto-play", use_container_width=True)
    play_speed = st.slider("Tốc độ (ms)", 100, 2000, 400, step=100)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Area legend
    st.markdown("""
    <div style="font-size:11px;font-weight:700;color:#8b949e;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:10px;">🗺️ Bản đồ khu vực</div>
    <div style="font-size:12px;color:#8b949e;line-height:2;">
      <span style="color:#f0883e;font-weight:700;">A</span> — Trạm sạc (p=0%)<br>
      <span style="color:#388bfd;font-weight:700;">B</span> — Tìm kiếm (p=50%)<br>
      <span style="color:#388bfd;font-weight:700;">C</span> — Tìm kiếm (p=70%)<br>
      <span style="color:#388bfd;font-weight:700;">D</span> — Tìm kiếm (p=40%)
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# Action handlers
# ─────────────────────────────────────────
if reset_btn:
    st.session_state.state        = st.session_state.env.reset(seed=42)
    st.session_state.total_reward = 0.0
    st.session_state.step_count   = 0
    st.session_state.episode_done = False
    st.session_state.action_log   = []
    st.session_state.auto_playing = False
    st.session_state.episode_path = ['A']

if step_btn and not st.session_state.episode_done:
    agent = get_agent(agent_choice)
    env   = st.session_state.env
    s     = st.session_state.state
    valid = env.get_valid_actions(s)
    a     = agent.select_action(s, valid, eval_mode=True)
    s_next, r, terminated, truncated, info = env.step(a)

    action_name = env.ACTION_NAMES[a]
    st.session_state.action_log.append({
        'step':   st.session_state.step_count + 1,
        'action': action_name,
        'reward': r,
        'info':   info
    })
    st.session_state.state        = s_next
    st.session_state.total_reward += r
    st.session_state.step_count   += 1
    st.session_state.episode_done = terminated or truncated
    next_area_idx, _, _ = env.decode_state(s_next)
    st.session_state.episode_path.append(env.AREAS[next_area_idx])


# ─────────────────────────────────────────
# Hero header
# ─────────────────────────────────────────
trained_badge = (
    '<span class="hero-badge">✓ Mô hình đã tải</span>'
    if st.session_state.trained else
    '<span class="hero-badge" style="background:rgba(240,136,62,0.15);border-color:rgba(240,136,62,0.4);color:#f0883e;">⚠ Chưa huấn luyện</span>'
)
st.markdown(f"""
<div class="hero-header">
  <div class="hero-title">♻️ Recycling Robot — RL Dashboard</div>
  <div class="hero-subtitle">Q-Learning & SARSA · 4 khu vực · 60 trạng thái · 5 hành động</div>
  {trained_badge}
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Mô phỏng", "Q-Table & Policy", "Learning Curves"])


# ══════════════════════════════════════════
# TAB 1 — Simulation
# ══════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Trực quan hoá Robot</div>', unsafe_allow_html=True)

    env = st.session_state.env
    area_idx, battery, bin_level = env.decode_state(st.session_state.state)

    # Path history length toggle state
    if 'show_full_path' not in st.session_state:
        st.session_state.show_full_path = False

    grid_placeholder = st.empty()
    grid_placeholder.html(render_robot_html(area_idx, battery, bin_level, show_full_path=st.session_state.show_full_path))

    # Toggle full path button
    if len(st.session_state.episode_path) > 12:
        col_p1, col_p2 = st.columns([8, 2])
        with col_p2:
            toggle_label = "Hiện toàn bộ" if not st.session_state.show_full_path else "Thu gọn"
            if st.button(toggle_label, key="toggle_path_len", use_container_width=True):
                st.session_state.show_full_path = not st.session_state.show_full_path
                st.rerun()

    # ── Metrics row ──
    st.markdown('<div class="section-title">Số liệu tập hiện tại</div>', unsafe_allow_html=True)

    valid       = env.get_valid_actions(st.session_state.state)
    valid_names = [env.ACTION_NAMES[a] for a in valid]

    reward_color = "#00d26a" if st.session_state.total_reward >= 0 else "#f85149"
    status_html  = (
        '<span class="badge badge-green">Hoàn thành</span>'
        if st.session_state.episode_done else
        '<span class="badge badge-blue">Đang chạy</span>'
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Tổng phần thưởng</div>
          <div class="metric-value" style="color:{reward_color};">{st.session_state.total_reward:.1f}</div>
          <div class="metric-sub">Tích luỹ</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Số bước</div>
          <div class="metric-value">{st.session_state.step_count}</div>
          <div class="metric-sub">steps</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Trạng thái</div>
          <div style="margin-top:12px;">{status_html}</div>
          <div class="metric-sub" style="margin-top:6px;">episode</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Hành động hợp lệ</div>
          <div class="metric-value">{len(valid)}</div>
          <div class="metric-sub">{', '.join(valid_names)}</div>
        </div>""", unsafe_allow_html=True)

    # ── Action log ──
    if st.session_state.action_log:
        st.markdown('<div class="section-title" style="margin-top:20px;">📋 Nhật ký hành động</div>', unsafe_allow_html=True)
        import pandas as pd
        log_data = []
        for entry in reversed(st.session_state.action_log[-25:]):
            info_str = ", ".join(f"{k}={v}" for k, v in entry['info'].items())
            r_val    = entry['reward']
            r_str    = f"+{r_val:.1f}" if r_val >= 0 else f"{r_val:.1f}"
            log_data.append({
                'Bước':      entry['step'],
                'Hành động': entry['action'],
                'Phần thưởng': r_str,
                'Chi tiết':  info_str or "—"
            })
        st.dataframe(pd.DataFrame(log_data), use_container_width=True, hide_index=True)

    # ── Auto-play ──
    if auto_play and not st.session_state.episode_done:
        grid_placeholder.empty()
        agent           = get_agent(agent_choice)
        auto_placeholder = st.empty()

        while not st.session_state.episode_done:
            s     = st.session_state.state
            valid = env.get_valid_actions(s)
            a     = agent.select_action(s, valid, eval_mode=True)
            s_next, r, terminated, truncated, info = env.step(a)

            action_name = env.ACTION_NAMES[a]
            st.session_state.action_log.append({
                'step': st.session_state.step_count + 1, 'action': action_name,
                'reward': r, 'info': info
            })
            st.session_state.state        = s_next
            st.session_state.total_reward += r
            st.session_state.step_count   += 1
            st.session_state.episode_done = terminated or truncated

            area_idx, battery, bin_level = env.decode_state(s_next)
            st.session_state.episode_path.append(env.AREAS[area_idx])

            with auto_placeholder.container():
                st.html(render_robot_html(area_idx, battery, bin_level, show_full_path=st.session_state.get('show_full_path', False)))
                r_str = f"+{r:.1f}" if r >= 0 else f"{r:.1f}"
                st.markdown(
                    f'<div style="text-align:center;font-size:13px;color:#8b949e;margin-top:4px;">'
                    f'Bước <b style="color:#e6edf3;">{st.session_state.step_count}</b>: '
                    f'<b style="color:#388bfd;">{action_name}</b> → '
                    f'reward <b style="color:{"#00d26a" if r>=0 else "#f85149"};">{r_str}</b> | '
                    f'tổng <b style="color:#e6edf3;">{st.session_state.total_reward:.1f}</b></div>',
                    unsafe_allow_html=True
                )

            time.sleep(play_speed / 1000.0)

        total = st.session_state.total_reward
        outcome = "🎉 Thành công!" if total > 0 else "Thất bại"
        st.markdown(
            f'<div class="success-box" style="text-align:center;font-size:15px;font-weight:700;">'
            f'{outcome} &nbsp;|&nbsp; Tổng phần thưởng: {total:.1f} &nbsp;|&nbsp; Số bước: {st.session_state.step_count}'
            f'</div>', unsafe_allow_html=True
        )
        st.rerun()


# ══════════════════════════════════════════
# TAB 2 — Q-Table & Policy
# ══════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Q-Table & Policy Visualization</div>', unsafe_allow_html=True)

    if not st.session_state.trained:
        st.markdown("""
        <div class="info-box">
          ℹ️ &nbsp; Chưa có mô hình. Hãy <b>nhấn "Bắt đầu Train"</b> ở sidebar hoặc chạy
          <code>python -m recycling_robot.experiments.train</code> rồi khởi động lại dashboard.
        </div>""", unsafe_allow_html=True)
    else:
        agent_for_qtable = st.radio(
            "Chọn thuật toán:",
            ["Q-Learning", "SARSA"],
            horizontal=True,
            key="qtable_agent"
        )
        agent = (st.session_state.q_agent if agent_for_qtable == "Q-Learning"
                 else st.session_state.sarsa_agent)

        env = st.session_state.env

        # ── Q-values current state ──
        st.markdown('<div class="section-title">Q-Values trạng thái hiện tại</div>', unsafe_allow_html=True)
        current_state = st.session_state.state
        a_idx_s, bat_s, bin_s = env.decode_state(current_state)

        st.markdown(
            f'<div style="color:#8b949e;font-size:13px;margin-bottom:12px;">'
            f'Trạng thái: <b style="color:#e6edf3;">({env.AREAS[a_idx_s]}, battery={bat_s}, bin={env.BIN_NAMES[bin_s]})</b></div>',
            unsafe_allow_html=True
        )

        import pandas as pd

        q_vals      = agent.Q[current_state]
        valid_curr  = env.get_valid_actions(current_state)
        best_action = valid_curr[np.argmax(q_vals[valid_curr])]

        q_data = []
        for ai in range(env.N_ACTIONS):
            q_data.append({
                'Hành động':  env.ACTION_NAMES[ai],
                'Q-Value':    round(float(q_vals[ai]), 4),
                'Hợp lệ':    "✅" if ai in valid_curr else "❌",
                'Tối ưu':    "⭐ Tốt nhất" if ai == best_action else ""
            })
        st.dataframe(pd.DataFrame(q_data), use_container_width=True, hide_index=True)

        # ── Policy table ──
        st.markdown('<div class="section-title">📋 Bảng chính sách (Policy Table)</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#8b949e;font-size:12px;margin-bottom:10px;">Hành động tối ưu cho mỗi trạng thái (Area, Battery) theo từng mức Bin</div>', unsafe_allow_html=True)

        policy_data = {}
        for bl, bl_name in enumerate(env.BIN_NAMES):
            col_data = []
            for ai in range(4):
                for bat in range(5):
                    s     = env.encode_state(ai, bat, bl)
                    valid = env.get_valid_actions(s)
                    qv    = agent.Q[s, valid]
                    best  = valid[np.argmax(qv)]
                    col_data.append(env.ACTION_NAMES[best])
            policy_data[f"Bin: {bl_name}"] = col_data

        row_labels = [f"{env.AREAS[ai]}, bat={bat}" for ai in range(4) for bat in range(5)]
        policy_df  = pd.DataFrame(policy_data, index=row_labels)
        st.dataframe(policy_df, use_container_width=True)

        # ── Heatmap ──
        st.markdown('<div class="section-title">🌡️ Heatmap Max Q-Value</div>', unsafe_allow_html=True)

        bin_level_select = st.selectbox(
            "Mức độ bin:",
            options=[0, 1, 2],
            format_func=lambda x: env.BIN_NAMES[x],
            key="heatmap_bin"
        )

        plot_bg = '#0d1117' if st.session_state.theme == 'dark' else '#f4f6f9'
        plot_ax_bg = '#161b22' if st.session_state.theme == 'dark' else '#ffffff'
        plot_text = '#e6edf3' if st.session_state.theme == 'dark' else '#24292f'
        plot_text_sec = '#8b949e' if st.session_state.theme == 'dark' else '#57606a'
        plot_border = '#30363d' if st.session_state.theme == 'dark' else '#d0d7de'

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor(plot_bg)
        ax.set_facecolor(plot_ax_bg)

        areas     = env.AREAS
        batteries = list(range(env.MAX_BATTERY + 1))

        value_matrix = np.zeros((len(batteries), len(areas)))
        for ai in range(len(areas)):
            for bi, bat in enumerate(batteries):
                s     = env.encode_state(ai, bat, bin_level_select)
                valid = env.get_valid_actions(s)
                value_matrix[bi, ai] = np.max(agent.Q[s, valid])

        value_matrix   = value_matrix[::-1]
        battery_labels = [str(b) for b in reversed(batteries)]

        im = ax.imshow(value_matrix, cmap='RdYlGn', aspect='auto', vmin=-35, vmax=25)
        ax.set_xticks(range(len(areas)));       ax.set_xticklabels(areas, fontsize=13, color=plot_text, fontweight='bold')
        ax.set_yticks(range(len(batteries)));   ax.set_yticklabels(battery_labels, fontsize=12, color=plot_text_sec)
        ax.set_xlabel("Khu vực", fontsize=12, color=plot_text_sec)
        ax.set_ylabel("Mức pin", fontsize=12, color=plot_text_sec)
        ax.set_title(f"Max Q-Value  [bin={env.BIN_NAMES[bin_level_select]}]  —  {agent_for_qtable}",
                     fontsize=13, fontweight='bold', color=plot_text, pad=14)
        ax.tick_params(colors=plot_text_sec)
        for spine in ax.spines.values():
            spine.set_edgecolor(plot_border)

        for i in range(len(batteries)):
            for j in range(len(areas)):
                v = value_matrix[i, j]
                ax.text(j, i, f"{v:.1f}", ha='center', va='center',
                        fontsize=10, fontweight='bold',
                        color='#0d1117' if -10 < v < 15 else plot_text)

        cbar = plt.colorbar(im, ax=ax)
        cbar.ax.yaxis.set_tick_params(color=plot_text_sec)
        cbar.set_label("Max Q-value", color=plot_text_sec)
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color=plot_text_sec)
        cbar.outline.set_edgecolor(plot_border)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ══════════════════════════════════════════
# TAB 3 — Learning Curves
# ══════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Learning Curves & Agent Evaluation</div>', unsafe_allow_html=True)

    if not st.session_state.trained:
        st.markdown("""
        <div class="info-box">
        &nbsp; No model found. Please train first to view the learning charts.
        </div>""", unsafe_allow_html=True)
    else:
        plot_bg = '#0d1117' if st.session_state.theme == 'dark' else '#f4f6f9'
        plot_ax_bg = '#161b22' if st.session_state.theme == 'dark' else '#ffffff'
        plot_grid = '#21262d' if st.session_state.theme == 'dark' else '#d0d7de'
        plot_text = '#e6edf3' if st.session_state.theme == 'dark' else '#24292f'
        plot_text_sec = '#8b949e' if st.session_state.theme == 'dark' else '#57606a'
        plot_border = '#30363d' if st.session_state.theme == 'dark' else '#d0d7de'
        plot_legend_bg = '#161b22' if st.session_state.theme == 'dark' else '#ffffff'

        def style_ax(ax, title):
            ax.set_facecolor(plot_ax_bg)
            ax.set_title(title, fontsize=13, fontweight='bold', color=plot_text, pad=12)
            ax.set_xlabel("Episode", color=plot_text_sec, fontsize=11)
            ax.tick_params(colors=plot_text_sec, labelsize=10)
            ax.grid(True, color=plot_grid, linewidth=0.8, alpha=0.8)
            for spine in ax.spines.values():
                spine.set_edgecolor(plot_border)

        # ── Learning curves ──
        st.markdown('<div class="section-title">Reward Learning Curves</div>', unsafe_allow_html=True)

        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        fig.patch.set_facecolor(plot_bg)
        window = 50

        for ax, rewards, name, color in [
            (axes[0], st.session_state.q_rewards,    "Q-Learning", "#00d26a"),
            (axes[1], st.session_state.sarsa_rewards, "SARSA",     "#388bfd"),
        ]:
            rewards_np = np.array(rewards)
            ax.plot(rewards_np, alpha=0.12, color=color, linewidth=0.7)
            if len(rewards_np) >= window:
                smoothed = np.convolve(rewards_np, np.ones(window)/window, mode='valid')
                ax.plot(np.arange(window-1, len(rewards_np)), smoothed,
                        color=color, linewidth=2.5, label=f"MA-{window}")
                ax.fill_between(np.arange(window-1, len(rewards_np)), smoothed,
                                alpha=0.1, color=color)
            ax.set_ylabel("Reward", color=plot_text_sec, fontsize=11)
            ax.legend(fontsize=10, facecolor=plot_legend_bg, edgecolor=plot_border,
                      labelcolor=plot_text)
            style_ax(ax, f"{name} — Learning Curve")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── Battery dead rate ──
        st.markdown('<div class="section-title">Battery Dead Rate Over Time</div>', unsafe_allow_html=True)

        fig, axes = plt.subplots(1, 2, figsize=(16, 4))
        fig.patch.set_facecolor(plot_bg)

        for ax, rewards, name, color in [
            (axes[0], st.session_state.q_rewards,    "Q-Learning", "#f85149"),
            (axes[1], st.session_state.sarsa_rewards, "SARSA",     "#f0883e"),
        ]:
            rw = np.array(rewards)
            dead = (rw < -20).astype(float)
            if len(dead) >= window:
                rate = np.convolve(dead, np.ones(window)/window, mode='valid')
                ax.plot(np.arange(window-1, len(dead)), rate, color=color, linewidth=2.5)
                ax.fill_between(np.arange(window-1, len(dead)), rate, alpha=0.15, color=color)
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel("Battery Dead Rate", color=plot_text_sec, fontsize=11)
            style_ax(ax, f"{name} — Battery Dead Rate")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── Agent comparison ──
        st.markdown('<div class="section-title">Agent Performance Comparison (100 episodes)</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#8b949e;font-size:12px;margin-bottom:12px;">Evaluated with random seeds, greedy mode (eval_mode=True)</div>', unsafe_allow_html=True)

        eval_env   = RecyclingEnv()
        agents_eval = {
            'Random':     RandomAgent(seed=99),
            'Heuristic':  HeuristicAgent(),
            'Q-Learning': st.session_state.q_agent,
            'SARSA':      st.session_state.sarsa_agent,
        }

        comparison_data = []
        for name, ag in agents_eval.items():
            rewards_ev, successes, battery_deads, steps_list = [], [], [], []
            for ep in range(100):
                s    = eval_env.reset(seed=ep + 50000)
                total_r, done, steps, success, bd = 0.0, False, 0, False, False
                while not done:
                    valid = eval_env.get_valid_actions(s)
                    a     = ag.select_action(s, valid, eval_mode=True)
                    s, r, terminated, truncated, info = eval_env.step(a)
                    done   = terminated or truncated
                    total_r += r
                    steps  += 1
                    if info.get("success"):     success = True
                    if info.get("battery_dead"): bd     = True
                rewards_ev.append(total_r);  successes.append(success)
                battery_deads.append(bd);    steps_list.append(steps)

            comparison_data.append({
                'Agent':            name,
                'Avg Reward':       f"{np.mean(rewards_ev):.2f} ± {np.std(rewards_ev):.2f}",
                'Success Rate':     f"{np.mean(successes):.1%}",
                'Battery Dead Rate':f"{np.mean(battery_deads):.1%}",
                'Avg Steps':        f"{np.mean(steps_list):.1f}",
            })

        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)

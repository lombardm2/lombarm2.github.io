"""
Q-Learning for Digital Ad Placement Optimization
=================================================
A tabular Q-learning agent learns which ad category to show to each type of
user, maximizing click-through rate (CTR) and return on investment (ROI)
while avoiding ad fatigue that drives users away.

Environment: custom Gymnasium environment (Gymnasium is the maintained
successor to OpenAI Gym; the API is the same: reset(), step(), spaces).

Requirements:  pip install numpy matplotlib gymnasium
Run:           python ad_placement_qlearning.py
Outputs:       ./outputs/  (plots, CSV logs, saved Q-table, summary)
"""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces

SEED = 42
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. ENVIRONMENT SETUP
# ---------------------------------------------------------------------------
SEGMENTS = ["Young Professional", "Student", "Parent", "Retiree"]
DEVICES = ["Mobile", "Desktop"]
FATIGUE_LEVELS = ["Fresh", "Mildly Annoyed", "Very Annoyed"]
ADS = ["Tech Gadgets", "Fashion", "Travel", "Finance", "Home & Family"]

# Base click probability for each (segment, ad). Rows = segments, cols = ads.
BASE_CTR = np.array([
    #  Tech  Fashion Travel Finance Home
    [0.10,  0.06,  0.08,  0.07,  0.02],   # Young Professional
    [0.12,  0.09,  0.04,  0.01,  0.01],   # Student
    [0.03,  0.04,  0.05,  0.04,  0.13],   # Parent
    [0.02,  0.02,  0.09,  0.08,  0.05],   # Retiree
])
# Device multipliers: some ads perform better on desktop (e.g., Finance).
DEVICE_MULT = np.array([
    [1.00, 1.15, 1.00, 0.70, 1.05],       # Mobile
    [1.05, 0.85, 1.10, 1.30, 0.95],       # Desktop
])
# Ad fatigue: annoyed users click less.
FATIGUE_MULT = np.array([1.0, 0.75, 0.50])

REVENUE_PER_CLICK = np.array([2.0, 1.2, 3.0, 4.0, 1.0])  # $ earned per click
COST_PER_IMPRESSION = 0.05                                 # $ paid per ad shown
CHURN_PENALTY = -3.0     # user leaves the platform (lost future value)
MAX_IMPRESSIONS = 30     # ad slots per user session (episode length cap)
BASE_ANNOY = 0.05        # chance even a relevant, ignored ad annoys the user
IRRELEVANCE_ANNOY = 0.55 # extra annoyance chance for completely irrelevant ads


class AdPlacementEnv(gym.Env):
    """
    State  : (user segment, device, fatigue level) -> 4 x 2 x 3 = 24 discrete states
    Action : which ad category to show             -> 5 discrete actions
    Reward : revenue from a click minus impression cost;
             a large penalty if the user churns from ad fatigue.
    Dynamics:
      - Click     -> user engaged, fatigue decreases by 1
      - No click  -> user MAY get annoyed (fatigue +1). Irrelevant ads are far
                     more annoying than relevant ones.
      - Annoying a 'Very Annoyed' user -> user churns (episode ends)
    """
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Discrete(len(SEGMENTS) * len(DEVICES) * len(FATIGUE_LEVELS))
        self.action_space = spaces.Discrete(len(ADS))
        self.segment = self.device = self.fatigue = self.t = 0

    # Encode (segment, device, fatigue) into a single state index for the Q-table
    @staticmethod
    def encode(segment, device, fatigue):
        return (segment * len(DEVICES) + device) * len(FATIGUE_LEVELS) + fatigue

    @staticmethod
    def decode(state):
        fatigue = state % len(FATIGUE_LEVELS)
        rest = state // len(FATIGUE_LEVELS)
        return rest // len(DEVICES), rest % len(DEVICES), fatigue

    def click_prob(self, segment, device, fatigue, action):
        return BASE_CTR[segment, action] * DEVICE_MULT[device, action] * FATIGUE_MULT[fatigue]

    def annoy_prob(self, segment, action):
        """Relevance = this ad's appeal to the segment relative to the segment's favourite ad."""
        relevance = BASE_CTR[segment, action] / BASE_CTR[segment].max()
        return BASE_ANNOY + IRRELEVANCE_ANNOY * (1 - relevance)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.segment = self.np_random.integers(len(SEGMENTS))   # a new user arrives
        self.device = self.np_random.integers(len(DEVICES))
        self.fatigue = 0
        self.t = 0
        return self.encode(self.segment, self.device, self.fatigue), {}

    def step(self, action):
        p = self.click_prob(self.segment, self.device, self.fatigue, action)
        clicked = self.np_random.random() < p
        self.t += 1
        reward = -COST_PER_IMPRESSION
        churned = False
        if clicked:
            reward += REVENUE_PER_CLICK[action]
            self.fatigue = max(self.fatigue - 1, 0)
        elif self.np_random.random() < self.annoy_prob(self.segment, action):
            if self.fatigue == len(FATIGUE_LEVELS) - 1:
                churned = True
                reward += CHURN_PENALTY
            else:
                self.fatigue += 1
        terminated = churned
        truncated = self.t >= MAX_IMPRESSIONS
        info = {"clicked": clicked, "churned": churned,
                "revenue": REVENUE_PER_CLICK[action] if clicked else 0.0}
        return self.encode(self.segment, self.device, self.fatigue), reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# 2. Q-LEARNING AGENT
# ---------------------------------------------------------------------------
def train_q_learning(env, episodes=50000, alpha=0.05, gamma=0.95,
                     eps_start=1.0, eps_min=0.01, eps_decay=0.9999):
    q_table = np.zeros([env.observation_space.n, env.action_space.n])   # initialized with zeros
    rng = np.random.default_rng(SEED)
    history = {"reward": [], "ctr": [], "steps": [], "epsilon": [], "churn": []}
    epsilon = eps_start

    for ep in range(episodes):
        state, _ = env.reset(seed=SEED + ep)
        total_reward, clicks, steps, churned = 0.0, 0, 0, False
        done = False
        while not done:
            # Epsilon-greedy: explore a random ad, or exploit the best known ad
            if rng.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, info = env.step(action)

            # Bellman update. No future value if the episode truly ended (churn).
            future = 0.0 if terminated else np.max(q_table[next_state])
            q_table[state, action] += alpha * (reward + gamma * future - q_table[state, action])

            state = next_state
            total_reward += reward
            clicks += int(info["clicked"])
            steps += 1
            churned = info["churned"]
            done = terminated or truncated

        epsilon = max(eps_min, epsilon * eps_decay)
        history["reward"].append(total_reward)
        history["ctr"].append(clicks / steps)
        history["steps"].append(steps)
        history["epsilon"].append(epsilon)
        history["churn"].append(int(churned))
    return q_table, history


# ---------------------------------------------------------------------------
# 3. EVALUATION (learned policy vs. baselines)
# ---------------------------------------------------------------------------
def evaluate(env, policy_fn, episodes=5000, seed_offset=10_000_000):
    rewards, clicks, imps, revenue, churns, lengths = [], 0, 0, 0.0, 0, []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed_offset + ep)   # unseen test users
        done, total, steps = False, 0.0, 0
        while not done:
            action = policy_fn(state)
            state, r, term, trunc, info = env.step(action)
            total += r
            steps += 1
            clicks += int(info["clicked"])
            revenue += info["revenue"]
            churns += int(info["churned"])
            done = term or trunc
        imps += steps
        rewards.append(total)
        lengths.append(steps)
    cost = imps * COST_PER_IMPRESSION
    return {
        "avg_reward_per_session": float(np.mean(rewards)),
        "revenue_per_session": revenue / episodes,
        "ctr_pct": 100 * clicks / imps,
        "roi_pct": 100 * (revenue - cost) / cost,
        "churn_rate_pct": 100 * churns / episodes,
        "avg_session_length": float(np.mean(lengths)),
    }


def moving_avg(x, w=1000):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main():
    env = AdPlacementEnv()
    env.action_space.seed(SEED)

    print("Training Q-learning agent...")
    q_table, hist = train_q_learning(env)
    np.save(os.path.join(OUT_DIR, "q_table.npy"), q_table)

    # Log per-episode training metrics
    with open(os.path.join(OUT_DIR, "training_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward", "ctr", "steps", "epsilon", "churned"])
        for i in range(len(hist["reward"])):
            w.writerow([i + 1, round(hist["reward"][i], 4), round(hist["ctr"][i], 4),
                        hist["steps"][i], round(hist["epsilon"][i], 5), hist["churn"][i]])

    for start in range(0, len(hist["reward"]), 10000):
        seg = slice(start, start + 10000)
        print(f"  Episodes {start+1:>6}-{start+10000:<6} | avg reward {np.mean(hist['reward'][seg]):6.2f}"
              f" | CTR {100*np.mean(hist['ctr'][seg]):5.2f}% | churn {100*np.mean(hist['churn'][seg]):5.1f}%"
              f" | epsilon {hist['epsilon'][seg][-1]:.3f}")

    # Policies to compare
    rng = np.random.default_rng(SEED)
    policies = {
        "Random ads": lambda s: int(rng.integers(len(ADS))),
        "Highest-paying ad (Finance)": lambda s: 3,
        "Myopic best-revenue": lambda s: int(np.argmax(
            [env.click_prob(*env.decode(s), a) * REVENUE_PER_CLICK[a] for a in range(len(ADS))])),
        "Q-learning agent": lambda s: int(np.argmax(q_table[s])),
    }
    print("\nTesting on 5,000 unseen user sessions per policy...")
    results = {name: evaluate(env, fn) for name, fn in policies.items()}
    print(f"{'Policy':<30}{'Reward/session':>15}{'Rev/session $':>14}{'CTR %':>8}{'ROI %':>9}{'Churn %':>9}{'Length':>8}")
    for name, m in results.items():
        print(f"{name:<30}{m['avg_reward_per_session']:>15.2f}{m['revenue_per_session']:>14.2f}{m['ctr_pct']:>8.2f}"
              f"{m['roi_pct']:>9.1f}{m['churn_rate_pct']:>9.1f}{m['avg_session_length']:>8.1f}")
    with open(os.path.join(OUT_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Learned policy table
    print("\nLearned policy (best ad per state):")
    policy_rows = []
    for s in range(env.observation_space.n):
        seg, dev, fat = env.decode(s)
        best = int(np.argmax(q_table[s]))
        policy_rows.append([SEGMENTS[seg], DEVICES[dev], FATIGUE_LEVELS[fat], ADS[best],
                            round(float(q_table[s, best]), 3)])
        print(f"  {SEGMENTS[seg]:<19}{DEVICES[dev]:<8}{FATIGUE_LEVELS[fat]:<15}-> {ADS[best]}")
    with open(os.path.join(OUT_DIR, "learned_policy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment", "device", "fatigue", "best_ad", "q_value"])
        w.writerows(policy_rows)

    # ---------------- Plots ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(moving_avg(hist["reward"]))) + 1000
    axes[0, 0].plot(x, moving_avg(hist["reward"]), color="#0F766E")
    axes[0, 0].set_title("Cumulative reward per episode (1,000-ep moving avg)")
    axes[0, 0].set_xlabel("Episode"); axes[0, 0].set_ylabel("Reward ($)")
    axes[0, 1].plot(x, 100 * moving_avg(hist["ctr"]), color="#EA580C")
    axes[0, 1].set_title("Click-through rate during training")
    axes[0, 1].set_xlabel("Episode"); axes[0, 1].set_ylabel("CTR (%)")
    axes[1, 0].plot(x, moving_avg(hist["steps"]), color="#334155")
    axes[1, 0].set_title("Session length (ads shown before end/churn)")
    axes[1, 0].set_xlabel("Episode"); axes[1, 0].set_ylabel("Steps")
    axes[1, 1].plot(hist["epsilon"], color="#7C3AED")
    axes[1, 1].set_title("Exploration rate (epsilon) decay")
    axes[1, 1].set_xlabel("Episode"); axes[1, 1].set_ylabel("Epsilon")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_progress.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(q_table, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(ADS))); ax.set_xticklabels(ADS, rotation=20)
    labels = [f"{SEGMENTS[env.decode(s)[0]][:10]}|{DEVICES[env.decode(s)[1]][:3]}|F{env.decode(s)[2]}"
              for s in range(env.observation_space.n)]
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Learned Q-table (expected long-term value)")
    plt.colorbar(im, ax=ax, label="Q-value")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "q_table_heatmap.png"), dpi=150)
    plt.close()

    print(f"\nAll outputs saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()

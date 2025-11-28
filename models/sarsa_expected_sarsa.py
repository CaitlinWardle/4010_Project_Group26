import csv
from pathlib import Path
from typing import List, Optional, Tuple
import matplotlib.pyplot as plt
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from maze_layout import MazeLayout

# Utils
def featurize(obs: dict) -> np.ndarray:
    # Turn local egocentric view (H x W x C) into a 1-D float vector and append a bias feature.
    x = obs["local_view"].astype(np.float32).ravel()
    return np.concatenate([x, np.array([1.0], dtype=np.float32)])

def smooth_curve(xs: List[float], k: int = 25) -> List[float]:
    n = len(xs)
    if k <= 1 or k > n:
        return xs
    half = k // 2
    out = xs[:half].copy()
    window_sum = sum(xs[:k])
    for i in range(k, n + 1):
        out.append(window_sum / k)
        if i < n:
            window_sum += xs[i] - xs[i - k]
    out.extend(xs[-half:])
    return out

# Linear Q-function
class LinearQ:
    # Linear action-value function: Q(s, a) = w_a · x
    def __init__(
        self,
        n_actions: int,
        n_features: int,
        init_scale: float = 0.01,
        seed: Optional[int] = None,
    ):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(
            loc=0.0,
            scale=init_scale,
            size=(n_actions, n_features),
        ).astype(np.float32)
        self.n_actions = n_actions

    def q_values(self, x: np.ndarray) -> np.ndarray:
        return self.W @ x

    def value(self, x: np.ndarray, a: int) -> float:
        return float(self.W[a].dot(x))

    def update(self, a: int, x: np.ndarray, td_error: float, alpha: float):
        self.W[a] += alpha * td_error * x

def epsilon_greedy(q_values: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, len(q_values)))

    max_q = np.max(q_values)
    greedy_actions = np.flatnonzero(q_values == max_q)
    return int(rng.choice(greedy_actions))

def expected_q_under_eps_greedy(q_values: np.ndarray, epsilon: float) -> float:
    # Compute E_{a' ~ ε-greedy}[Q(s', a')] and handles multiple greedy ties by splitting the (1 - ε) mass uniformly
    nA = len(q_values)
    max_q = np.max(q_values)
    greedy_idxs = np.flatnonzero(q_values == max_q)
    n_g = len(greedy_idxs)

    # Base prob: epsilon / nA everywhere
    p = np.full(nA, epsilon / nA, dtype=np.float32)
    p[greedy_idxs] += (1.0 - epsilon) / n_g   # Plus (1 - epsilon) mass shared among greedy actions
    return float((p * q_values).sum())

# Agents
class BaseOnPolicyAgent:
    def __init__(
        self,
        n_actions: int,
        n_features: int,
        alpha: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 0.2,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.997,
        seed: Optional[int] = None,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)
        self.q = LinearQ(n_actions, n_features, seed=seed)
        self.n_actions = n_actions

        # For SARSA-style updates
        self.prev_x: Optional[np.ndarray] = None
        self.prev_a: Optional[int] = None

    def start(self, x: np.ndarray) -> int:
        # Begin an episode: pick an action from initial state
        a = epsilon_greedy(self.q.q_values(x), self.epsilon, self.rng)
        self.prev_x, self.prev_a = x, a
        return a

    def end_episode(self):
        #End an episode: decay epsilon and clear stored state/action
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.prev_x = None
        self.prev_a = None

    def step(self, x_next: np.ndarray, reward: float, done: bool) -> int:
        raise NotImplementedError

class SarsaAgent(BaseOnPolicyAgent):
    def step(self, x_next: np.ndarray, reward: float, done: bool) -> int:
        assert self.prev_x is not None and self.prev_a is not None, "Call start(x) before step()."

        # Next action from the current behaviour policy
        a_next = epsilon_greedy(self.q.q_values(x_next), self.epsilon, self.rng)

        # SARSA target
        q_sa = self.q.value(self.prev_x, self.prev_a)
        target = reward if done else reward + self.gamma * self.q.value(x_next, a_next)
        td_error = target - q_sa

        # Update
        self.q.update(self.prev_a, self.prev_x, td_error, self.alpha)

        # Roll to next (s, a)
        self.prev_x, self.prev_a = x_next, a_next
        return a_next

class ExpectedSarsaAgent(BaseOnPolicyAgent):
    # Expected SARSA with ε-greedy behaviour policy. Target: r + γ · E_{a' ~ π}[Q(s', a')].
    def step(self, x_next: np.ndarray, reward: float, done: bool) -> int:
        assert self.prev_x is not None and self.prev_a is not None, "Call start(x) before step()."

        # Behaviour action for next step
        a_next_behav = epsilon_greedy(self.q.q_values(x_next), self.epsilon, self.rng)

        # Expected Q under current ε-greedy policy
        q_next = self.q.q_values(x_next)
        exp_q = 0.0 if done else expected_q_under_eps_greedy(q_next, self.epsilon)

        q_sa = self.q.value(self.prev_x, self.prev_a)
        target = reward if done else reward + self.gamma * exp_q
        td_error = target - q_sa

        # Update
        self.q.update(self.prev_a, self.prev_x, td_error, self.alpha)

        # Roll to next (s, a)
        self.prev_x, self.prev_a = x_next, a_next_behav
        return a_next_behav

# Training/Evaluation
def _episode_success(
    terminated: bool,
    truncated: bool,
    last_reward: float,
    total_return: float,
    env: MazeLayout,
    info: dict,
) -> bool:

    #info dict
    for k in ("success", "goal_reached", "reached_goal", "done_reason"):
        if k in info:
            v = info[k]
            if isinstance(v, bool):
                return v
            if isinstance(v, str) and v.lower() in ("goal", "success", "win"):
                return True

    #env attribute
    if hasattr(env, "goal_reached"):
        try:
            return bool(getattr(env, "goal_reached"))
        except Exception:
            pass

    #fallback heuristic
    return bool(terminated and (last_reward > 0.0 or total_return > 0.0))

def train(
    env: MazeLayout,
    agent: BaseOnPolicyAgent,
    episodes: int = 300,
    max_steps: int = 500,
    render_every: int = 0,  
) -> Tuple[List[float], List[int], List[int]]:
    ep_returns, ep_lengths, ep_successes = [], [], []

    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        x = featurize(obs)
        a = agent.start(x)

        total_r = 0.0
        steps = 0
        last_r = 0.0
        success = False

        for t in range(max_steps):
            steps += 1
            obs2, r, terminated, truncated, info = env.step(a)
            last_r = r
            done = terminated or truncated
            total_r += r

            if render_every and ((ep + 1) % render_every == 0):
                env.render()

            x2 = featurize(obs2)
            a = agent.step(x2, r, done)

            if done:
                success = _episode_success(terminated, truncated, last_r, total_r, env, info)
                break

        agent.end_episode()

        ep_returns.append(total_r)
        ep_lengths.append(steps)
        ep_successes.append(1 if success else 0)

        #console log every 10% of training
        if (ep + 1) % max(1, episodes // 10) == 0:
            recent = ep_successes[-(episodes // 10):] if episodes >= 10 else ep_successes
            sr = 100.0 * (sum(recent) / max(1, len(recent)))
            print(
                f"[{ep+1:4d}/{episodes}] return={total_r:.2f} steps={steps} "
                f"eps={agent.epsilon:.3f} recent success={sr:.1f}%"
            )
    return ep_returns, ep_lengths, ep_successes

def evaluate(
    env: MazeLayout,
    agent: BaseOnPolicyAgent,
    episodes: int = 20,
    max_steps: int = 500,
) -> Tuple[float, float]:
    
    saved_eps = agent.epsilon
    agent.epsilon = 0.0

    saved_mode = getattr(env, "training_mode", True)
    env.training_mode = False

    returns = []
    successes = 0

    for ep in range(episodes):
        obs, _ = env.reset(seed=1234 + ep)
        x = featurize(obs)
        a = epsilon_greedy(agent.q.q_values(x), agent.epsilon, agent.rng)  # greedy (ε=0)

        total_r = 0.0
        last_r = 0.0

        for t in range(max_steps):
            obs2, r, term, trunc, info = env.step(a)
            total_r += r
            last_r = r
            done = term or trunc

            x2 = featurize(obs2)
            a = epsilon_greedy(agent.q.q_values(x2), agent.epsilon, agent.rng)

            if done:
                if _episode_success(term, trunc, last_r, total_r, env, info):
                    successes += 1
                break

        returns.append(total_r)

    # Restore agent / env state
    agent.epsilon = saved_eps
    env.training_mode = saved_mode

    avg_ret = float(np.mean(returns))
    success_rate = 100.0 * successes / episodes
    print(f"[EVAL] avg_return over {episodes} eps = {avg_ret:.2f} | success_rate = {success_rate:.1f}%")
    return avg_ret, success_rate

# Logging & Plots 
def _save_csv(
    log_path: Path,
    returns: List[float],
    lengths: List[int],
    successes: List[int],
):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return", "length", "success"])
        for i, (r, L, s) in enumerate(zip(returns, lengths, successes), 1):
            w.writerow([i, r, L, s])

def _plot_curves(
    out_dir: Path,
    sarsa_returns: List[float],
    exp_returns: List[float],
    sarsa_successes: List[int],
    exp_successes: List[int],
):
    out_dir.mkdir(exist_ok=True)
    episodes_axis = list(range(1, len(sarsa_returns) + 1))

    # Episode returns
    plt.figure(figsize=(9, 5))
    plt.plot(episodes_axis, sarsa_returns, alpha=0.25, label="SARSA (raw)")
    plt.plot(episodes_axis, exp_returns, alpha=0.25, label="Expected SARSA (raw)")
    plt.plot(episodes_axis, smooth_curve(sarsa_returns, k=25), label="SARSA (smoothed)")
    plt.plot(episodes_axis, smooth_curve(exp_returns, k=25), label="Expected SARSA (smoothed)")
    plt.title("Learning Curves: Episode Return")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curves_returns.png", dpi=150)

    # Success rate
    window = 25
    sarsa_sr = smooth_curve(
        [
            np.mean(sarsa_successes[max(0, i - window + 1): i + 1]) * 100.0
            for i in range(len(sarsa_successes))
        ],
        k=25,
    )
    exp_sr = smooth_curve(
        [
            np.mean(exp_successes[max(0, i - window + 1): i + 1]) * 100.0
            for i in range(len(exp_successes))
        ],
        k=25,
    )

    plt.figure(figsize=(9, 5))
    plt.plot(episodes_axis, sarsa_sr, label=f"SARSA success (MA{window})")
    plt.plot(episodes_axis, exp_sr, label=f"Expected SARSA success (MA{window})")
    plt.title("Learning Curves: Success Rate (Moving Average)")
    plt.xlabel("Episode")
    plt.ylabel("Success Rate (%)")
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curves_success.png", dpi=150)

    print(f"[SAVED] {out_dir/'learning_curves_returns.png'}")
    print(f"[SAVED] {out_dir/'learning_curves_success.png'}")

# Main 
if __name__ == "__main__":
    EPISODES = 1000
    MAX_STEPS = 600
    ALPHA = 5e-4
    GAMMA = 0.99
    EPSILON_START = 0.2
    EPSILON_MIN = 0.05
    EPSILON_DECAY = 0.997
    SEED_SARSA = 42
    SEED_EXPECTED = 123

    # Environment 
    env = MazeLayout('../layouts/fixed/simpler_maze_layout_1.csv', render_game=False)
    env.training_mode = True

    if hasattr(env, "max_steps"):
        env.max_steps = MAX_STEPS

    obs, _ = env.reset(seed=0)
    n_features = featurize(obs).size
    n_actions = env.action_space.n

    # SARSA
    print("\n=== Training SARSA ===")
    sarsa = SarsaAgent(
        n_actions=n_actions,
        n_features=n_features,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        seed=SEED_SARSA,
    )
    sarsa_returns, sarsa_lengths, sarsa_successes = train(
        env,
        sarsa,
        episodes=EPISODES,
        max_steps=MAX_STEPS,
        render_every=0,
    )
    sarsa_eval_ret, sarsa_eval_sr = evaluate(
        env,
        sarsa,
        episodes=20,
        max_steps=MAX_STEPS,
    )

    # Expected SARSA
    print("\n=== Training Expected SARSA ===")
    exp_sarsa = ExpectedSarsaAgent(
        n_actions=n_actions,
        n_features=n_features,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        seed=SEED_EXPECTED,
    )
    exp_returns, exp_lengths, exp_successes = train(
        env,
        exp_sarsa,
        episodes=EPISODES,
        max_steps=MAX_STEPS,
        render_every=0,
    )
    exp_eval_ret, exp_eval_sr = evaluate(
        env,
        exp_sarsa,
        episodes=20,
        max_steps=MAX_STEPS,
    )

    # Save CSV logs
    out_dir = Path("runs")
    _save_csv(out_dir / "sarsa_log.csv", sarsa_returns, sarsa_lengths, sarsa_successes)
    _save_csv(out_dir / "expected_sarsa_log.csv", exp_returns, exp_lengths, exp_successes)

    # Plot learining curves
    _plot_curves(out_dir, sarsa_returns, exp_returns, sarsa_successes, exp_successes)

    # print summary
    print("\n=== Summary (Eval) ===")
    print(f"SARSA: avg_return = {sarsa_eval_ret:.2f}, success_rate = {sarsa_eval_sr:.1f}%")
    print(f"Expected SARSA: avg_return = {exp_eval_ret:.2f}, success_rate = {exp_eval_sr:.1f}%")

    env.close()
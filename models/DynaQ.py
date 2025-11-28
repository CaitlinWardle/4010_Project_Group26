import numpy as np
import csv
import random
import matplotlib.pyplot as plt
import os, sys

# allow "../" imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from random_tabular_maze_layout import TabularMazeLayout


class DynaQAgent:
    def __init__(
        self,
        env,
        num_episodes=500,
        gamma=0.99,
        epsilon=0.1,
        alpha=0.1,
        max_model_steps=10,
        epsilon_min=0.01,
        epsilon_decay=0.9995,
        render_interval=200,
        log_path=None,
    ):
        self.env = env
        self.num_episodes = num_episodes

        # RL hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha = alpha
        self.max_model_steps = max_model_steps

        # Exploration decay
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Diagnostics
        self.log_path = log_path
        self.render_interval = render_interval

        # for evaluation renders
        self.Q = None

    # ================================================================
    # Train using Dyna-Q
    # ================================================================
    def dyna_q_control(self):
        Q = {}
        model = {}

        episode_returns = []
        episode_lengths = []
        success_flags = []

        for ep in range(self.num_episodes):
            obs, info = self.env.reset()
            state = tuple(obs.tolist())
            done = False

            total_reward = 0
            steps = 0

            while not done:
                # init Q if missing
                if state not in Q:
                    Q[state] = np.zeros(self.env.action_space.n)

                # exploration
                if random.random() < self.epsilon:
                    action = self.env.action_space.sample()
                else:
                    action = int(np.argmax(Q[state]))

                # environment step
                obs, reward, terminated, truncated, info = self.env.step(action)
                next_state = tuple(obs.tolist())

                # ensure Q entry
                if next_state not in Q:
                    Q[next_state] = np.zeros(self.env.action_space.n)

                # TD target
                if terminated:
                    td_target = reward
                else:
                    td_target = reward + self.gamma * np.max(Q[next_state])

                # update Q
                Q[state][action] += self.alpha * (td_target - Q[state][action])

                # update model
                model[(state, action)] = (reward, next_state)

                # planning steps
                for _ in range(self.max_model_steps):
                    (s_m, a_m) = random.choice(list(model.keys()))
                    r_m, s2_m = model[(s_m, a_m)]

                    if s2_m not in Q:
                        Q[s2_m] = np.zeros(self.env.action_space.n)

                    td_target_model = r_m + self.gamma * np.max(Q[s2_m])
                    Q[s_m][a_m] += self.alpha * (td_target_model - Q[s_m][a_m])

                # advance
                state = next_state
                total_reward += reward
                steps += 1
                done = terminated or truncated

            # store statistics
            episode_returns.append(total_reward)
            episode_lengths.append(steps)
            success_flags.append(1 if self.env.outcome == "win" else 0)

            # decay epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            # logging
            if (ep + 1) % 100 == 0:
                avg_r = np.mean(episode_returns[-100:])
                avg_s = np.mean(success_flags[-100:]) * 100
                print(f"Episode {ep+1}/{self.num_episodes}, "
                      f"avg_return={avg_r:.2f}, success={avg_s:.1f}%, "
                      f"eps={self.epsilon:.3f}")

            # periodic render
            if (ep + 1) % self.render_interval == 0:
                self.Q = Q
                print("\n=== Rendered Evaluation Episode ===")
                self.run_eval_episode()

        return Q, {
            "returns": episode_returns,
            "lengths": episode_lengths,
            "success": success_flags
        }

    # ================================================================
    # Plot rolling success rate
    # ================================================================
    def plot_success_rate(self, stats, window=100, title="Dyna-Q Success Rate"):
        success = np.array(stats["success"])

        rolling_success = []
        for i in range(0, len(success), window):
            chunk = success[i:i+window]
            rolling_success.append(np.mean(chunk) * 100)

        plt.figure(figsize=(10, 4))
        plt.plot(rolling_success, marker='o')
        plt.title(f"{title} (averaged over {window} episodes)")
        plt.xlabel(f"Episode chunk ({window} episodes per point)")
        plt.ylabel("Success Rate (%)")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # ================================================================
    # Run a greedy evaluation episode (render ON)
    # ================================================================
    def run_eval_episode(self):
        eval_env = TabularMazeLayout("../layouts/fixed/simpler_maze_layout_1.csv", render_game=True)

        obs, info = eval_env.reset()
        state = tuple(obs.tolist())
        done = False
        total_reward = 0

        while not done:
            if state in self.Q:
                action = int(np.argmax(self.Q[state]))
            else:
                action = eval_env.action_space.sample()

            obs, reward, terminated, truncated, info = eval_env.step(action)
            eval_env.render()

            state = tuple(obs.tolist())
            total_reward += reward
            done = terminated or truncated

        print(f"[Eval Episode] outcome={eval_env.outcome}, reward={total_reward:.2f}")
        eval_env.close()


# ================================================================
# Stand-alone training launch
# ================================================================
if __name__ == "__main__":

    env = TabularMazeLayout("../layouts/fixed/simpler_maze_layout_1.csv", render_game=False)

    agent = DynaQAgent(
        env,
        gamma=0.95,
        alpha=0.4,
        epsilon=0.5,
        epsilon_decay=0.9995,
        epsilon_min=0.02,
        num_episodes=20000,
        max_model_steps=25,
        render_interval=1000,
        log_path="logs/dynaq_training.csv"
    )

    Q, stats = agent.dyna_q_control()
    agent.plot_success_rate(stats, window=200)

    # save model
    save_path = "../trained_models/DynaQ.npz"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    states = list(Q.keys())
    q_values = np.array([Q[s] for s in states], dtype=object)
    np.savez(save_path, states=states, q_values=q_values)

    print(f"\nModel saved - {save_path}")

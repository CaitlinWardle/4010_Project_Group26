import numpy as np
import csv
import random
import matplotlib.pyplot as plt
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from maze_layout import MazeLayout

class QLearning():
    def __init__(self, env, num_episodes=500, gamma=0.99, epsilon=0.1, alpha=0.1, log_path=None, state_mode="agent-pirate"):
        self.env = env
        self.num_episodes = num_episodes
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha = alpha
        self.log_path = log_path
        self.state_mode = state_mode
    
    def get_state(self):
        # return a discrete state key for the Q-table
        ax, ay = int(self.env.agent_pos[0]), int(self.env.agent_pos[1])
        if self.state_mode == "agent":
            return (ax, ay)
        elif self.state_mode == "agent-pirate":
            if self.env.pirate_pos is None:
                px, py = -1, -1
            else:
                px, py = int(self.env.pirate_pos[0]), int(self.env.pirate_pos[1])
            return (ax, ay, px, py)
        else:
            raise ValueError(f"Unknown state mode: {self.state_mode}")

    def Q_Learning(self):
        # Q table
        Q = {}

        # logs
        episode_returns = []
        episode_lengths = []
        success_flags = []

        for ep in range(self.num_episodes):
            obs, info = self.env.reset()
            # state = tuple(np.round(self.env.agent_pos).astype(int))
            state = self.get_state()
            done = False
            total_reward = 0
            steps = 0

            while not done:
                # epsilon-greedy action from current Q
                action = self.epsilon_greedy(state, self.epsilon, Q)

                # step environment
                obs_next, reward, terminated, truncated, info = self.env.step(action)
                # next_state = tuple(np.round(self.env.agent_pos).astype(int))
                next_state = self.get_state()
                done = terminated or truncated

                # ensure rows exist
                if state not in Q:
                    Q[state] = np.zeros(self.env.action_space.n, dtype=np.float32)
                if next_state not in Q:
                    Q[next_state] = np.zeros(self.env.action_space.n, dtype=np.float32)
                
                # TD target: r + gamma * max_a' Q(s', a') (0 if terminal)
                if done:
                    td_target = reward
                else:
                    td_target = reward + self.gamma * np.max(Q[next_state])

                # Q-learning update
                td_error = td_target - Q[state][action]
                Q[state][action] += self.alpha * td_error

                # move
                state = next_state
                total_reward += reward
                steps += 1

            # episode logs
            episode_returns.append(total_reward)
            episode_lengths.append(steps)
            success_flags.append(1 if self.env.outcome == "win" else 0)

            # progress updates
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(episode_returns[-20:])
                avg_s = np.mean(success_flags[-20:]) * 100
                print(f"Episode {ep+1}/{self.num_episodes}, average return: {avg_r:.2f}, sucess rate: {avg_s:.1f}%")

        # save stats in csv
        if self.log_path:
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "return", "length", "success"])
                for i in range(self.num_episodes):
                    writer.writerow([i + 1, episode_returns[i], episode_lengths[i], success_flags[i]])

        stats = { "returns": episode_returns, "lengths": episode_lengths, "success": success_flags }
        return Q, stats
        
    # pick action
    def epsilon_greedy(self, state, epsilon, Q):
        if state not in Q:
            Q[state] = np.zeros(self.env.action_space.n)

        if random.random() < epsilon:
            return self.env.action_space.sample()
        else:
            return int(np.argmax(Q[state]))
    
    # graph generation for report
    def analyze_qlearning_performance(self, stats, title="Q-Learning"):
        # extract arrays from stats dict for easier manipulation
        returns = np.array(stats["returns"])
        lengths = np.array(stats["lengths"])
        success = np.array(stats["success"])

        # smooth 1/2 or min 5
        if len(returns) > 20:
            window = max(1, len(returns) // 20)
        else:
            window = 5

        # moving average to smooth
        smooth_returns = np.convolve(returns, np.ones(window)/window, mode='valid')
        smooth_success = np.convolve(success, np.ones(window)/window, mode='valid')

        # create 2 side bny side graphs
        plt.figure(figsize=(12, 5))

        # episode reward returns
        plt.subplot(1, 2, 1)
        plt.plot(smooth_returns, color='tab:blue')
        plt.title(f"{title} - Rewards")
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")

        # episode win rate
        plt.subplot(1, 2, 2)
        plt.plot(smooth_success * 100, color='tab:orange')
        plt.title(f"{title} - Win Rate")
        plt.xlabel("Episode")
        plt.ylabel("Win Percent")

        # fix layout
        plt.tight_layout()
        plt.show()

        # print summary stats
        print("\nQ-Learning Summary")
        print(f"average return: {np.mean(returns):.2f}")
        print(f"average episode length: {np.mean(lengths):.1f}")
        print(f"success rate: {np.mean(success) * 100:.1f}%")

        return {
            "avg_return": np.mean(returns),
            "avg_length": np.mean(lengths),
            "success_rate": np.mean(success) * 100
        }
    
if __name__ == "__main__":
    env = MazeLayout("../layouts/fixed/simpler_maze_layout_1.csv", render_game=False)

    q_learning = QLearning(
        env,
        num_episodes=50000,
        gamma=0.99,
        epsilon=0.1,
        alpha=0.1,
        log_path="qlearning_results.csv",
        state_mode="agent-pirate",
    )

    Q, stats = q_learning.Q_Learning()
    results = q_learning.analyze_qlearning_performance(stats)
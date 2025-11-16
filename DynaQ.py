import numpy as np
import csv
import random
import matplotlib.pyplot as plt

from maze_layout import MazeLayout


class DynaQAgent():
    def __init__(self, env, num_episodes=500,
                 gamma=0.99, epsilon=0.1, alpha=0.1,
                 max_model_steps=10, log_path=None):

        self.env = env
        self.num_episodes = num_episodes
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha = alpha
        self.max_model_steps = max_model_steps
        self.log_path = log_path

    def dyna_q_control(self):
        Q = {}
        model = {}  # (s,a) -> (reward, next_state)

        # Logging arrays
        episode_returns = []
        episode_lengths = []
        success_flags = []

        for ep in range(self.num_episodes):
            obs, info = self.env.reset()
            state = obs["local_view"].tobytes()
            done = False
            episode_length = 0
            total_reward = 0
            steps = 0

            while not done:
                episode_length +=1
                if state not in Q:
                    Q[state] = np.zeros(self.env.action_space.n)

                if random.random() < self.epsilon:
                    action =  self.env.action_space.sample()
                else:
                    action = int(np.argmax(Q[state]))
                
                obs, reward, terminated, truncated, info = self.env.step(action)
                
                next_state = obs["local_view"].tobytes()

                # initialize Q values if needed
                if state not in Q:
                    Q[state] = np.zeros(self.env.action_space.n)
                if next_state not in Q:
                    Q[next_state] = np.zeros(self.env.action_space.n)

                if terminated:
                    td_target = reward
                else:
                    td_target = reward + self.gamma * np.max(Q[next_state])

                Q[state][action] += self.alpha * (td_target - Q[state][action])

                model[(state, action)] = (reward, next_state)

                for _ in range(self.max_model_steps):
                    (s_m, a_m) = random.choice(list(model.keys()))
                    r_m, s2_m = model[(s_m, a_m)]

                    if s2_m not in Q:
                        Q[s2_m] = np.zeros(self.env.action_space.n)

                    td_target_model = r_m + self.gamma * np.max(Q[s2_m])
                    Q[s_m][a_m] += self.alpha * (td_target_model - Q[s_m][a_m])

                state = next_state
                total_reward += reward
                steps += 1
                done = terminated or truncated

            #store for analysis 
            episode_returns.append(total_reward)
            episode_lengths.append(episode_length)
            success_flags.append(1 if env.outcome == "win" else 0)

            #progress updates
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(episode_returns[-100:])
                avg_s = np.mean(success_flags[-100:]) * 100
                print(f"Episode {ep+1}/{self.num_episodes}, average return: {avg_r:.2f}, success rate: {avg_s:.1f}%")

        #save stats in csv
        if self.log_path:
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "return", "length", "success"])
                for i in range(self.num_episodes):
                    writer.writerow([i + 1, episode_returns[i], episode_lengths[i], success_flags[i]])

        stats = { "returns": episode_returns, "lengths": episode_lengths, "success": success_flags}
        return Q, stats


    def analyze_dyna_q_performance(self, stats, title="Dyna-Q"):
        returns = np.array(stats["returns"])
        lengths = np.array(stats["lengths"])
        success = np.array(stats["success"])


        plt.figure(figsize=(12, 5))

        # REWARD CURVE
        plt.subplot(1, 2, 1)
        plt.plot(returns)
        plt.title(f"{title} Rewards")
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")

        # SUCCESS CURVE
        plt.subplot(1, 2, 2)
        plt.plot(success * 100)
        plt.title(f"{title} Win Rate")
        plt.xlabel("Episode")
        plt.ylabel("Win %")

        plt.tight_layout()
        plt.show()

        print("\nDyna-Q Summary")
        print(f"Avg return: {np.mean(returns):.2f}")
        print(f"Avg length: {np.mean(lengths):.1f}")
        print(f"Success rate: {np.mean(success) * 100:.1f}%")

        return {
            "avg_return": np.mean(returns),
            "avg_length": np.mean(lengths),
            "success_rate": np.mean(success) * 100
        }

    def run_learned_model(self, Q, num_episodes=5):
        print("\nRunning Learned Model:")
        self.env = MazeLayout("maze_layout.csv", render_game=True)

        for ep in range(num_episodes):
            obs, info = self.env.reset()
            state = obs["local_view"].tobytes()
            done = False
            total_reward = 0
            steps = 0

            while not done:
                if state not in Q:
                    action = self.env.action_space.sample()
                else:
                    action = int(np.argmax(Q[state]))

                obs, reward, terminated, truncated, info = self.env.step(action)
                next_state = obs["local_view"].tobytes()

                state = next_state
                total_reward += reward
                steps += 1
                done = terminated or truncated

                self.env.render()

            print(f"Episode {ep+1}/{num_episodes}, {self.env.outcome}, Reward: {total_reward:.2f}, Steps: {steps}")

if __name__ == "__main__":
    env = MazeLayout("simpler_maze_layout.csv", render_game=False)

    dynaq = DynaQAgent(
        env,
        num_episodes=1000,
        gamma=0.5,
        epsilon=0.01,
        alpha=0.7,
        max_model_steps=20,
        log_path="dynaq_results.csv"
    )

    Q, stats = dynaq.dyna_q_control()

    results = dynaq.analyze_dyna_q_performance(stats)

    dynaq.run_learned_model(Q, num_episodes=5, render=True)

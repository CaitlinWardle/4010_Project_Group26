import numpy as np
import csv
import random

#analysis for report?
import matplotlib.pyplot as plt

from maze_layout import MazeLayout

class MonteCarlo():
    def __init__(self, env, num_episodes=500, gamma=0.99, epsilon=0.1, alpha=0.1, log_path=None):
        self.env = env
        self.num_episodes= num_episodes
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha = alpha
        self.log_path = log_path


    #first visit monte carlo
    def monte_carlo_control(self):
        #Q table as a plain dict, keys are states like (x, y), values are np arrays of action value
        Q = {}
        #lists to store metrics per episode for plots and csv logs
        episode_returns = []
        episode_lengths = []
        success_flags =[]

        # main training loop over whole episodes
        for ep in range(self.num_episodes):
            obs, info = env.reset()
            #agent int grid coors as the stae
            state = tuple(np.round(env.agent_pos).astype(int))
            done= False
            episode= []
            total_reward = 0

            #GEnerate a full episode
            while not done:
                #pick action
                action = self.epsilon_greedy(state,self.epsilon,Q)
                obs, reward, terminated, truncated, info =  env.step(action)
                next_state = tuple(np.round(env.agent_pos).astype(int))

                #record 
                episode.append((state, action, reward))

                state = next_state
                total_reward += reward
                done = terminated or truncated

            #MC updates
            G = 0
            visited = set()
            #iterate reversed so we get G from the end of epsode
            for t in reversed(range(len(episode))):
                s, a, r = episode[t]
                #update discounted return
                G = self.gamma * G +  r
                #only updare first visit of (s,a)
                if (s, a) not in visited:
                    visited.add((s, a))
                    if s not in Q:
                        Q[s] = np.zeros(env.action_space.n)
                    Q[s][a] = Q[s][a] +self.alpha * (G - Q[s][a])
            #store for analisis 
            episode_returns.append(total_reward)
            episode_lengths.append(len(episode ))
            success_flags.append(1 if env.outcome == "win" else 0)

            #progress updates
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(episode_returns[-20:])
                avg_s = np.mean(success_flags[-20:]) * 100
                print(f"Episode {ep+1}/{self.num_episodes}, average return: {avg_r:.2f}, success rate: {avg_s:.1f}%")

        #save statsin csv
        if self.log_path:
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "return", "length", "success"])
                for i in range(self.num_episodes):
                    writer.writerow([i + 1, episode_returns[i], episode_lengths[i], success_flags[i]])

        stats = { "returns": episode_returns, "lengths": episode_lengths, "success": success_flags}
        return Q, stats

    #pick action by eps greedy wrt current q
    def epsilon_greedy(self, state, epsilon,Q):
            #init state row if we havent seen before
            if state not in Q:
                Q[state] = np.zeros(env.action_space.n)

            #do exploration with prob epsilon, otherwise take argmax action
            if random.random() < epsilon:
                return env.action_space.sample()
            else:
                return int(np.argmax(Q[state]))

    #nice graphs for report
    def analyze_mc_performance(self, stats, title="MonteCarlo"):
        #extract arrays from stats dict for easier manipulation
        returns =np.array(stats["returns"])
        lengths = np.array(stats["lengths"])
        success = np.array(stats["success"])

        #smooth 1/2 or min 5
        if len(returns) > 20:
            window = max(1, len(returns) // 20)
        else:
            window = 5

        #moving average to smooth
        smooth_returns = np.convolve(returns, np.ones(window)/window, mode='valid')
        smooth_success = np.convolve(success, np.ones(window)/window, mode='valid')

        #create 2 side by side graphs
        plt.figure(figsize=(12,5))

        #EPisode reward returns
        plt.subplot(1,2,1)
        plt.plot(smooth_returns, color='tab:blue')
        plt.title(f"{title} - Rewards")
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")

        #epsidoe win rate
        plt.subplot(1,2,2)
        plt.plot(smooth_success * 100, color='tab:orange')
        plt.title(f"{title} - Win Rate")
        plt.xlabel("Episode")
        plt.ylabel("Win percent")

        #fix layout
        plt.tight_layout()
        plt.show()

        # Print summary stats
        print("\nMonteCarl Summery")
        print(f"average return: {np.mean(returns):.2f}")
        print(f"average episode length: {np.mean(lengths):.1f}")
        print(f"successrate: {np.mean(success)*100:.1f}%")

        return {
            "avg_return": np.mean(returns),
            "avg_length": np.mean(lengths),
            "success_rate": np.mean(success) * 100
        }



if __name__ == "__main__":
    env = MazeLayout("simpler_maze_layout.csv", render_game=False)

    montecarlo = MonteCarlo(
        env,
        num_episodes=50000,
        gamma=0.99,
        epsilon=0.1,
        alpha=0.1,
        log_path="montecarlo_results.csv"
    )

    Q, stats= montecarlo.monte_carlo_control()
    results = montecarlo.analyze_mc_performance(stats)

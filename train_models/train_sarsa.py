import numpy as np
import random
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from multi_seed_env import MultiSeedTabularEnv

class Sarsa:
    def __init__(
        self,
        total_timesteps = 500_000,
        gamma = 0.99,
        epsilon = 0.25,
        epsilon_decay = 0.999,
        epsilon_min = 0.05,
        alpha = 0.1,
    ):
        self.total_timesteps = total_timesteps
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.alpha = alpha

    def train(self):
        env = MultiSeedTabularEnv(render_game=False)
        Q = {}
        stats = {
            "returns": [],
            "successes": [],
        }

        step_count = 0
        episode_count = 0

        while step_count < self.total_timesteps:
            episode_count += 1
            obs, _ = env.reset()
            state = tuple(obs.tolist())
            if state not in Q:
                Q[state] = np.zeros(env.action_space.n)
            if random.random() < self.epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(Q[state]))
            done = False
            total_reward = 0.0
            steps = 0

            while not done and step_count < self.total_timesteps:
                obs_next, reward, terminated, truncated, _ = env.step(action)
                next_state = tuple(obs_next.tolist())
                if next_state not in Q:
                    Q[next_state] = np.zeros(env.action_space.n)
                if random.random() < self.epsilon:
                    next_action = env.action_space.sample()
                else:
                    next_action = int(np.argmax(Q[next_state]))
                td_target = reward if terminated else reward + self.gamma * Q[next_state][next_action]
                Q[state][action] += self.alpha * (td_target - Q[state][action])

                state, action = next_state, next_action
                total_reward += reward
                steps += 1
                step_count += 1

                if step_count >= self.total_timesteps:
                    truncated = True

                done = terminated or truncated

            snapshot = env.episode_info()
            snapshot["steps"] = steps
            
            success_flag = 1 if snapshot.get("outcome") == "win" else 0
            stats["returns"].append(float(total_reward))
            stats["successes"].append(success_flag)
            
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if step_count // 50000 != (step_count - steps) // 50000:
                recent_returns = np.mean(stats["returns"][-min(len(stats["returns"]), 200):]) if stats["returns"] else 0.0
                recent_success = np.mean(stats["successes"][-min(len(stats["successes"]), 200):]) * 100 if stats["successes"] else 0.0
                print(
                    f"[SARSA] steps={step_count}/{self.total_timesteps} | episodes={episode_count} | "
                    f"avg_return(last200)={recent_returns:.2f} | success={recent_success:.1f}% | eps={self.epsilon:.3f}"
                )

        save_path = ROOT_DIR / "trained_models" / "SARSA.npz"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        states = list(Q.keys())
        q_values = np.array([Q[s] for s in states], dtype=object)
        np.savez(save_path, states=states, q_values=q_values)

        print(f"\nModel saved - {save_path}")


if __name__ == "__main__":
    model = Sarsa()
    model.train()

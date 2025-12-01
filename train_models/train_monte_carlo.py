import random
import numpy as np
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from multi_seed_env import MultiSeedTabularEnv


class MonteCarlo:
    def __init__(
        self,
        total_timesteps: int = 500_000,
        gamma: float = 0.99,
        epsilon: float = 0.15,
        alpha: float = 0.1,
    ):
        self.total_timesteps = total_timesteps
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha = alpha

    def train(self):
        env = MultiSeedTabularEnv(render_game=False)
        #Q table as a plain dict, keys are states like (x, y), values are np arrays of action value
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
            done = False
            episode = []
            total_reward = 0.0
            steps = 0

            #Generate a full episode
            while not done and step_count < self.total_timesteps:
                if state not in Q:
                    Q[state] = np.zeros(env.action_space.n)
                #pick action
                if random.random() < self.epsilon:
                    action = env.action_space.sample()
                else:
                    action = int(np.argmax(Q[state]))
                obs_next, reward, terminated, truncated, _ = env.step(action)
                next_state = tuple(obs_next.tolist())

                #record
                episode.append((state, action, reward))
                state = next_state
                total_reward += reward
                steps += 1
                step_count += 1

                if step_count >= self.total_timesteps:
                    truncated = True

                done = terminated or truncated

            #MC updates
            G = 0.0
            visited = set()
            #iterate reversed so we get G from the end of epsode
            for t in reversed(range(len(episode))):
                s, a, r = episode[t]
                G = self.gamma * G + r
                #only update first visit of (s,a)
                if (s, a) not in visited:
                    visited.add((s, a))
                    if s not in Q:
                        Q[s] = np.zeros(env.action_space.n, dtype=np.float32)
                    Q[s][a] += self.alpha * (G - Q[s][a])

            snapshot = env.episode_info()
            snapshot["steps"] = steps
            
            success_flag = 1 if snapshot.get("outcome") == "win" else 0
            stats["returns"].append(float(total_reward))
            stats["successes"].append(success_flag)
            
            if step_count // 50000 != (step_count - steps) // 50000:
                recent_returns = np.mean(stats["returns"][-min(len(stats["returns"]), 200):]) if stats["returns"] else 0.0
                recent_success = np.mean(stats["successes"][-min(len(stats["successes"]), 200):]) * 100 if stats["successes"] else 0.0
                print(
                    f"[MonteCarlo] steps={step_count}/{self.total_timesteps} | episodes={episode_count} | "
                    f"avg_return(last200)={recent_returns:.2f} | success={recent_success:.1f}%"
                )

        save_path = ROOT_DIR / "trained_models" / "MonteCarlo.npz"

        states = list(Q.keys())
        q_values = np.array([Q[s] for s in states], dtype=object)
        np.savez(save_path, states=states, q_values=q_values)

        print(f"\nModel saved - {save_path}")


if __name__ == "__main__":
    model = MonteCarlo()
    model.train()

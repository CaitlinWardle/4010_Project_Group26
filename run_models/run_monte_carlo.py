import time
import numpy as np

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from multi_seed_env import MultiSeedTabularEnv


MODEL_PATH = "trained_models/MonteCarlo.npz"


def load_q_table(path: str):
    data = np.load(path, allow_pickle=True)
    states = data["states"]
    q_vals = data["q_values"]

    Q = {}
    for s, q in zip(states, q_vals):
        Q[tuple(s)] = q
    return Q


def run_learned_model(Q, episodes: int = 5, sleep_time: float = 0.15):
    env = MultiSeedTabularEnv(render_game=True)

    for ep in range(episodes):
        obs, info = env.reset()
        state = tuple(obs.tolist())
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = int(np.argmax(Q.get(state, np.zeros(env.action_space.n))))
            obs, reward, terminated, truncated, info = env.step(action)

            state = tuple(obs.tolist())
            total_reward += reward
            done = terminated or truncated
            steps += 1

            env.render()
            time.sleep(sleep_time)

        print(f"Episode {ep+1}/{episodes}: {env.outcome}, Reward={total_reward:.2f}, Steps={steps}")


if __name__ == "__main__":
    Q = load_q_table(MODEL_PATH)
    print(f"Loaded model with {len(Q)} states")
    run_learned_model(Q, episodes=5, sleep_time=0.15)

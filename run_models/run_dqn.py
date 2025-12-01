from stable_baselines3 import DQN

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


from random_maze_layout import MazeLayout


MODEL_PATH = ROOT_DIR / "trained_models" / "dqn_model.zip"
MAZE_PATH = ROOT_DIR / "layouts" / "random" / "simpler_maze_layout.csv"


def run_trained_model(episodes: int = 5):
    env = MazeLayout(MAZE_PATH, render_game=True)
    model = DQN.load(MODEL_PATH)

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        print(f"\n--- running episode {ep+1} ---")

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            env.render()
            total_reward += reward
            steps += 1
            done = terminated or truncated

        print(f"episode {ep+1} finished | reward={total_reward:.2f} | steps={steps}")

    env.close()


if __name__ == "__main__":
    run_trained_model(episodes=5)

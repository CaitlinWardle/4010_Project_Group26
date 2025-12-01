import os
import sys

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from random_maze_layout import MazeLayout

def make_env(render_game: bool = False):
    return MazeLayout(ROOT_DIR / "layouts" / "random" / "simpler_maze_layout.csv", render_game=render_game)

def train_dqn(total_timesteps: int = 500_000):
    def make_monitored_env():
        return Monitor(make_env(render_game=False))

    env = DummyVecEnv([make_monitored_env])
    env = VecMonitor(env)

    model = DQN(
        "MultiInputPolicy",
        env,
        learning_rate=1e-4,
        verbose=1,
        buffer_size=200_000,
        learning_starts=3_000,
        batch_size=64,
        gamma=0.8,
        train_freq=4,
        target_update_interval=2_000,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
    )

    model.learn(total_timesteps=total_timesteps)
    save_path = ROOT_DIR / "trained_models" / "dqn_model"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)

    print(f"[DQN] Training complete.")

if __name__ == "__main__":
    train_dqn()

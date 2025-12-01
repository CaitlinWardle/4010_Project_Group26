import os
import sys

from stable_baselines3 import PPO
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

def train_ppo(total_timesteps: int = 500_000):
    def make_monitored_env():
        return Monitor(make_env(render_game=False))

    env = DummyVecEnv([make_monitored_env])
    env = VecMonitor(env)

    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=64,
        gamma=0.8,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    model.learn(total_timesteps=total_timesteps)
    save_path = ROOT_DIR / "trained_models" / "ppo_model"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)


    print(f"[PPO] Training complete.")


if __name__ == "__main__":
    train_ppo()

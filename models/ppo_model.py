import os, sys
import csv
import numpy as np
import matplotlib.pyplot as plt

import gymnasium as gym
from stable_baselines3 import PPO

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from random_maze_layout import MazeLayout


# ============================================================
#  Callback: Logs reward + success each episode to CSV
# ============================================================
class MazeTrainingCallback(BaseCallback):
    def __init__(self, log_file="ppo_training_log.csv", verbose=1):
        super().__init__(verbose)
        self.log_file = log_file

        # Create CSV file with header
        with open(self.log_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "reward", "length", "success"])

        self.ep_count = 0
        self.last100_rewards = []
        self.last100_success = []

    def _on_step(self):
        info = self.locals["infos"][0]

        # This only works when using Monitor + VecMonitor
        if "episode" in info:
            ep_info = info["episode"]
            reward = ep_info["r"]
            length = ep_info["l"]
            success = 1 if info.get("outcome") == "win" else 0

            self.ep_count += 1

            # Rolling window stats
            self.last100_rewards.append(reward)
            self.last100_success.append(success)
            if len(self.last100_rewards) > 100:
                self.last100_rewards.pop(0)
                self.last100_success.pop(0)

            avg100_reward = np.mean(self.last100_rewards)
            avg100_success = np.mean(self.last100_success) * 100

            if self.verbose > 0:
                print(f"[Episode {self.ep_count}] "
                      f"Reward={reward:.2f}, Len={length}, Success={success}, "
                      f"Avg100-R={avg100_reward:.2f}, Avg100-S={avg100_success:.1f}%")

            # Write episode info to CSV
            with open(self.log_file, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([self.ep_count, reward, length, success])

        return True



# ============================================================
#  Plot training curves
# ============================================================
def plot_training(csv_file="ppo_training_log.csv", window=100):
    episodes = []
    rewards = []
    success = []

    with open(csv_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            success.append(float(row["success"]))

    rewards = np.array(rewards)
    success = np.array(success)

    if len(rewards) >= window:
        smooth_rewards = np.convolve(rewards, np.ones(window) / window, mode="valid")
        smooth_success = np.convolve(success, np.ones(window) / window, mode="valid")
    else:
        smooth_rewards = rewards
        smooth_success = success

    plt.figure(figsize=(14, 5))

    # Avg Return
    plt.subplot(1, 2, 1)
    plt.plot(smooth_rewards, color="blue")
    plt.title("PPO — Average Return")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.grid(True)

    # Success Rate
    plt.subplot(1, 2, 2)
    plt.plot(smooth_success * 100, color="orange")
    plt.title("PPO — Win Rate (%)")
    plt.xlabel("Episode")
    plt.ylabel("Success Rate (%)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    print("\n=== Final Summary ===")
    print(f"Final Smoothed Return: {smooth_rewards[-1]:.2f}")
    print(f"Final Smoothed Success Rate: {smooth_success[-1] * 100:.1f}%")



# ============================================================
#  ENV FACTORY (no wrappers here)
# ============================================================
def make_env():
    return MazeLayout("../layouts/random/simpler_maze_layout.csv", render_game=False)



# ============================================================
#  MAIN: Train PPO
# ============================================================
if __name__ == "__main__":

    # Must wrap with Monitor inside each env
    def make_monitored_env():
        return Monitor(make_env())

    # Create vectorized monitored env
    env = DummyVecEnv([make_monitored_env])
    env = VecMonitor(env)     # Needed for episodic stats reporting

    # Create PPO model
    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log="./ppo_tb/",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.8,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    # Episode logging callback
    log_callback = MazeTrainingCallback("ppo_training_log.csv", verbose=1)

    # Checkpoint every 50k steps
    checkpoint_callback = CheckpointCallback(
        save_freq=1_000_000,
        save_path="./checkpoints/",
        name_prefix="ppo_maze"
    )

    # Train
    model.learn(
        total_timesteps=500_000,
        callback=[log_callback, checkpoint_callback]
    )

    # Save final model
    model.save("../trained_models/ppo_egocentric_maze_final")
    print("\nTraining Complete! Saved as ppo_egocentric_maze_final.zip")

    # ==============================================
    # Plot training results
    # ==============================================
    plot_training("ppo_training_log.csv", window=100)

    # ==============================================
    # Test policy (rendering ON)
    # ==============================================
    test_env = MazeLayout("../layouts/random/simpler_maze_layout.csv", render_game=True)

    for ep in range(3):
        obs, info = test_env.reset()
        done = False
        total_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            obs, reward, terminated, truncated, info = test_env.step(int(action))
            test_env.render()
            total_reward += reward
            done = terminated or truncated

    test_env.close()

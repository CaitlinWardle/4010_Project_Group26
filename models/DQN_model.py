import os, sys
import csv
import numpy as np
import matplotlib.pyplot as plt

import gymnasium as gym
from stable_baselines3 import DQN

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback


sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from random_maze_layout import MazeLayout


class MazeTrainingCallback(BaseCallback):
    def __init__(self, log_file="dqn_training_log.csv",verbose=1):
        super().__init__(verbose)
        self.log_file=log_file

        #create CSV file with header
        with open(self.log_file,"w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["episode","reward","length","success"])

        self.ep_count=0
        self.last100_rewards=[]
        self.last100_success=[]

    def _on_step(self):
        info = self.locals["infos"][0]

        #log when ep is over
        if "episode" in info:
            ep_info=info["episode"]
            reward=ep_info["r"]
            length=ep_info["l"]
            success=1 if info.get("outcome")=="win" else 0

            self.ep_count += 1

            #store last 100
            self.last100_rewards.append(reward)
            self.last100_success.append(success)
            if len(self.last100_rewards) >100:
                self.last100_rewards.pop(0)
                self.last100_success.pop(0)

            avg100_reward=np.mean(self.last100_rewards)
            avg100_success=np.mean(self.last100_success)

            #print progress updates
            if self.verbose:
                print(f"[Episode {self.ep_count}] "
                      f"R={reward:.2f}, L={length}, Success={success}, "
                      f"Avg100_R={avg100_reward:.2f}, Avg100_S={avg100_success*100:.1f}%")

            #write episode to csv file
            with open(self.log_file,"a",newline="") as f:
                w = csv.writer(f)
                w.writerow([self.ep_count,reward,length,success])

        return True



def plot_training(csv_file="dqn_training_log.csv", window=100):
    episodes,rewards,success=[],[],[]

    #read csv
    with open(csv_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            success.append(float(row["success"]))

    rewards=np.array(rewards)
    success=np.array(success)

    #smooth noise
    if len(rewards)>=window:
        smooth_rewards=np.convolve(rewards, np.ones(window)/window, mode="valid")
        smooth_success=np.convolve(success, np.ones(window)/window, mode="valid")
    else:
        smooth_rewards=rewards
        smooth_success=success

    plt.figure(figsize=(14,5))
    #graph 1 for rewards
    plt.subplot(1,2,1)
    plt.plot(smooth_rewards, color="blue")
    plt.title("DQN — Average Return")
    plt.grid(True)
    #graph 2 for wins
    plt.subplot(1,2,2)
    plt.plot(smooth_success * 100, color="orange")
    plt.title("DQN — Win Rate (%)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()
    #print final values
    print("\nFinal Summary")
    print(f"Final Smoothed Return:{smooth_rewards[-1]:.2f}")
    print(f"Final Smoothed Success Rate:{smooth_success[-1]*100:.1f}%")


def make_env():
    return MazeLayout("../layouts/random/simpler_maze_layout.csv", render_game=False)

if __name__ == "__main__":

    def make_monitored_env():
        return Monitor(make_env())

    env = DummyVecEnv([make_monitored_env])
    env = VecMonitor(env)

    model = DQN(
        "MultiInputPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        buffer_size=200_000,
        learning_starts=3000,
        batch_size=64,
        gamma=0.8,
        train_freq=4,
        target_update_interval=2000,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        tensorboard_log="./dqn_tb/"
    )

    log_callback =MazeTrainingCallback("dqn_training_log.csv",verbose=1)

    checkpoint_callback= CheckpointCallback(
        save_freq=500_000,
        save_path="./checkpoints/",
        name_prefix="dqn_maze"
    )

    #Train
    model.learn(
        total_timesteps=600_000,
        callback=[log_callback, checkpoint_callback]
    )

    model.save("../trained_models/dqn_egocentric_maze_final")
    print("\nTraining complete! Model saved: dqn_egocentric_maze_final.zip")

    #Plot results
    plot_training("dqn_training_log.csv", window=100)

    #test policy
    test_env =MazeLayout("../layouts/random/simpler_maze_layout.csv", render_game=True)

    for ep in range(3):
        obs, info =test_env.reset()
        done =False
        total_reward =0

        while not done:
            action, x=model.predict(obs, deterministic=True)
            obs,reward,terminated,truncated,info=test_env.step(int(action))
            test_env.render()
            total_reward +=reward
            done =terminated or truncated

        print(f"Episode reward: {total_reward:.2f}")

    test_env.close()

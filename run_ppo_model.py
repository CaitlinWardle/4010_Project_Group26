import time
from stable_baselines3 import PPO
from random_maze_layout import MazeLayout

model_path = "../trained_models/ppo_egocentric_maze_final.zip"
maze_path = "layouts/random/maze_layout.csv"

def run_trained_model(episodes=5, sleep_time=0.08):
    env = MazeLayout(maze_path, render_game=True)  # env with render
    model = PPO.load(model_path)                   # load model

    for ep in range(episodes):
        obs, info = env.reset()                    # reset env
        done = False
        total_reward = 0
        print(f"\n--- running episode {ep+1} ---")

        while not done:
            action, _ = model.predict(obs, deterministic=True)  # choose action
            obs, reward, terminated, truncated, info = env.step(int(action))
            env.render()                                        # show frame
            total_reward += reward
            done = terminated or truncated
            time.sleep(sleep_time)                              # slow view

        print(f"episode {ep+1} finished with total reward = {total_reward:.2f}")

    env.close()

if __name__ == "__main__":
    run_trained_model(episodes=5, sleep_time=0.08)

import random
from tabular_maze_layout import TabularMazeLayout
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


SEED_LAYOUTS = [
    ROOT_DIR / "layouts" / "fixed" / "simpler_maze_layout_1.csv",
    ROOT_DIR / "layouts" / "fixed" / "simpler_maze_layout_1.csv",
    ROOT_DIR / "layouts" / "fixed" / "simpler_maze_layout_1.csv",
    ROOT_DIR / "layouts" / "fixed" / "simpler_maze_layout_1.csv",
]

class MultiSeedTabularEnv:
    def __init__(self, render_game: bool = False):
        self.envs = [TabularMazeLayout(path, render_game=render_game) for path in SEED_LAYOUTS]
        self.order = list(range(len(self.envs)))
        random.shuffle(self.order)
        self._cursor = 0
        self.current_env: TabularMazeLayout | None = None
        self.outcome: str | None = None
        self.action_space = self.envs[0].action_space

    def _next_env(self) -> TabularMazeLayout:
        if self._cursor % len(self.envs) == 0:
            random.shuffle(self.order)
        env = self.envs[self.order[self._cursor % len(self.envs)]]
        self._cursor += 1
        return env
    
    def render(self):
        self.current_env.render()

    def reset(self):
        self.current_env = self._next_env()
        obs, info = self.current_env.reset()
        self.outcome = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.current_env.step(action)
        self.outcome = self.current_env.outcome
        return obs, reward, terminated, truncated, info

    def episode_info(self):
        env = self.current_env
        collected = len(env._init_treasures) - len(env.treasures)
        return {
            "steps": env.step_count,
            "treasures": collected,
            "outcome": env.outcome,
        }

    def close(self):
        for env in self.envs:
            if hasattr(env, "close"):
                env.close()
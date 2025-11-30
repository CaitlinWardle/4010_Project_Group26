import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
import heapq
import random
import time

class MazeLayout(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 3}

    def __init__(self, csv_path, render_game=False):
        super().__init__()
        self.csv_path = csv_path
        self.render_game = render_game
        if self.render_game:
            pygame.init()
        self.clock = pygame.time.Clock()
        self.cell_size = 25

        self.grid = self.load_maze(csv_path)
        self.height = len(self.grid)
        self.width = len(self.grid[0])

        self.agent_speed = 1
        self.vision = 3
        self.outcome = None
        self.panel_width = 200

        if self.render_game:
            self.window = pygame.display.set_mode(
                (self.width * self.cell_size + self.panel_width,
                 self.height * self.cell_size)
            )

        self.walls = []
        self.treasures = {}
        self.empty_cells = []

        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):
                if cell == "+":
                    self.walls.append((x, y))
                elif cell == "T":
                    self.treasures[(x, y)] = 3
                else:
                    self.empty_cells.append((x, y))

        self._init_treasures = dict(self.treasures)

        self.agent_pos = None
        self.goal_pos = None
        self.pirate_pos = None

        self.step_count = 0
        self.visited_positions = set()
        self.total_reward = 0.0
        self.treasures_collected = 0
        self.goal_reward = 10.0

        obs_size = 2 * self.vision + 1
        self.observation_space = spaces.Dict({
            "local_view": spaces.Box(
                0, 1, shape=(obs_size, obs_size, 5), dtype=np.float32
            ),
        })

        self.action_space = gym.spaces.Discrete(4)

        self.action_to_direction = {
            0: np.array([self.agent_speed, 0]),
            1: np.array([0, self.agent_speed]),
            2: np.array([-self.agent_speed, 0]),
            3: np.array([0, -self.agent_speed]),
        }

    def load_maze(self, path):
        with open(path, 'r') as f:
            return np.array(list(csv.reader(f)))

    def _get_obs(self):
        return {"local_view": self._get_local_view()}

    def _get_local_view(self):
        obs_size = 2 * self.vision + 1
        grid_obs = np.zeros((obs_size, obs_size, 5), dtype=np.float32)
        agent_cell = (int(self.agent_pos[0]), int(self.agent_pos[1]))

        for yd in range(-self.vision, self.vision + 1):
            for xd in range(-self.vision, self.vision + 1):
                gx, gy = agent_cell[0] + xd, agent_cell[1] + yd
                lx, ly = xd + self.vision, yd + self.vision
                if not (0 <= gx < self.width and 0 <= gy < self.height):
                    continue

                cell = self.grid[gy][gx]
                if cell == '+':
                    grid_obs[ly, lx, 0] = 1
                elif cell == 'G':
                    grid_obs[ly, lx, 1] = 1
                elif cell == 'P':
                    grid_obs[ly, lx, 2] = 1
                elif (gx, gy) in self.treasures:
                    grid_obs[ly, lx, 3] = 1
                if (gx, gy) in self.visited_positions:
                    grid_obs[ly, lx, 4] = 1

        return grid_obs

    def _get_info(self):
        return {
            "distance": np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)
        }

    def render(self):
        if not self.render_game:
            return
        pygame.event.pump()
        self.window.fill((71, 52, 4))

        for wall in self.walls:
            pygame.draw.rect(
                self.window, (173, 128, 21),
                pygame.Rect(wall[0] * self.cell_size, wall[1] * self.cell_size,
                            self.cell_size, self.cell_size))

        for (x, y), value in self.treasures.items():
            ci = 155 + (value * 20)
            color = (ci, int(ci * 0.84), 0)
            pygame.draw.circle(
                self.window, color,
                (int((x + 0.5) * self.cell_size),
                 int((y + 0.5) * self.cell_size)),
                self.cell_size // 4,
            )

        pygame.draw.circle(
            self.window, (66, 212, 70),
            (int(self.goal_pos[0] * self.cell_size),
             int(self.goal_pos[1] * self.cell_size)),
            self.cell_size // 3,
        )

        pygame.draw.circle(
            self.window, (20, 60, 200),
            (int(self.pirate_pos[0] * self.cell_size),
             int(self.pirate_pos[1] * self.cell_size)),
            self.cell_size // 3,
        )

        pygame.draw.circle(
            self.window, (179, 43, 16),
            (int(self.agent_pos[0] * self.cell_size),
             int(self.agent_pos[1] * self.cell_size)),
            self.cell_size // 3,
        )

        if self.outcome in ("win", "lose"):
            color = (0, 255, 0) if self.outcome == "win" else (255, 0, 0)
            msg = "You WON!" if self.outcome == "win" else "You Died"
            overlay = pygame.Surface(self.window.get_size())
            overlay.set_alpha(180)
            overlay.fill(color)
            self.window.blit(overlay, (0, 0))
            font = pygame.font.SysFont("Ariel", 72, bold=True)
            ts = font.render(msg, True, (255, 255, 255))
            tr = ts.get_rect(center=(self.window.get_width() // 2,
                                     self.window.get_height() // 2))
            self.window.blit(ts, tr)

        local_view = self._get_local_view()
        obs_size = local_view.shape[0]
        cell_size = 16
        margin = 30
        start_x = self.width * self.cell_size + margin
        start_y = margin

        pygame.draw.rect(
            self.window, (25, 25, 25),
            pygame.Rect(self.width * self.cell_size, 0,
                        self.panel_width, self.height * self.cell_size)
        )

        layer_colors = [
            (100, 100, 100),
            (66, 212, 70),
            (20, 60, 200),
            (255, 215, 0),
            (150, 50, 50)
        ]
        layer_names = ["Walls", "Goal", "Pirate", "Treasure", "Visited"]
        font = pygame.font.SysFont("Arial", 16)

        for i in range(local_view.shape[2]):
            layer = local_view[:, :, i]
            lx = start_x
            ly = start_y + i * (obs_size * cell_size + 30)

            label = font.render(layer_names[i], True, (255, 255, 255))
            self.window.blit(label, (lx, ly - 20))

            for y in range(obs_size):
                for x in range(obs_size):
                    val = layer[y, x]
                    color = layer_colors[i] if val > 0 else (0, 0, 0)
                    rect = pygame.Rect(
                        lx + x * cell_size,
                        ly + y * cell_size,
                        cell_size,
                        cell_size
                    )
                    pygame.draw.rect(self.window, color, rect)
                    pygame.draw.rect(self.window, (45, 45, 45), rect, 1)

        pygame.display.update()
        self.clock.tick(15)
        if self.outcome is not None:
            pygame.time.wait(1200)

    def close(self):
        pygame.quit()
        self.window = None

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.outcome = None
        self.step_count = 0
        self.total_reward = 0
        self.treasures = dict(self._init_treasures)
        self.visited_positions = set()
        self.grid = self.load_maze(self.csv_path)

        ax, ay = random.choice(self.empty_cells)
        gx, gy = random.choice([p for p in self.empty_cells if p != (ax, ay)])
        px, py = random.choice([p for p in self.empty_cells
                                if p not in {(ax, ay), (gx, gy)}])

        self.agent_pos = np.array([ax + 0.5, ay + 0.5])
        self.goal_pos = np.array([gx + 0.5, gy + 0.5])
        self.pirate_pos = np.array([px + 0.5, py + 0.5])

        self.grid[py][px] = "P"
        self.grid[gy][gx] = "G"

        self.visited_positions.add((ax, ay))
        self.treasures_collected = 0

        return self._get_obs(), self._get_info()

    def step(self, action):
        self.step_count += 1
        reward = -0.01

        old_goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)
        old_pirate_dist = np.linalg.norm(self.agent_pos - self.pirate_pos, ord=1)

        new_pos = self.agent_pos + self.action_to_direction[action]
        new_pos[0] = np.clip(new_pos[0], 0.5, self.width - 0.5)
        new_pos[1] = np.clip(new_pos[1], 0.5, self.height - 0.5)

        target_cell = (int(new_pos[0]), int(new_pos[1]))

        if target_cell not in self.walls:
            self.agent_pos = new_pos
            pos_tuple = (int(self.agent_pos[0]), int(self.agent_pos[1]))
        else:
            reward -= 0.1

        agent_cell = (int(self.agent_pos[0]), int(self.agent_pos[1]))
        if agent_cell in self.treasures:
            del self.treasures[agent_cell]
            reward += 1.0

        if self.pirate_pos is not None:
            self._move_pirate()

        new_goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)
        reward += 0.2 * (old_goal_dist - new_goal_dist)

        new_pirate_dist = np.linalg.norm(self.agent_pos - self.pirate_pos, ord=1)
        if new_pirate_dist < 6:
            reward += 0.2 * (new_pirate_dist - old_pirate_dist)

        terminated = False
        truncated = False

        if np.linalg.norm(self.agent_pos - self.goal_pos) < 1:
            reward += 15
            terminated = True
            self.outcome = "win"

        if np.linalg.norm(self.agent_pos - self.pirate_pos) < 1:
            reward -= len(self._init_treasures) * 3 + 15
            terminated = True
            self.outcome = "lose"

        if self.step_count >= 500 and not terminated:
            truncated = True
            reward -= 1.0

        self.total_reward += reward

        info = {
            "step_count": self.step_count,
            "visited_count": len(self.visited_positions),
            "total_reward": self.total_reward,
            "outcome": self.outcome,
            "treasures_collected": len(self._init_treasures) - len(self.treasures),
        }

        return self._get_obs(), reward, terminated, truncated, info

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _a_star(self, start, goal):
        start = (int(start[0]), int(start[1]))
        goal = (int(goal[0]), int(goal[1]))
        if start == goal:
            return [start]

        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}

        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path[::-1]

            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                n = (current[0] + dx, current[1] + dy)
                if (0 <= n[0] < self.width and
                    0 <= n[1] < self.height and
                    n not in self.walls):

                    tg = g_score[current] + 1
                    if tg < g_score.get(n, float("inf")):
                        came_from[n] = current
                        g_score[n] = tg
                        f = tg + self._manhattan(n, goal)
                        heapq.heappush(open_set, (f, n))
        return None

    def _move_pirate(self):
        ox, oy = int(self.pirate_pos[0]), int(self.pirate_pos[1])
        if self.grid[oy][ox] == "P":
            self.grid[oy][ox] = " "

        path = self._a_star(self.pirate_pos, self.agent_pos)
        if not path or len(path) < 2:
            return

        if random.random() < 0.4:
            nx, ny = path[1]
            self.pirate_pos = np.array([nx + 0.5, ny + 0.5], dtype=np.float32)

        nx, ny = int(self.pirate_pos[0]), int(self.pirate_pos[1])
        self.grid[ny][nx] = "P"


def keyboard_demo(csv_path, episodes):
        env = MazeLayout(csv_path, render_game=True)
        for ep in range(episodes):
            obs, info = env.reset()
            env.render()
            done = False
            total_reward = 0

            while not done:
                action = None
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        done = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_d:
                            action = 0
                        elif event.key == pygame.K_s:
                            action = 1
                        elif event.key == pygame.K_a:
                            action = 2
                        elif event.key == pygame.K_w:
                            action = 3
                if action is not None:
                    obs, reward, terminated, truncated, info = env.step(action)
                    env.render()
                    total_reward += reward
                    done = terminated or truncated
            print(f"Episode finished with total rewards of {total_reward:.2f}")
        env.close()


def agent_demo(csv_path, episodes):
    env = MazeLayout(csv_path, render_game=True)
    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = env.action_space.sample()  # random moves
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            total_reward += reward
            done = terminated or truncated
            time.sleep(0.2)
        print(f"Episode {ep+1} finsihed with total rewards of {total_reward:.2f}")
    env.close()


if __name__ == "__main__":
    agent_demo("layouts/random/simpler_maze_layout.csv", 3)

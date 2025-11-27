import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
import heapq
import random
import time


class TabularMazeLayout(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 3}

    def __init__(self, csv_path, render_game=False):
        super().__init__()

        # pygame stuff
        self.render_game = render_game
        if self.render_game:
            pygame.init()
        self.clock = pygame.time.Clock()
        self.cell_size = 25

        # load maze
        self.grid = self.load_maze(csv_path)
        self.height = len(self.grid)
        self.width = len(self.grid[0])
        self.agent_speed = 1
        self.outcome = None

        # window
        self.panel_width = 200
        if self.render_game:
            self.window = pygame.display.set_mode(
                (self.width * self.cell_size + self.panel_width,
                 self.height * self.cell_size)
            )

        # maze entities
        self.walls = []
        self.treasures = {}
        self.empty_cells = []  # used for random spawn
        self.start_pos = None
        self.goal_pos = None
        self.pirate_pos = None

        # parse csv
        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):

                if cell == "+":
                    self.walls.append((x, y))

                elif cell == "T":
                    self.treasures[(x, y)] = 1

                else:
                    self.empty_cells.append((x, y))

        # treasure config
        self._init_treasures = dict(self.treasures)
        self.treasure_locations = list(self.treasures.keys())
        self.num_treasures = len(self.treasure_locations)

        # relative coord clamp
        self.rel_range = 4

        # tracking
        self.step_count = 0
        self.total_reward = 0.0
        self.treasures_collected = 0

        # reward params
        self.step_penalty = -0.01

        # action space
        self.action_space = gym.spaces.Discrete(4)
        self.action_to_direction = {
            0: np.array([1,  0]),
            1: np.array([0,  1]),
            2: np.array([-1, 0]),
            3: np.array([0, -1]),
        }

        # obs space
        self.observation_space = spaces.MultiDiscrete([
            2*self.rel_range+1,   # pirate dx
            2*self.rel_range+1,   # pirate dy
            2*self.rel_range+1,   # goal dx
            2*self.rel_range+1,   # goal dy
            2*self.rel_range+1,   # treasure dx
            2*self.rel_range+1,   # treasure dy
            256                   # wall mask
        ])

    # bitmask for remaining treasures
    def _treasure_bitmask(self):
        mask = 0
        for i, loc in enumerate(self.treasure_locations):
            if loc in self.treasures:
                mask |= (1 << i)
        return mask

    # local 8-neighbor wall mask
    def _get_local_wall_mask(self):
        ax = int(self.agent_pos[0])
        ay = int(self.agent_pos[1])

        offsets = [(-1,-1), (0,-1), (1,-1),
                   (-1, 0),        (1, 0),
                   (-1, 1), (0, 1), (1, 1)]

        bits = 0
        for i, (dx,dy) in enumerate(offsets):
            x = ax + dx
            y = ay + dy
            if (x < 0 or x >= self.width or
                y < 0 or y >= self.height or
                (x,y) in self.walls):
                bits |= (1 << i)
        return bits
    
    # nearest treasure
    def _nearest_treasure(self, ax, ay):
        if len(self.treasures) == 0:
            return None

        best_loc = None
        best_dist = 999

        for (tx, ty) in self.treasures.keys():
            dist = abs(tx - ax) + abs(ty - ay)
            if dist < best_dist:
                best_dist = dist
                best_loc = (tx, ty)

        return best_loc

    # build observation
    def _get_obs(self):
        ax = int(self.agent_pos[0])
        ay = int(self.agent_pos[1])
        px = int(self.pirate_pos[0])
        py = int(self.pirate_pos[1])
        gx = int(self.goal_pos[0])
        gy = int(self.goal_pos[1])

        rel_px = np.clip(px - ax, -self.rel_range, self.rel_range) + self.rel_range
        rel_py = np.clip(py - ay, -self.rel_range, self.rel_range) + self.rel_range
        rel_gx = np.clip(gx - ax, -self.rel_range, self.rel_range) + self.rel_range
        rel_gy = np.clip(gy - ay, -self.rel_range, self.rel_range) + self.rel_range

        nearest = self._nearest_treasure(ax, ay)
        if nearest is None:
            tre_dx = tre_dy = self.rel_range
        else:
            tx, ty = nearest
            tre_dx = np.clip(tx - ax, -self.rel_range, self.rel_range) + self.rel_range
            tre_dy = np.clip(ty - ay, -self.rel_range, self.rel_range) + self.rel_range

        wmask = self._get_local_wall_mask()

        return np.array([
            rel_px, rel_py,
            rel_gx, rel_gy,
            tre_dx, tre_dy,
            wmask
        ], dtype=np.int32)

    def load_maze(self, path):
        with open(path, 'r') as f:
            return np.array(list(csv.reader(f)))

    def _get_info(self):
        return {"distance": np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)}

    def render(self):
        if not self.render_game:
            return

        pygame.event.pump()
        self.window.fill((71, 52, 4))

        for wall in self.walls:
            pygame.draw.rect(
                self.window, (173, 128, 21),
                pygame.Rect(wall[0]*self.cell_size,
                            wall[1]*self.cell_size,
                            self.cell_size, self.cell_size)
            )

        for (x, y) in self.treasures.keys():
            pygame.draw.circle(
                self.window, (255, 215, 0),
                (int((x+0.5)*self.cell_size), int((y+0.5)*self.cell_size)),
                self.cell_size//4,
            )

        pygame.draw.circle(
            self.window, (66, 212, 70),
            (int(self.goal_pos[0]*self.cell_size),
             int(self.goal_pos[1]*self.cell_size)),
            self.cell_size//3,
        )

        pygame.draw.circle(
            self.window, (179, 43, 16),
            (int(self.agent_pos[0]*self.cell_size),
             int(self.agent_pos[1]*self.cell_size)),
            self.cell_size//3,
        )

        pygame.draw.circle(
            self.window, (20, 60, 200),
            (int(self.pirate_pos[0]*self.cell_size),
             int(self.pirate_pos[1]*self.cell_size)),
            self.cell_size//3,
        )

        pygame.display.update()
        self.clock.tick(3)

    def close(self):
        pygame.quit()
        self.window = None

    # random respawn reset
    def reset(self, seed=None):
        super().reset(seed=seed)

        self.outcome = None
        self.step_count = 0
        self.total_reward = 0.0
        self.treasures = dict(self._init_treasures)

        ax, ay = random.choice(self.empty_cells)
        gx, gy = random.choice([pos for pos in self.empty_cells if pos != (ax, ay)])
        px, py = random.choice([pos for pos in self.empty_cells if pos not in {(ax, ay), (gx, gy)}])

        self.agent_pos = np.array([ax+0.5, ay+0.5])
        self.goal_pos = np.array([gx+0.5, gy+0.5])
        self.pirate_pos = np.array([px+0.5, py+0.5])

        return self._get_obs(), self._get_info()

    # step function
    def step(self, action):
        self.step_count += 1
        reward = -0.01

        old_goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)

        new_pos = self.agent_pos + self.action_to_direction[action]
        new_pos[0] = np.clip(new_pos[0], 0.5, self.width-0.5)
        new_pos[1] = np.clip(new_pos[1], 0.5, self.height-0.5)

        if (int(new_pos[0]), int(new_pos[1])) not in self.walls:
            self.agent_pos = new_pos
        else:
            reward -= 2

        cell = (int(self.agent_pos[0]), int(self.agent_pos[1]))
        if cell in self.treasures:
            del self.treasures[cell]
            reward += 4.0

        self._move_pirate()

        new_goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)
        reward += 0.2 * (old_goal_dist - new_goal_dist)

        pirate_dist = np.linalg.norm(self.agent_pos - self.pirate_pos, ord=1)
        cap = 4
        alpha = 0.3
        if pirate_dist <= cap:
            reward -= alpha * (cap - pirate_dist)

        terminated = False
        truncated = False

        if np.linalg.norm(self.agent_pos - self.goal_pos) < 1:
            reward += 15
            terminated = True
            self.outcome = "win"

        if np.linalg.norm(self.agent_pos - self.pirate_pos) < 1:
            reward -= 15
            terminated = True
            self.outcome = "lose"

        self.total_reward += reward

        return self._get_obs(), reward, terminated, truncated, {
            "step_count": self.step_count,
            "total_reward": self.total_reward
        }

    # distance
    def _manhattan(self, a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    # a*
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

            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nxt = (current[0]+dx, current[1]+dy)

                if (0 <= nxt[0] < self.width and
                    0 <= nxt[1] < self.height and
                    nxt not in self.walls):

                    tentative = g_score[current] + 1

                    if tentative < g_score.get(nxt, float("inf")):
                        came_from[nxt] = current
                        g_score[nxt] = tentative
                        f = tentative + self._manhattan(nxt, goal)
                        heapq.heappush(open_set, (f, nxt))

        return None

    # move pirate
    def _move_pirate(self):
        path = self._a_star(self.pirate_pos, self.agent_pos)
        if path and len(path) > 1:
            if random.random() < 0.5:
                step = path[1]
                self.pirate_pos = np.array([step[0]+0.5, step[1]+0.5])


def keyboard_demo(csv_path, episodes):
    env = TabularMazeLayout(csv_path, render_game=True)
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

        print(f"Episode finished with reward {total_reward:.2f}")

    env.close()


def agent_demo(csv_path, episodes):
    env = TabularMazeLayout(csv_path, render_game=True)

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            total_reward += reward
            done = terminated or truncated
            time.sleep(0.2)

        print(f"Episode {ep+1} reward {total_reward:.2f}")

    env.close()


if __name__ == "__main__":
    agent_demo("layouts/random/maze_layout.csv", 3)

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
import heapq
import random
import time


class TabularMazeLayout(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 15}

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

        # window
        self.panel_width = 200
        if self.render_game:
            self.window = pygame.display.set_mode(
                (self.width * self.cell_size + self.panel_width,
                 self.height * self.cell_size)
            )

        self.walls = []
        self.treasures = {}
        self.start_pos = None
        self.goal_pos = None
        self.pirate_pos = None

        # parse grid
        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):

                if cell == "+":
                    self.walls.append((x, y))

                elif cell == "S":
                    self.start_pos = np.array([x + 0.5, y + 0.5])

                elif cell == "G":
                    self.goal_pos = np.array([x + 0.5, y + 0.5])

                elif cell == "P":
                    self.pirate_pos = np.array([x + 0.5, y + 0.5])

                elif cell in ["1","2","3","4","5","T"]:
                    self.treasures[(x, y)] = 1

        # store initial states
        self._init_pirate_pos = self.pirate_pos.copy()
        self._init_treasures = dict(self.treasures)

        # treasure indexing
        self.treasure_locations = list(self.treasures.keys())

        # raycast distance range
        self.max_ray = 4

        # reward tracking
        self.step_penalty = -0.01
        self.step_count = 0
        self.total_reward = 0.0
        self.outcome = None

        # action space
        self.action_space = gym.spaces.Discrete(4)
        self.action_to_direction = {
            0: np.array([ 1, 0]),
            1: np.array([ 0, 1]),
            2: np.array([-1, 0]),
            3: np.array([ 0,-1])
        }

        # observation space
        self.observation_space = spaces.MultiDiscrete([
            9,   # goal_dir
            4,   # goal_dist_bucket

            9,   # pirate_dir
            4,   # pirate_dist_bucket

            9,   # treasure_dir

            self.max_ray + 1, # dist_up
            self.max_ray + 1, # dist_down
            self.max_ray + 1, # dist_left
            self.max_ray + 1, # dist_right
        ])

    def load_maze(self, path):
        with open(path, "r") as f:
            return np.array(list(csv.reader(f)))

    def _sign(self, x):
        return 0 if x == 0 else (1 if x > 0 else -1)

    def _direction_bucket(self, dx, dy):
        # 0=N,1=NE,2=E,3=SE,4=S,5=SW,6=W,7=NW,8=HERE

        dx, dy = int(dx), int(dy)
        if dx == 0 and dy == 0:
            return 8

        sx = self._sign(dx)
        sy = self._sign(dy)

        table = {
            (0,-1):0, (1,-1):1, (1,0):2, (1,1):3,
            (0, 1):4, (-1,1):5, (-1,0):6, (-1,-1):7
        }
        return table[(sx, sy)]

    def _distance_bucket(self, d):
        if d <= 1: return 0
        if d <= 3: return 1
        if d <= 6: return 2
        return 3

    def _raycast_distance(self, ax, ay, dx, dy):
        steps = 0
        x, y = ax, ay
        for _ in range(self.max_ray):
            x += dx
            y += dy
            if (x < 0 or x >= self.width or
                y < 0 or y >= self.height or
                (x, y) in self.walls):
                return steps
            steps += 1
        return steps

    def _nearest_treasure(self, ax, ay):
        best = None
        bestd = 9999
        for (tx,ty) in self.treasures.keys():
            d = abs(tx-ax) + abs(ty-ay)
            if d < bestd:
                bestd = d
                best = (tx, ty)
        return best

    def _get_obs(self):

        ax = int(self.agent_pos[0])
        ay = int(self.agent_pos[1])

        px = int(self.pirate_pos[0])
        py = int(self.pirate_pos[1])

        gx = int(self.goal_pos[0])
        gy = int(self.goal_pos[1])

        # direction buckets
        goal_dir   = self._direction_bucket(gx - ax, gy - ay)
        pirate_dir = self._direction_bucket(px - ax, py - ay)

        nearest = self._nearest_treasure(ax, ay)
        if nearest is None:
            treasure_dir = 8
        else:
            tx, ty = nearest
            treasure_dir = self._direction_bucket(tx - ax, ty - ay)

        # distance buckets
        goal_dist_bucket   = self._distance_bucket(abs(gx-ax)+abs(gy-ay))
        pirate_dist_bucket = self._distance_bucket(abs(px-ax)+abs(py-ay))

        # raycasts
        up    = self._raycast_distance(ax, ay, 0,-1)
        down  = self._raycast_distance(ax, ay, 0, 1)
        left  = self._raycast_distance(ax, ay,-1, 0)
        right = self._raycast_distance(ax, ay, 1, 0)

        return np.array([
            goal_dir,
            goal_dist_bucket,

            pirate_dir,
            pirate_dist_bucket,

            treasure_dir,

            up,
            down,
            left,
            right
        ], dtype=np.int32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.outcome = None
        self.step_count = 0
        self.total_reward = 0.0

        self.agent_pos = self.start_pos.copy()
        self.pirate_pos = self._init_pirate_pos.copy()
        self.treasures = dict(self._init_treasures)

        return self._get_obs(), self._get_info()

    def _get_info(self):
        return {
            "distance_to_goal": np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)
        }

    def step(self, action):

        self.step_count += 1
        reward = -0.01

        old_goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)

        # move agent
        new_pos = self.agent_pos + self.action_to_direction[action]
        new_pos[0] = np.clip(new_pos[0], 0.5, self.width - 0.5)
        new_pos[1] = np.clip(new_pos[1], 0.5, self.height - 0.5)

        if (int(new_pos[0]), int(new_pos[1])) not in self.walls:
            self.agent_pos = new_pos
        else:
            reward -= 0.1

        # treasure
        cell = (int(self.agent_pos[0]), int(self.agent_pos[1]))
        if cell in self.treasures:
            del self.treasures[cell]
            reward += 1.0

        # move pirate
        self._move_pirate()

        # shaped reward
        new_goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos, ord=1)
        reward += 0.02 * (old_goal_dist - new_goal_dist)

        # pirate proximity penalty
        pirate_dist = np.linalg.norm(self.agent_pos - self.pirate_pos, ord=1)
        cap, alpha = 6, 0.3
        if pirate_dist <= cap:
            reward -= alpha * (cap - pirate_dist)

        # terminal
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

        # time limit
        if self.step_count >= 500 and not terminated:
            truncated = True
            reward -= 1.0

        self.total_reward += reward

        return self._get_obs(), reward, terminated, truncated, {
            "total_reward": self.total_reward,
            "step_count": self.step_count,
            "outcome": self.outcome,
            "treasures_collected": len(self._init_treasures) - len(self.treasures),
        }

    def render(self):
        if not self.render_game:
            return

        pygame.event.pump()
        self.window.fill((71, 52, 4))

        # walls
        for (x, y) in self.walls:
            pygame.draw.rect(
                self.window, (173, 128, 21),
                pygame.Rect(x*self.cell_size, y*self.cell_size,
                            self.cell_size, self.cell_size)
            )

        # treasures
        for (x, y) in self.treasures.keys():
            pygame.draw.circle(
                self.window, (255, 215, 0),
                (int((x+0.5)*self.cell_size),
                 int((y+0.5)*self.cell_size)),
                self.cell_size//4
            )

        # goal
        pygame.draw.circle(
            self.window, (66, 212, 70),
            (int(self.goal_pos[0]*self.cell_size),
             int(self.goal_pos[1]*self.cell_size)),
            self.cell_size//3
        )

        # agent
        pygame.draw.circle(
            self.window, (179, 43, 16),
            (int(self.agent_pos[0]*self.cell_size),
             int(self.agent_pos[1]*self.cell_size)),
            self.cell_size//3
        )

        # pirate
        pygame.draw.circle(
            self.window, (20, 60, 200),
            (int(self.pirate_pos[0]*self.cell_size),
             int(self.pirate_pos[1]*self.cell_size)),
            self.cell_size//3
        )

        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    # distance
    def _manhattan(self, a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    # a*
    def _a_star(self, start, goal):
        start = (int(start[0]), int(start[1]))
        goal = (int(goal[0]), int(goal[1]))

        if start == goal:
            return [start]

        open_set = [(0, start)]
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

    def _move_pirate(self):
        path = self._a_star(self.pirate_pos, self.agent_pos)
        if path and len(path) > 1:
            if random.random() < 0.25:
                step = path[1]
                self.pirate_pos = np.array([step[0]+0.5, step[1]+0.5])

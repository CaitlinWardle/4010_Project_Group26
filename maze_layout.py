import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
import heapq
import random


class MazeLayout(gym.Env):
    def __init__(self, csv_path, render_game=False):
        super().__init__()

        # pygame stuff
        self.render_game = render_game
        self.clock = pygame.time.Clock()
        self.cell_size = 25

        # loading maze from csv
        self.grid = self.load_maze(csv_path)
        self.height = len(self.grid)
        self.width = len(self.grid[0])
        self.agent_speed = 1

        # initialize pygame window
        self.window = pygame.display.set_mode(
            (self.width * self.cell_size, self.height * self.cell_size)
        )

        #font cache for HUD
        try:
            pygame.font.init()
            self._font = pygame.font.SysFont("Arial", 16)
            self._font_small = pygame.font.SysFont("Arial", 12)
        except Exception:
            self._font = None
            self._font_small = None

        # create maze
        self.walls = []
        self.start_pos = None
        self.goal_pos = None
        self.pirate_pos=None
        self._init_pirate_pos=None # stores pirates spawn coordinates for reset function
        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):
                if cell == "+":
                    self.walls.append((x, y))
                elif cell == "S":
                    self.start_pos = np.array([x + 0.5, y + 0.5])
                elif cell == "G":
                    self.goal_pos = np.array([x + 0.5, y + 0.5])
                elif cell == "P":
                    self.pirate_pos=np.array([x + 0.5, y + 0.5])
                    self._init_pirate_pos = self.pirate_pos.copy() # set to original spawn coordinates here

        self.agent_pos = self.start_pos.copy()
        
        # step tracking
        self.step_count = 0
        self.visited_positions = set()  # Track visited positions for exploration
        self.visited_positions.add((int(self.start_pos[0]), int(self.start_pos[1])))
        self.total_reward = 0.0
        
        # reward params
        self.step_penalty = -0.1
        self.exploration_reward = 0.5
        self.goal_reward = 10.0
        
        self.treasures_collected = 0


        # defining obs and action space
        self.observation_space = spaces.Dict({
            "agent": spaces.Box(0, max(self.width, self.height), shape=(2,), dtype=np.float32),
            "goal": spaces.Box(0, max(self.width, self.height), shape=(2,), dtype=np.float32),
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
        return {"agent": self.agent_pos, "target": self.goal_pos}

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self.agent_pos - self.goal_pos, ord=1
            )
        }

    def render(self):
        if not self.render_game:
            return

        # lazy font init
        if not hasattr(self, "_font") or self._font is None:
            try:
                pygame.font.init()
                self._font = pygame.font.SysFont("Arial", 16)
                self._font_small = pygame.font.SysFont("Arial", 12)
            except Exception:
                self._font = None
                self._font_small = None

        # background
        self.window.fill((71, 52, 4))

        # draw walls
        for wall in self.walls:
            pygame.draw.rect(self.window, (173, 128, 21), pygame.Rect(wall[0] * self.cell_size, wall[1] * self.cell_size, self.cell_size, self.cell_size))

        # draw goal
        pygame.draw.circle(self.window, (191, 194, 4), (int(self.goal_pos[0] * self.cell_size), int(self.goal_pos[1] * self.cell_size)), self.cell_size // 3)

        # draw agent
        pygame.draw.circle(self.window, (179, 43, 16), (int(self.agent_pos[0] * self.cell_size), int(self.agent_pos[1] * self.cell_size)), self.cell_size // 3)

        # draw pirate
        if self.pirate_pos is not None:
            pygame.draw.circle(self.window,(20, 60, 200),(int(self.pirate_pos[0] * self.cell_size), int(self.pirate_pos[1] * self.cell_size)),self.cell_size // 3)

        # HUD
        if self._font is not None:
            steps = getattr(self, "step_count", 0)
            visited = len(getattr(self, "visited_positions", set()))
            trc = getattr(self, "treasures_collected", 0)
            ret = getattr(self, "total_reward", 0.0)
            hud = f"steps:{steps}  visited:{visited}  treasures:{trc}  return:{ret:.2f}"
            self.window.blit(self._font.render(hud, True, (255, 255, 255)), (6, 6))

        pygame.display.update()
        self.clock.tick(15) 

    def close(self):
        try:
            if getattr(self, "window", None) is not None:
                pygame.display.quit()
                pygame.quit()
        except Exception:
            pass
        self.window = None
        self.clock = None


    def reset(self, seed=None):
        super().reset(seed=seed)

        # positions
        self.agent_pos = self.start_pos.copy()
        if self._init_pirate_pos is not None:
            self.pirate_pos = self._init_pirate_pos.copy()
        
        # per-episode reset
        self.step_count = 0
        self.visited_positions = set()
        self.visited_positions.add((int(self.start_pos[0]), int(self.start_pos[1])))
        self.total_reward = 0.0
        self.treasures_collected = 0

        # episode completion flag
        self.episode_done = False
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        self.step_count += 1
        reward = 0.0
        
        reward += self.step_penalty
        
        new_pos = self.agent_pos + self.action_to_direction[action]
        new_pos[0] = np.clip(new_pos[0], 0.5, self.width - 0.5)
        new_pos[1] = np.clip(new_pos[1], 0.5, self.height - 0.5)

        # check for wall collision
        target_cell = (int(new_pos[0]), int(new_pos[1]))
        if target_cell not in self.walls:
            self.agent_pos = new_pos
            
            # check if this is a new position (exploration reward)
            pos_tuple = (int(self.agent_pos[0]), int(self.agent_pos[1]))
            if pos_tuple not in self.visited_positions:
                self.visited_positions.add(pos_tuple)
                reward += self.exploration_reward
                print(f"New space explored! Total visited: {len(self.visited_positions)}")
        
        #move pirate
        if self.pirate_pos is not None:
            self._move_pirate()
        
        terminated = np.linalg.norm(self.agent_pos - self.goal_pos) < 0.5

        truncated = False
        
        if terminated:
            reward += self.goal_reward
            treasure_bonus = self.treasures_collected * 2
            reward += treasure_bonus
            print(f"\nGoal reached! Steps: {self.step_count}, Spaces explored: {len(self.visited_positions)}")
            print(f"Total reward: {self.total_reward + reward:.2f}")
        
        #check if pirate caught the agent
        if self.pirate_pos is not None and np.linalg.norm(self.agent_pos - self.pirate_pos) < 0.5:
            reward -=10
            terminated = True
            print("\ncaught by pirate!")

        self.total_reward += reward

        observation = self._get_obs()
        info = self._get_info()
        info['step_count'] = self.step_count
        info['visited_count'] = len(self.visited_positions)
        info['total_reward'] = self.total_reward

        return observation, reward, terminated, truncated, info
    
    #manhattan heauristic for A* search
    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    #a star search for finding shortest path between agent and pirate
    def _a_star(self, start, goal):
         #convert from float positions to integer grid coords
        start = (int(start[0]), int(start[1]))
        goal = (int(goal[0]), int(goal[1]))

        #if already at goal return path
        if start == goal:
            return [start]

        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}

        while open_set:
            #pop node with lowest frontier
            _, current = heapq.heappop(open_set)
            #if reached goal reconstruct path
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path[::-1]
            #check all 4 actions 
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                neighbor = (current[0] + dx, current[1] + dy)
                #skip if out of bounds or wall
                if (0 <= neighbor[0] < self.width and
                    0 <= neighbor[1] < self.height and
                    neighbor not in self.walls):
                    #tentative cost to move to neighbor
                    tentative_g = g_score[current] + 1
                    #if found a cheaper path to neighbor
                    if tentative_g < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        #f = g + heuristic (manhattan distance)
                        f = tentative_g + self._manhattan(neighbor, goal)
                        heapq.heappush(open_set, (f, neighbor))
        #no path found
        return None

    def _move_pirate(self):
        path = self._a_star(self.pirate_pos, self.agent_pos)
        if not path or len(path) < 2:
            return  #no path

        if random.random() < 0.5:
            #50% chance to move correctly toward the agent
            self.pirate_pos = np.array(path[1], dtype=np.float32)
        else:
            #otherwise move  random
            moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            random.shuffle(moves)
            for dx, dy in moves:
                candidate = (int(self.pirate_pos[0] + dx), int(self.pirate_pos[1] + dy))
                if (candidate not in self.walls and
                    0 <= candidate[0] < self.width and
                    0 <= candidate[1] < self.height):
                    self.pirate_pos = np.array([candidate[0], candidate[1]], dtype=np.float32)
                    break


if __name__ == "__main__":
    # env = MazeLayout("simpler_maze_layout.csv", render_game=True)
    env = MazeLayout("maze_layout.csv", render_game=True)
    observation, info = env.reset()

    pygame.init()
    env.render()

    episode_over = False

    while not episode_over:
        action = None
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                episode_over = True

        keys = pygame.key.get_pressed()
        if keys[pygame.K_d]:
            action = 0
        elif keys[pygame.K_s]:
            action = 1
        elif keys[pygame.K_a]:
            action = 2
        elif keys[pygame.K_w]:
            action = 3 

        if action is not None:
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            episode_over = terminated

    env.close()

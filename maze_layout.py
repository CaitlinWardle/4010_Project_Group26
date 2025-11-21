import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
import heapq
import random
import time 


class MazeLayout(gym.Env):
    metadata = {"render_modes": ["human"],"render_fps": 3}
    def __init__(self, csv_path, render_game=False):
        super().__init__()
        # pygame stuff
        self.render_game = render_game
        if self.render_game:
            pygame.init()
        self.clock = pygame.time.Clock()
        self.cell_size = 25

        # loading maze from csv
        self.grid = self.load_maze(csv_path)
        self.height = len(self.grid)
        self.width = len(self.grid[0])
        self.agent_speed = 1
        self.vision = 3
        self.outcome = None

        # initialize pygame window
        self.panel_width = 200
        self.window = pygame.display.set_mode(
            (self.width * self.cell_size + self.panel_width, self.height * self.cell_size)
        )

        # create maze
        self.walls = []
        self.treasures = {}
        self.treasure_value_total = 0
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
                elif cell in ['1', '2', '3', '4', '5']:
                    self.treasures[(x, y)] = int(cell)
                elif cell == "T":
                    self.treasures[(x, y)] = 3

        self._init_pirate_pos = self.pirate_pos.copy()
        self._init_treasures = dict(self.treasures)
        self.agent_pos = self.start_pos.copy()

        # step tracking
        self.step_count = 0
        self.visited_positions = set()  # Track visited positions for exploration
        self.visited_positions.add((int(self.start_pos[0]), int(self.start_pos[1])))
        self.total_reward = 0.0
        
        # reward params
        self.step_penalty = -0.01
        self.exploration_reward = 0.02
        self.goal_reward = 10.0
        
        self.treasures_collected = 0


        # defining obs and action space
        obs_size = 2 * self.vision + 1
        self.observation_space = spaces.Dict({
            "local_view": spaces.Box(
                0, 1, shape=(obs_size, obs_size, 5), dtype=np.float32  # walls, goal, pirate, visited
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

        for y_distance in range(-self.vision, self.vision + 1):
            for x_distance in range(-self.vision, self.vision + 1):
                grid_x, grid_y = agent_cell[0] + x_distance, agent_cell[1] + y_distance
                lx, ly = x_distance + self.vision, y_distance + self.vision

                if not (0 <= grid_x < self.width and 0 <= grid_y < self.height):
                    continue

                cell = self.grid[grid_y][grid_x]

                if cell == '+':
                    grid_obs[ly, lx, 0] = 1.0
                elif cell == 'G':
                    grid_obs[ly, lx, 1] = 1.0
                elif cell == 'P':
                    grid_obs[ly, lx, 2] = 1.0
                elif (grid_x, grid_y) in self.treasures:
                    grid_obs[ly, lx, 3] = 1.0

                if (grid_x, grid_y) in self.visited_positions:
                    grid_obs[ly, lx, 4] = 1.0

        return grid_obs

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self.agent_pos - self.goal_pos, ord=1
            )
        }
    
    def render(self):
        if not self.render_game:
            return
        pygame.event.pump()
        
        # background
        self.window.fill((71, 52, 4))

        # draw walls
        for wall in self.walls:
            pygame.draw.rect(self.window, (173, 128, 21), pygame.Rect(wall[0] * self.cell_size, wall[1] * self.cell_size, self.cell_size, self.cell_size))

        for (x, y), value in self.treasures.items():
            color_intensity = 155 + (value * 20)
            color = (color_intensity, int(color_intensity * 0.84), 0)
            pygame.draw.circle(self.window, color, (int((x + 0.5) * self.cell_size), int((y + 0.5) * self.cell_size)), self.cell_size // 4)

        # draw goal
        pygame.draw.circle(self.window, (66, 212, 70), (int(self.goal_pos[0] * self.cell_size), int(self.goal_pos[1] * self.cell_size)), self.cell_size // 3)

        # draw agent
        pygame.draw.circle(self.window, (179, 43, 16), (int(self.agent_pos[0] * self.cell_size), int(self.agent_pos[1] * self.cell_size)), self.cell_size // 3)

        # draw pirate
        if self.pirate_pos is not None:
            pygame.draw.circle(self.window,(20, 60, 200), (int(self.pirate_pos[0] * self.cell_size), int(self.pirate_pos[1] * self.cell_size)), self.cell_size // 3)
        #draw win/lose overlay 
        if self.outcome == "win" or self.outcome == "lose":
            if self.outcome == "win":
                color=(0,255,0)
                message="You WON!"
            else:
                color=(255,0,0)
                message="You Died"
            overlay= pygame.Surface(self.window.get_size())
            overlay.set_alpha(180)
            overlay.fill(color)
            self.window.blit(overlay,(0,0))

            font = pygame.font.SysFont("Ariel", 72, bold=True)
            text_surface = font.render(message, True, (255,255,255))
            text_rect =  text_surface.get_rect(center=(self.window.get_width() // 2, self.window.get_height() //2))
            self.window.blit(text_surface,text_rect)
            
         # draw debug stuff
        local_view = self._get_local_view()
        obs_size = local_view.shape[0]
        cell_size = 16
        margin = 30

        start_x = self.width * self.cell_size + margin
        start_y = margin

        pygame.draw.rect(
            self.window,
            (25, 25, 25),
            pygame.Rect(self.width * self.cell_size, 0, self.panel_width, self.height * self.cell_size)
        )

        layer_colors = [(100, 100, 100), (66, 212, 70), (20, 60, 200), (255, 215, 0), (150, 50, 50)]
        layer_names = ["Walls", "Goal", "Pirate", "Treasure", "Visited"]

        font = pygame.font.SysFont("Arial", 16)

        for i in range(local_view.shape[2]):
            layer = local_view[:, :, i]
            layer_x = start_x
            layer_y = start_y + i * (obs_size * cell_size + 30)

            label = font.render(layer_names[i], True, (255, 255, 255))
            self.window.blit(label, (layer_x, layer_y - 20))

            # draw the grids
            for y in range(obs_size):
                for x in range(obs_size):
                    val = layer[y, x]
                    color = (0, 0, 0)
                    if val > 0:
                        color = layer_colors[i]
                    rect = pygame.Rect(layer_x + x * cell_size, layer_y + y * cell_size, cell_size, cell_size)
                    pygame.draw.rect(self.window, color, rect)
                    pygame.draw.rect(self.window, (45, 45, 45), rect, 1)

        pygame.display.update()
        self.clock.tick(3)
        
        if self.outcome is not None:
            pygame.time.wait(1200)

    def close(self):
        pygame.quit()
        self.window = None

    
    def reset(self, seed=None):
        super().reset(seed=seed)

        #clear win/lose state
        self.outcome = None

        # positions
        self.agent_pos = self.start_pos.copy()
        if self._init_pirate_pos is not None:
            self.pirate_pos = self._init_pirate_pos.copy()
        
        # per-episode reset
        self.step_count = 0
        self.visited_positions = set()
        self.visited_positions.add((int(self.start_pos[0]), int(self.start_pos[1])))
        self.total_reward = 0.0
        self.treasures = dict(self._init_treasures) 
        self.treasures_collected = 0
        self.treasure_value_total=0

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
                #print(f"New space explored! Total visited: {len(self.visited_positions)}")
        
        #check for treasure collected
        agent_cell = (int(self.agent_pos[0]), int(self.agent_pos[1]))
        if agent_cell in self.treasures:
            treasure_value = self.treasures[agent_cell]
            del self.treasures[agent_cell]
            self.treasures_collected += 1
            #scale reward: value 1=10pts, 2=20pts, etc.
            self.treasure_value_total += treasure_value * 10
            print(f"Treasure collected! Value: {treasure_value}, Total: {self.treasures_collected}")

        #move pirate
        if self.pirate_pos is not None:
            self._move_pirate()
        
        terminated = np.linalg.norm(self.agent_pos - self.goal_pos) < 1
        truncated = False
        
        if terminated:
            #exit reward + bonus for treasures collected
            reward += self.goal_reward + self.treasure_value_total
            self.outcome = 'win'
            print(f"\nGoal reached! Steps: {self.step_count}, Spaces explored: {len(self.visited_positions)}")
            print(f"Treasures collected: {self.treasures_collected}")
            print(f"Total reward: {self.total_reward + reward:.2f}")
        
        #check if pirate caught the agent
        if self.pirate_pos is not None and np.linalg.norm(self.agent_pos - self.pirate_pos) < 1:
            reward -=10
            terminated = True
            self.outcome='lose'
            print("Caught by pirate!")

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
            return  # no path

        if random.random() < 0.6:
            # 60% chance to move correctly toward the agent
            self.pirate_pos = np.array([path[1][0] + 0.5, path[1][1] + 0.5], dtype=np.float32)
        else:
            # otherwise move random
            moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            random.shuffle(moves)
            px, py = int(self.pirate_pos[0]), int(self.pirate_pos[1])

            for dx, dy in moves:
                candidate = (px + dx, py + dy)
                if (0 <= candidate[0] < self.width and
                    0 <= candidate[1] < self.height and
                    candidate not in self.walls):
                    self.pirate_pos = np.array([candidate[0] + 0.5, candidate[1] + 0.5], dtype=np.float32)
                    break

#for testing, lets user control agent
def keyboard_demo(csv_path, episodes):
    #set up environement
    env=MazeLayout(csv_path,render_game=True)
    
    for ep in range(episodes):
        obs,info= env.reset()
        env.render()
        done=False
        total_reward = 0.0

        #let user control agent via wsad keyboard
        while not done:
            action=None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done=True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_d:
                        action=0
                    elif event.key == pygame.K_s:
                        action = 1
                    elif event.key == pygame.K_a:
                        action = 2
                    elif event.key == pygame.K_w:
                        action = 3
            if action is not None:
                obs,reward, terminated, truncated, info = env.step(action)
                env.render()
                total_reward+=reward
                done = terminated or truncated
        print(f"Episode finished with total rewards of {total_reward:.2f}")
    env.close()

#for env demo video, shows clean random agent
def agent_demo(csv_path,episodes):
    env = MazeLayout(csv_path, render_game=True)

    #loop through each episode
    for ep in range(episodes):
        #reset environment
        obs, info = env.reset()
        done = False
        total_reward = 0.0

        #agent takes random action
        while not done:
            action =env.action_space.sample()
            obs,reward, terminated, truncated, info = env.step(action)
            env.render()
            total_reward += reward
            done = terminated or truncated
            #slow down slightly for video
            time.sleep(0.2)
        #print summary of episode
        print(f"Episode {ep+1} finsihed with total rewards of {total_reward:.2f}")
    env.close()  

if __name__ == "__main__":
    # keyboard_demo("maze_layout.csv", 3)
    agent_demo("maze_layout.csv",3)
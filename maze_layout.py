import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
from hazards import BatteringRamTrap, SawTrap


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
        self.agent_speed = 0.2

        # initialize pygame window
        self.window = pygame.display.set_mode(
            (self.width * self.cell_size, self.height * self.cell_size)
        )

        # create maze
        self.walls = []
        self.start_pos = None
        self.goal_pos = None
        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):
                if cell == "+":
                    self.walls.append((x, y))
                elif cell == "S":
                    self.start_pos = np.array([x + 0.5, y + 0.5])
                elif cell == "G":
                    self.goal_pos = np.array([x + 0.5, y + 0.5])

        self.agent_pos = self.start_pos.copy()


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
        
        # background
        self.window.fill((71, 52, 4))

        # draw walls
        for wall in self.walls:
            pygame.draw.rect(self.window, (173, 128, 21), pygame.Rect(wall[0] * self.cell_size, wall[1] * self.cell_size, self.cell_size, self.cell_size))

        # draw goal
        pygame.draw.circle(self.window, (191, 194, 4), (int(self.goal_pos[0] * self.cell_size), int(self.goal_pos[1] * self.cell_size)), self.cell_size // 3)

        # draw agent
        pygame.draw.circle(self.window, (179, 43, 16), (int(self.agent_pos[0] * self.cell_size), int(self.agent_pos[1] * self.cell_size)), self.cell_size // 3)

        # draw hazards
        if hasattr(self, "hazards"):
            for hz in self.hazards:
                hz.render(self.window)
        
        pygame.display.update()
        self.clock.tick(30)

    
    def close(self):
        pygame.quit()
        self.window = None

    
    def reset(self, seed=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos.copy()
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        new_pos = np.clip(self.agent_pos + self.action_to_direction[action], 0, max(self.width, self.height))

        # collision detection
        if (int(new_pos[0]), int(new_pos[1])) not in self.walls:
            self.agent_pos = new_pos

        terminated = np.linalg.norm(self.agent_pos - self.goal_pos) < 0.5

        truncated = False

        reward = 1 if terminated else 0

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info
    

if __name__ == "__main__":
    env = MazeLayout("maze_layout.csv", render_game=True)
    observation, info = env.reset()

    pygame.init()
    env.hazards = [
        BatteringRamTrap(
            pivot=(5, 2),
            cell_size=env.cell_size,
            length=2.0,
            speed=0.5,
            variable_speed=True
        ),
        SawTrap(
            pivot=(10, 3),
            cell_size=env.cell_size,
            sprite_path="traps/Saw Trap - Level 1.png",
            num_frames=16,
            frame_w=64,
            frame_h=64,
            speed=0.06,
            scale=1.0
        )
    ]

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
        
        #update hazards
        clock = pygame.time.Clock()
        dt = clock.tick(30) / 1000.0
        #add entities (pirates/agents)
        entities = [env.agent_pos]
        for hz in env.hazards:
            hz.update(dt)
            hz.render(env.window)
            
            for i, entity in enumerate(entities):
                new_pos, hit, special = hz.checkpos_and_respond(entity, env.walls)
                try:
                    dmg=int(special)
                    special=""
                except:
                    dmg=0

                # update the actual agent position
                entities[i] = new_pos
                env.agent_pos = new_pos  

                if hit and dmg > 0:
                    #replace with entity damage function
                    print(f"Player got hit! {dmg} damage")
                
                if hit and special!="":
                    if special=="drunk":
                        #replace with entity "inhebrated" function to effect movement
                        print(f"Player drunk, movement inhibitted")
                    if special=="slow":
                        #replace with entity speed decrease (30 sec)
                        print(f"Player stepped in glue! Slowed down")
        env.render()

    env.close()

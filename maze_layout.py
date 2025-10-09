import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
from hazards import BatteringRamTrap, SawTrap
from items import (
    Inventory,
    TREASURE_STATS,
    TOOL_STATS,
    REWARD_TREASURE,
    REWARD_TOOL,
    REWARD_UNLOCK,
)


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

        # Items parsed from CSV:
        #  Treasures: 'T', Potion: 'P', SpeedBooster: 'B', TrapDetector: 'D', Key: 'K', Doors: 'X'
        self.treasures: dict[tuple[int, int], str] = {}
        self.tools:     dict[tuple[int, int], str] = {}
        self.keys:      dict[tuple[int, int], str] = {}
        self.doors:     set[tuple[int, int]] = set()

        for y, row in enumerate(self.grid):
            for x, cell in enumerate(row):
                if cell in TREASURE_STATS:  # 'T'
                    self.treasures[(x, y)] = cell
                elif cell in TOOL_STATS:    # 'P','B','D','K'
                    if cell == "K":
                        self.keys[(x, y)] = "K"
                    else:
                        self.tools[(x, y)] = cell
                elif cell == "X":           # locked door
                    self.doors.add((x, y))

        self._treasures_orig = dict(self.treasures)
        self._tools_orig = dict(self.tools)
        self._keys_orig = dict(self.keys)
        self._doors_orig = set(self.doors)

        # Inventory 
        self.inventory = Inventory()

        # Minimal health so Potion has an effect
        self.health = 3

        # total reward counter (shown in HUD)
        self.total_reward = 0.0

        # load item sprites from /assets 
        self.sprites = self._load_sprites()

        print(f"[Items] treasures={len(self.treasures)} tools={len(self.tools)} keys={len(self.keys)} doors={len(self.doors)}")

    # Load item sprites from /assets (treasure, potion, boost, detector, key)
    def _load_sprites(self):

        paths = {
            "T": "assets/treasure.png",
            "P": "assets/potion.png",
            "B": "assets/boost.png",
            "D_tool": "assets/detector.png",
            "K": "assets/key.png",
        }
        sprites = {}
        for k, p in paths.items():
            try:
                img = pygame.image.load(p).convert_alpha() 
                scale_factor = 1.4  
                new_size = (int(self.cell_size * scale_factor), int(self.cell_size * scale_factor))
                sprites[k] = pygame.transform.scale(img, new_size)
            except Exception as e:
                print(f"[warn] sprite load failed for {p}: {e}")
        return sprites

    def load_maze(self, path):
        with open(path, 'r') as f:
            reader = csv.reader(f)
            rows = [[c.strip() for c in row] for row in reader]
        return np.array(rows)
        
    def _get_obs(self):
        return {"agent": self.agent_pos, "goal": self.goal_pos}

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self.agent_pos - self.goal_pos, ord=1
            ),
            "episode_total_reward": self.total_reward
        }

    # Pick up treasure/tool on current cell and return reward
    def _pickup_if_present(self) -> float:
        """Pick up treasure/tool on current cell; return shaped reward."""
        cx, cy = int(self.agent_pos[0]), int(self.agent_pos[1])
        r = 0.0

        # Treasure
        if (cx, cy) in self.treasures:
            tchar = self.treasures.pop((cx, cy))
            self.inventory.treasures.append(tchar)
            r += REWARD_TREASURE

        # Tool 
        if (cx, cy) in self.tools:
            uch = self.tools.pop((cx, cy))  # 'P','B','D'
            self.inventory.tools[uch] = 1
            r += REWARD_TOOL

            if uch == "P":  # potion: heal 1 (cap 3)
                self.health = min(self.health + TOOL_STATS["P"]["heal"], 3)
            elif uch == "B":  # speed boost: track duration in active_buffs
                self.inventory.active_buffs["speed_boost"] = TOOL_STATS["B"]["duration"]
            elif uch == "D":  # detector buff timer
                self.inventory.active_buffs["trap_detector"] = TOOL_STATS["D"]["duration"]

        # Key 
        if (cx, cy) in self.keys:
            self.keys.pop((cx, cy))
            self.inventory.tools["K"] = self.inventory.tools.get("K", 0) + 1
            r += REWARD_TOOL  

        return r

    def _tick_buffs(self):
        expired = []
        for k, v in self.inventory.active_buffs.items():
            nv = v - 1
            if nv <= 0:
                expired.append(k)
            else:
                self.inventory.active_buffs[k] = nv
        for k in expired:
            del self.inventory.active_buffs[k]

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


        # draw door
        for (x, y) in self.doors:
            pygame.draw.rect(
                self.window, (100, 120, 170),
                pygame.Rect(x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size)
            )
            pygame.draw.circle(
                self.window, (35, 40, 60),
                (int((x + 0.5) * self.cell_size), int((y + 0.55) * self.cell_size)),
                self.cell_size // 10
            )

        # helper: blit sprite centered in a cell
        def blit_centered(sprite, gx, gy):
            sw, sh = sprite.get_width(), sprite.get_height()
            ox = (self.cell_size - sw) // 2
            oy = (self.cell_size - sh) // 2
            self.window.blit(sprite, (gx * self.cell_size + ox, gy * self.cell_size + oy))

        # draw treasures
        for (x, y) in self.treasures.keys():
            spr = self.sprites.get("T")
            self.window.blit(spr, (x * self.cell_size, y * self.cell_size)) if spr is None else blit_centered(spr, x, y)

        # draw tools (P,B,D)
        for (x, y), ch in self.tools.items():
            key = "D_tool" if ch == "D" else ch
            spr = self.sprites.get(key)
            self.window.blit(spr, (x * self.cell_size, y * self.cell_size)) if spr is None else blit_centered(spr, x, y)

        # draw keys
        for (x, y) in self.keys:
            spr = self.sprites.get("K")
            self.window.blit(spr, (x * self.cell_size, y * self.cell_size)) if spr is None else blit_centered(spr, x, y)


        # HUD
        font = pygame.font.SysFont("Arial", 16)
        hud = (
            f"HP:{self.health}  "
            f"Treasures:{len(self.inventory.treasures)}  "
            f"P:{self.inventory.tools['P']} B:{self.inventory.tools['B']} "
            f"D:{self.inventory.tools['D']} K:{self.inventory.tools.get('K',0)}  "
            f"Buffs:{','.join([f'{k}:{v}' for k,v in self.inventory.active_buffs.items()])}  "
            f"Total:{self.total_reward:.0f}"
        )
        self.window.blit(font.render(hud, True, (255, 255, 255)), (10, 10))
        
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

        self.treasures = dict(self._treasures_orig)
        self.tools     = dict(self._tools_orig)
        self.keys      = dict(self._keys_orig)
        self.doors     = set(self._doors_orig)

        # reset inventory and health
        self.inventory = Inventory()
        self.health = 3
        self.total_reward = 0.0
        
        return observation, info
    
    def step(self, action):
        new_pos = self.agent_pos + self.action_to_direction[action]
        new_pos[0] = np.clip(new_pos[0], 0.5, self.width  - 0.5)
        new_pos[1] = np.clip(new_pos[1], 0.5, self.height - 0.5)

        reward = 0.0

        target_cell = (int(new_pos[0]), int(new_pos[1]))
        blocked = target_cell in self.walls

        if not blocked:
            if target_cell in self.doors:
                if self.inventory.tools.get("K", 0) > 0:
                    self.doors.remove(target_cell)
                    self.agent_pos = new_pos
                    reward += REWARD_UNLOCK
                else:
                    pass
            else:
                self.agent_pos = new_pos
    
        reward += self._pickup_if_present()
        self._tick_buffs()

        
        terminated = np.linalg.norm(self.agent_pos - self.goal_pos) < 0.5
        truncated = False
        if terminated:
            reward += 1  

        self.total_reward += reward

        return self._get_obs(), reward, terminated, truncated, self._get_info()
    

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


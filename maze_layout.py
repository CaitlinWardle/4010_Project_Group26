import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import csv
from hazards import BatteringRamTrap, SawTrap
from pirates import Pirate, detect_room_boundaries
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
        
        # Store the raw grid for room detection
        self.maze_grid = self.grid.tolist()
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
        
        # Pirate system
        self.pirates = []
        self.speed_penalty_duration = 0  # Duration of speed penalty from pirate collision

        # load item sprites from /assets 
        self.sprites = self._load_sprites()

        # env-level toggle for showing patrol areas
        self.show_patrol_areas = True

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
        
        # draw pirates
        for pirate in self.pirates:
            pirate.render(self.window)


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
        speed_status = f"SLOW:{self.speed_penalty_duration}" if self.speed_penalty_duration > 0 else "NORMAL"
        hud = (
            f"HP:{self.health}  "
            f"Treasures:{len(self.inventory.treasures)}  "
            f"P:{self.inventory.tools['P']} B:{self.inventory.tools['B']} "
            f"D:{self.inventory.tools['D']} K:{self.inventory.tools.get('K',0)}  "
            f"Buffs:{','.join([f'{k}:{v}' for k,v in self.inventory.active_buffs.items()])}  "
            f"Speed:{speed_status}  "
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
        self.speed_penalty_duration = 0
        
        return observation, info
    
    def step(self, action):
        # Apply speed penalty if active
        speed_multiplier = 0.5 if self.speed_penalty_duration > 0 else 1.0
        movement = self.action_to_direction[action] * speed_multiplier
        
        new_pos = self.agent_pos + movement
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

        if self.speed_penalty_duration > 0:
            self.speed_penalty_duration -= 1
        
        terminated = np.linalg.norm(self.agent_pos - self.goal_pos) < 0.5
        truncated = False
        if terminated:
            reward += 1  

        self.total_reward += reward

        return self._get_obs(), reward, terminated, truncated, self._get_info()
    

    def toggle_pirate_room_overlay(self, on: bool = None):
        """Toggle/show/hide pirate patrol area outlines at runtime."""
        if on is None:
            self.show_patrol_areas = not self.show_patrol_areas
        else:
            self.show_patrol_areas = bool(on)
        for p in self.pirates:
            p.show_patrol_area = self.show_patrol_areas

    def _cell_blocked(self, pos) -> bool:
        x, y = int(pos[0]), int(pos[1])
        return (x, y) in self.walls or (x, y) in self.doors
    
    def _push_player_away_from(self, from_pos: np.ndarray, strength: float = 0.5):
        # push along clear space; try full, then axis-aligned, else no push
        direction = self.agent_pos - from_pos
        n = np.linalg.norm(direction)
        if n == 0:
            return
        direction = direction / n

        candidates = [
            self.agent_pos + direction * strength,                        # full push
            self.agent_pos + np.array([direction[0]*strength, 0.0]),      # x only
            self.agent_pos + np.array([0.0, direction[1]*strength]),      # y only
        ]
        for cand in candidates:
            # clamp to bounds
            cand[0] = np.clip(cand[0], 0.5, self.width  - 0.5)
            cand[1] = np.clip(cand[1], 0.5, self.height - 0.5)
            if not self._cell_blocked(cand):
                self.agent_pos = cand
                return
        # if all blocked, don't move the player
    
    def _detect_wall_grid_lines(self):
        """Return (vertical_walls, horizontal_walls) indices by counting '+' density."""
        h, w = self.height, self.width
        plus_cols = [sum(1 for y in range(h) if self.grid[y][x] == '+') for x in range(w)]
        plus_rows = [sum(1 for x in range(w) if self.grid[y][x] == '+') for y in range(h)]
        # Columns/rows that are '+' for at least half the maze height/width = "wall lines"
        v_walls = [x for x, cnt in enumerate(plus_cols) if cnt >= int(h * 0.5)]
        h_walls = [y for y, cnt in enumerate(plus_rows) if cnt >= int(w * 0.5)]
        return v_walls, h_walls

    def _enumerate_rooms_once(self):
        """Compute all rectangular rooms now (no caching)."""
        v_walls, h_walls = self._detect_wall_grid_lines()
        rooms = []
        if len(v_walls) >= 2 and len(h_walls) >= 2:
            for j in range(len(h_walls) - 1):
                for i in range(len(v_walls) - 1):
                    min_x, max_x = v_walls[i], v_walls[i + 1]
                    min_y, max_y = h_walls[j], h_walls[j + 1]
                    rect = (min_x, min_y, max_x, max_y)
                    if self._rect_has_open_space(rect):
                        rooms.append(rect)
        print(f"[rooms] detected {len(rooms)} rooms")  # debug
        return rooms


    def _rect_has_open_space(self, rect):
        """Check if rectangle contains any open (non-wall, non-door) cells."""
        min_x, min_y, max_x, max_y = rect
        for y in range(min_y + 1, max_y):  # interior only
            for x in range(min_x + 1, max_x):
                if self.grid[y][x] not in ['+', 'X']:  # treat doors as walls here
                    return True
        return False

    def _nearest_open_in_rect(self, x, y, rect, max_radius=5):
        """Return a nearby open cell (x,y) inside rect; fallback to rect center if none."""
        min_x, min_y, max_x, max_y = rect
        x = int(np.clip(x, min_x + 1, max_x - 1))
        y = int(np.clip(y, min_y + 1, max_y - 1))
        if self.grid[y][x] not in ['+', 'X']:
            return (x, y)
        # expand search in Manhattan rings
        for r in range(1, max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    nx, ny = x + dx, y + dy
                    if min_x + 1 <= nx <= max_x - 1 and min_y + 1 <= ny <= max_y - 1:
                        if self.grid[ny][nx] not in ['+', 'X']:
                            return (nx, ny)
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    nx, ny = x + dx, y + dy
                    if min_x + 1 <= nx <= max_x - 1 and min_y + 1 <= ny <= max_y - 1:
                        if self.grid[ny][nx] not in ['+', 'X']:
                            return (nx, ny)
        # fallback: clamp to interior
        return (x, y)

    
    def add_pirate(self, start_pos: tuple, **kwargs):
        """Add a pirate to the environment with automatic room boundary detection."""
        # If no patrol_area is specified, detect it automatically from the maze
        if 'patrol_area' not in kwargs:
            room_boundaries = detect_room_boundaries(
                start_pos, 
                self.walls, 
                self.width, 
                self.height
            )
            kwargs['patrol_area'] = room_boundaries
            print(f"Auto-detected room boundaries for pirate at {start_pos}: {room_boundaries}")
        
        pirate = Pirate(
            start_pos=start_pos,
            cell_size=self.cell_size,
            **kwargs
        )
        self.pirates.append(pirate)
        return pirate

    def add_pirates_in_defined_rooms(self, num_pirates: int = 5, **kwargs):
        """
        Pick `num_pirates` distinct rooms at random and spawn one pirate in each.
        Recomputes rooms every call. No caching.
        """
        import random
        rooms = self._enumerate_rooms_once()
        if not rooms:
            print("[rooms] No rooms detected.")
            return 0

        if num_pirates > len(rooms):
            num_pirates = len(rooms)

        selected = random.sample(rooms, k=num_pirates)
        pirates_added = 0

        for rect in selected:
            min_x, min_y, max_x, max_y = rect

            # center snapped to open cell
            cx = (min_x + max_x) // 2
            cy = (min_y + max_y) // 2
            center = self._nearest_open_in_rect(cx, cy, rect)

            # 4-corner waypoints inset by 1
            waypoints = [
                (min_x + 1, min_y + 1),
                (max_x - 1, min_y + 1),
                (max_x - 1, max_y - 1),
                (min_x + 1, max_y - 1),
            ]
            wp_clean = [self._nearest_open_in_rect(x, y, rect) for (x, y) in waypoints]

            try:
                self.add_pirate(
                    start_pos=center,
                    patrol_area=rect,
                    detection_radius=kwargs.get("detection_radius", 2.5),
                    move_speed=kwargs.get("move_speed", 0.10),
                    chase_speed=kwargs.get("chase_speed", 0.20),
                    show_patrol_area=self.show_patrol_areas,  # respect toggle
                    attack_cooldown=kwargs.get("attack_cooldown", 0.75),
                    attack_damage=kwargs.get("attack_damage", 1.0),
                )
                pirates_added += 1
            except Exception as e:
                print(f"[rooms] Failed to spawn pirate in rect {rect}: {e}")

        print(f"[rooms] Spawned {pirates_added} pirates in random rooms.")
        return pirates_added

    def reset(self, seed=None):
        super().reset(seed=seed)
        if seed is not None:
            import random
            random.seed(seed)

        self.agent_pos = self.start_pos.copy()
        observation = self._get_obs()
        info = self._get_info()

        self.treasures = dict(self._treasures_orig)
        self.tools     = dict(self._tools_orig)
        self.keys      = dict(self._keys_orig)
        self.doors     = set(self._doors_orig)

        self.inventory = Inventory()
        self.health = 3
        self.total_reward = 0.0
        self.speed_penalty_duration = 0

        # fresh random pirates every reset
        self.pirates = []
        self.add_pirates_in_defined_rooms(
            num_pirates=5,
            detection_radius=2.5,
            move_speed=0.10,
            chase_speed=0.20,
            patrol_radius=1.5
        )

        return observation, info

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
        
        # Update pirates
        for pirate in env.pirates:
            pirate.update(dt, env.agent_pos, env.walls)

            if pirate.can_attack(env.agent_pos):
                env.health -= pirate.attack_damage
                pirate.on_attack()

                env.speed_penalty_duration = 30
                print(f"Pirate collision! Health: {env.health:.2f}, Speed penalty for 30 steps")

                # push player safely
                env._push_player_away_from(pirate.pos, strength=0.5)

                # also nudge the pirate away a bit to break the overlap lock
                away = pirate.pos - env.agent_pos
                n = float(np.linalg.norm(away)) + 1e-8
                step = (away / n) * 0.3
                # attempt x-only, y-only fallback like you do for the player
                cand_list = [
                    pirate.pos + step,
                    pirate.pos + np.array([step[0], 0.0]),
                    pirate.pos + np.array([0.0, step[1]]),
                ]
                for cand in cand_list:
                    cell = (int(cand[0]), int(cand[1]))
                    if cell not in env.walls and cell not in env.doors:
                        pirate.pos = cand
                        break
        env.render()

    env.close()


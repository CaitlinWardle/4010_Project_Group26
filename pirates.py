import pygame
import math
import numpy as np
import random
from typing import List, Tuple, Optional, Set

class Pirate:
    """
    Enemy pirate with patrol movement, detection radius, and chase behavior.
    On collision with player: -1 health and speed reduction.
    """
    
    def __init__(self, 
                 start_pos: Tuple[int, int], 
                 cell_size: int,
                 detection_radius: float = 3.0,
                 move_speed: float = 0.15,
                 chase_speed: float = 0.25,
                 patrol_area: Optional[Tuple[int, int, int, int]] = None,
                 show_patrol_area: bool = True,
                 attack_cooldown: float = 0.75,
                 attack_damage: float = 1.0):
        """
        Initialize a pirate with patrol behavior.
        
        Args:
            start_pos: Initial grid position (x, y)
            patrol_waypoints: List of grid positions to patrol between
            cell_size: Size of each grid cell in pixels
            detection_radius: Radius in grid units to detect player
            move_speed: Speed during patrol (grid units per frame)
            chase_speed: Speed when chasing player (grid units per frame)
            patrol_radius: Radius around waypoints for natural patrol movement
            patrol_area: (min_x, min_y, max_x, max_y) - area the pirate is confined to
        """
        self.cell_size = cell_size
        self.detection_radius = detection_radius
        self.move_speed = move_speed
        self.chase_speed = chase_speed
        self.show_patrol_area = show_patrol_area
        self.attack_cooldown = attack_cooldown # Seconds between successful hits
        self.attack_damage = attack_damage # Amount of damage dealt to player
        self._attack_cd_left = 0.0
        
        # Set up patrol area
        self.patrol_area = patrol_area if patrol_area is not None else (0, 0, 10, 10)
        
        # Position in grid coordinates (float for smooth movement)
        self.pos = np.array([start_pos[0] + 0.5, start_pos[1] + 0.5], dtype=np.float32)
        
        # State management
        self.state = "patrol"  # "patrol" or "chase"
        self.chase_target = None
        
        # Patrol behavior
        self.wander_angle = 0.0  # Current wander direction
        self.wander_speed = 0.8  # How fast to change wander direction
        self.last_direction = np.array([1.0, 0.0])  # Last movement direction

        # Attack behavior
        self.keepout_radius = 0.6 # pirate tries to stay atleast this far away from player
        self.attack_range = 0.45 # can attack only if within this range
        self.attack_reengage_delay = 0.90 # seconds pirate backs off after a successful attack
        self.retreat_distance = 1.20 # distance to retreat when a hit lands
        self._reengage_left = 0.0
        self.strafe_speed = max(0.08, self.move_speed * 0.5) # sideways movement speed
        
        # Visual properties
        self.color = (139, 69, 19)  # Brown color for pirate
        self.detection_color = (255, 0, 0, 50)  # Semi-transparent red for detection radius
        
        # Collision properties
        self.radius = 0.3  # Collision radius in grid units
        
        
    def update(self, dt: float, player_pos: np.ndarray, walls: set):
        """
        Update pirate behavior based on current state.
        
        Args:
            dt: Delta time since last update
            player_pos: Current player position in grid coordinates
            walls: Set of wall positions
        """

        if self._attack_cd_left > 0.0:
            self._attack_cd_left = max(0.0, self._attack_cd_left - dt)
        if self._reengage_left > 0.0:
            self._reengage_left = max(0.0, self._reengage_left - dt)

        # detect/chase
        if np.linalg.norm(self.pos - player_pos) <= self.detection_radius:
            self.state = "chase"
            self.chase_target = player_pos.copy()
        else:
            self.state = "patrol"
            self.chase_target = None

        # Move based on current state
        if self.state == "chase" and self.chase_target is not None:
            to_player = self.chase_target - self.pos
            dist = float(np.linalg.norm(to_player)) + 1e-8
            dirv = to_player / dist

            min_x, min_y, max_x, max_y = self.patrol_area
            if not (min_x <= self.chase_target[0] <= max_x and min_y <= self.chase_target[1] <= max_y):
                self.state = "patrol"
                self.chase_target = None
                self._patrol_movement(walls)
            else:
                # If we're in the re-engage window, move away from the player
                if self._reengage_left > 0.0:
                    retreat_target = self.pos - dirv * self.retreat_distance
                    self._move_towards_target_with_area_limit(retreat_target, self.chase_speed, walls)
                else:
                    # Normal chase unless *too* close: do a small circle/strafe
                    if dist <= getattr(self, "keepout_radius", 0.6):
                        perp = np.array([-dirv[1], dirv[0]])
                        if np.dot(perp, self.last_direction) < 0:
                            perp = -perp
                        circle_target = self.pos + perp * 0.75
                        strafe_speed = max(0.08, self.move_speed * 0.8)
                        self._move_towards_target_with_area_limit(circle_target, strafe_speed, walls)
                    else:
                        self._move_towards_target_with_area_limit(self.chase_target, self.chase_speed, walls)
        else:
            self._patrol_movement(walls)
    
    def can_attack(self, player_pos: np.ndarray) -> bool:
        """Check if the pirate can attack."""
        if self._attack_cd_left > 0.0:
            return False
        return float(np.linalg.norm(self.pos - player_pos)) <= self.attack_range

    def on_attack(self):
        """Handle pirate attack."""
        self._attack_cd_left = self.attack_cooldown
        self._reengage_left = self.attack_reengage_delay
    
    def _patrol_movement(self, walls: set):
        """Handle natural area-based patrol movement with wandering behavior."""
        # Update wander angle for natural movement
        self.wander_angle += (np.random.random() - 0.5) * self.wander_speed
        
        # Create a wander target within the patrol area
        min_x, min_y, max_x, max_y = self.patrol_area
        
        # Calculate a target point within the area with some randomness
        target_x = (min_x + max_x) / 2 + math.cos(self.wander_angle) * (max_x - min_x) * 0.3
        target_y = (min_y + max_y) / 2 + math.sin(self.wander_angle) * (max_y - min_y) * 0.3
        
        # Clamp target to patrol area
        target_x = np.clip(target_x, min_x + 0.5, max_x - 0.5)
        target_y = np.clip(target_y, min_y + 0.5, max_y - 0.5)
        
        target = np.array([target_x, target_y])
        
        # Move towards the target with area confinement
        self._move_towards_target_with_area_limit(target, self.move_speed, walls)
    
    def _move_towards_target_with_area_limit(self, target: np.ndarray, speed: float, walls: set):
        """Move towards a target position, avoiding walls and staying within patrol area."""
        # Calculate direction to target
        direction = target - self.pos
        distance = np.linalg.norm(direction)
        
        if distance > 0:
            direction = direction / distance
            
            # Calculate new position
            new_pos = self.pos + direction * speed
            
            # Check area boundaries first
            min_x, min_y, max_x, max_y = self.patrol_area
            if (new_pos[0] < min_x + 0.5 or new_pos[0] > max_x - 0.5 or 
                new_pos[1] < min_y + 0.5 or new_pos[1] > max_y - 0.5):
                # Hit area boundary - bounce back or change direction
                if new_pos[0] < min_x + 0.5 or new_pos[0] > max_x - 0.5:
                    direction[0] = -direction[0]  # Reverse X direction
                if new_pos[1] < min_y + 0.5 or new_pos[1] > max_y - 0.5:
                    direction[1] = -direction[1]  # Reverse Y direction
                
                # Recalculate position with new direction
                new_pos = self.pos + direction * speed
                self.last_direction = direction
            
            # Check for wall collisions
            new_cell = (int(new_pos[0]), int(new_pos[1]))
            if new_cell not in walls:
                self.pos = new_pos
                self.last_direction = direction
            else:
                # Try to move along walls (simple wall sliding)
                # Try horizontal movement first
                test_pos_h = self.pos + np.array([direction[0] * speed, 0])
                test_cell_h = (int(test_pos_h[0]), int(test_pos_h[1]))
                if test_cell_h not in walls:
                    self.pos = test_pos_h
                else:
                    # Try vertical movement
                    test_pos_v = self.pos + np.array([0, direction[1] * speed])
                    test_cell_v = (int(test_pos_v[0]), int(test_pos_v[1]))
                    if test_cell_v not in walls:
                        self.pos = test_pos_v
    
    def check_collision_with_player(self, player_pos: np.ndarray) -> bool:
        """
        Check if pirate collides with player.
        
        Args:
            player_pos: Player position in grid coordinates
            
        Returns:
            True if collision detected, False otherwise
        """
        distance = float(np.linalg.norm(self.pos - player_pos))
        return distance < (self.radius + 0.3)  # 0.3 is approximate player radius
    
    def render(self, surface: pygame.Surface):
        """Render the pirate, its detection radius, and patrol area."""
        # Convert grid position to pixel position
        pixel_pos = self.pos * self.cell_size
        
        # Draw patrol area boundary (room outline)
        if self.show_patrol_area and self.patrol_area is not None:
            min_x, min_y, max_x, max_y = self.patrol_area
            area_rect = pygame.Rect(
                min_x * self.cell_size, 
                min_y * self.cell_size,
                (max_x - min_x) * self.cell_size,
                (max_y - min_y) * self.cell_size
            )
            # Draw a more visible room boundary
            pygame.draw.rect(surface, (150, 150, 150), area_rect, 3)
        
        # Draw detection radius (only when chasing)
        if self.state == "chase":
            detection_radius_pixels = int(self.detection_radius * self.cell_size)
            detection_surface = pygame.Surface((detection_radius_pixels * 2, detection_radius_pixels * 2), pygame.SRCALPHA)
            pygame.draw.circle(detection_surface, self.detection_color, 
                             (detection_radius_pixels, detection_radius_pixels), detection_radius_pixels)
            surface.blit(detection_surface, 
                        (pixel_pos[0] - detection_radius_pixels, pixel_pos[1] - detection_radius_pixels))
        
        # Draw a simple eye to show direction
        if self.state == "chase":
            r_px = int(self.detection_radius * self.cell_size)
            srf = pygame.Surface((r_px*2, r_px*2), pygame.SRCALPHA)
            pygame.draw.circle(srf, self.detection_color, (r_px, r_px), r_px)
            surface.blit(srf, (pixel_pos[0]-r_px, pixel_pos[1]-r_px))

        pygame.draw.circle(surface, self.color, (int(pixel_pos[0]), int(pixel_pos[1])), int(self.radius * self.cell_size))

        # Simple eye using last_direction
        eye_offset = 3
        dir_vec = self.last_direction
        if np.linalg.norm(dir_vec) == 0:
            dir_vec = np.array([1.0, 0.0])
        eye_pos = pixel_pos + dir_vec * eye_offset
        pygame.draw.circle(surface, (255, 255, 255), (int(eye_pos[0]), int(eye_pos[1])), 2)

def detect_room_boundaries(start_pos: Tuple[int, int], walls: Set[Tuple[int, int]], 
                          maze_width: int, maze_height: int) -> Tuple[int, int, int, int]:
    """
    Detect the room boundaries for a given starting position in the maze.
    Uses a limited flood fill that stops at natural room boundaries.
    
    Args:
        start_pos: Starting position (x, y) in the maze
        walls: Set of wall positions
        maze_width: Width of the maze
        maze_height: Height of the maze
        
    Returns:
        Tuple of (min_x, min_y, max_x, max_y) defining the room boundaries
    """
    # Use a more restrictive flood fill that stops at narrow passages
    visited = set()
    room_cells = set()
    stack = [start_pos]
    
    # Limit the search to prevent it from spanning the entire maze
    max_room_size = 50  # Maximum number of cells in a room
    
    while stack and len(room_cells) < max_room_size:
        x, y = stack.pop()
        if (x, y) in visited or (x, y) in walls or x < 0 or x >= maze_width or y < 0 or y >= maze_height:
            continue
            
        visited.add((x, y))
        room_cells.add((x, y))
        
        # Check all 4 directions
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            new_x, new_y = x + dx, y + dy
            if (new_x, new_y) not in visited and (new_x, new_y) not in walls:
                # Check if this would create a very large room
                if len(room_cells) < max_room_size:
                    stack.append((new_x, new_y))
    
    if not room_cells:
        # Fallback: return a small area around start position
        return (start_pos[0] - 1, start_pos[1] - 1, start_pos[0] + 2, start_pos[1] + 2)
    
    # Find the boundaries of the room
    xs = [cell[0] for cell in room_cells]
    ys = [cell[1] for cell in room_cells]
    
    return (min(xs), min(ys), max(xs) + 1, max(ys) + 1)

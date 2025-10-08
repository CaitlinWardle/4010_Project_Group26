import pygame
import math
import numpy as np
import os

#abstract class
class Hazard:
    def update(self, dt): pass
    def checkpos_and_respond(self, agent_pos, walls=None):agent_pos, bool, str
    def render(self, surface): pass

#battering ram thows agent back unharmed
class BatteringRamTrap(Hazard):
    def __init__(self, pivot, cell_size, length=2.0, speed=0.05, variable_speed=True):
        self.pivot = np.array(pivot, dtype=np.float32)
        self.cell_size = cell_size
        self.length = length
        self.speed = speed
        self.variable_speed = variable_speed
        self.angle = 0.0
        self.time = 0.0

    def update(self, dt):
        self.time += dt
        omega = self.speed * (2 * math.pi)
        if self.variable_speed:
            self.angle = math.sin(self.time * omega) * 0.8
        else:
            self.angle += omega * dt
            if self.angle > math.pi:
                self.angle -= 2 * math.pi

    def render(self, surface):
        px, py = self.pivot * self.cell_size
        L = self.length * self.cell_size

        tip_x = px + L * math.sin(self.angle)
        tip_y = py + L * math.cos(self.angle)

        pygame.draw.line(surface, (220, 190, 60), (int(px), int(py)), (int(tip_x), int(tip_y)), 10)
        pygame.draw.circle(surface, (220, 190, 60), (int(px), int(py)), 6)

    def checkpos_and_respond(self, agent_pos, walls=None):
        px, py = self.pivot * self.cell_size
        L = self.length * self.cell_size
        tip_x = px + L * math.sin(self.angle)
        tip_y = py + L * math.cos(self.angle)
        agent_px = agent_pos * self.cell_size

        # Ram vector and agent vector
        ram_vec = np.array([tip_x - px, tip_y - py])
        ram_dir = ram_vec / np.linalg.norm(ram_vec)
        agent_vec = agent_px - np.array([px, py])

        dist_along = np.dot(agent_vec, ram_dir)
        dist_side = np.cross(ram_dir, agent_vec)

        #check collision zone near beam
        hit_zone = (0 < dist_along < np.linalg.norm(ram_vec)) and (abs(dist_side) < 20)
        if not hit_zone:
            return agent_pos, False, "0"

        #eetermine swing left or right
        swing_velocity = math.cos(self.time * (self.speed * 2 * math.pi))
        move_sign = np.sign(swing_velocity) if swing_velocity != 0 else np.sign(dist_side)
        push_dir = np.array([move_sign, 0])  # strictly horizontal push

        #apply knockback 
        knock_distance =50  # pixels
        step_size = 2
        current_px = np.copy(agent_px)

        if not walls:
            return (agent_px + push_dir * knock_distance) / self.cell_size, True, "0"

        for _ in range(0, int(knock_distance), step_size):
            next_px = current_px + push_dir * step_size
            cell_x = int(next_px[0] // self.cell_size)
            cell_y = int(next_px[1] // self.cell_size)
            if (cell_x, cell_y) in walls:
                return current_px / self.cell_size, True, "0"
            current_px = next_px

        return current_px / self.cell_size, True , "0"

#spining saw cuts agents 
class SawTrap:
    def __init__(self,
                 pivot,                  # (grid x, y) center of the axe  sprite
                 cell_size,
                 sprite_path="traps/Saw Trap - Level 1.png",
                 num_frames=16,
                 frame_w=64,
                 frame_h=64,
                 speed=0.06,             # animation speed (cycles/sec)
                 scale=1.0,
                 variable_speed=True):
        self.pivot = np.array(pivot, dtype=np.float32)
        self.cell_size = cell_size
        self.speed = float(speed)
        self.variable_speed = variable_speed
        self.scale = scale
        self.time = 0.0

        self.frame_w = frame_w
        self.frame_h = frame_h
        self.frames = []
        self.masks = []
        self.frame_index = 0

        # agent circle for per-pixel overlap
        self.agent_r = max(2, cell_size // 3)
        self._agent_surf = pygame.Surface((self.agent_r*2, self.agent_r*2), pygame.SRCALPHA)
        pygame.draw.circle(self._agent_surf, (255,255,255,255), (self.agent_r, self.agent_r), self.agent_r)
        self._agent_mask = pygame.mask.from_surface(self._agent_surf)

        self._load_frames(sprite_path, num_frames)

    def _load_frames(self, path, num_frames):
        sheet = pygame.image.load(path).convert_alpha()
        sw, sh = sheet.get_size()
        # allow auto-detect of frames if width matches exactly
        if num_frames * self.frame_w > sw:
            num_frames = sw // self.frame_w
        for i in range(num_frames):
            rect = pygame.Rect(i*self.frame_w, 0, self.frame_w, self.frame_h)
            frame = sheet.subsurface(rect).copy()
            if self.scale != 1.0:
                frame = pygame.transform.smoothscale(
                    frame, (int(self.frame_w*self.scale), int(self.frame_h*self.scale))
                )
            self.frames.append(frame)
            self.masks.append(pygame.mask.from_surface(frame))

    def update(self, dt):
        self.time += dt
        fps = 12.0
        self.frame_index = int((self.time * fps) % len(self.frames))

    def render(self, surface):
        px, py = self.pivot * self.cell_size
        frame = self.frames[self.frame_index]
        rect = frame.get_rect(center=(int(px), int(py)))
        surface.blit(frame, rect)

    def checkpos_and_respond(self, agent_pos, walls=None):
        px, py = self.pivot * self.cell_size
        agent_px = agent_pos * self.cell_size

        #current frame and rect in world
        frame = self.frames[self.frame_index]
        mask = self.masks[self.frame_index]
        frame_rect = frame.get_rect(center=(int(px), int(py)))

        #agent mask rect
        agent_rect = self._agent_surf.get_rect(center=(int(agent_px[0]), int(agent_px[1])))

        #perpixel overlap using masks
        offset = (agent_rect.left - frame_rect.left, agent_rect.top - frame_rect.top)
        hit_pt = mask.overlap(self._agent_mask, offset)
        if not hit_pt:
            return agent_pos, False, "0"

        # horizontal knockback direction
        move_sign = 1 if math.cos(self.time * (self.speed * 2 * math.pi)) > 0 else -1
        push_dir = np.array([move_sign, 0], dtype=np.float32)

        #step along push, stop before walls just enough to keep from rehitting
        knock_px = 20
        step_px = 2
        cur = agent_px.copy()
        for _ in range(0, knock_px, step_px):
            nxt = cur + push_dir * step_px
            if walls:
                cx = int(nxt[0] // self.cell_size)
                cy = int(nxt[1] // self.cell_size)
                if (cx, cy) in walls:
                    return cur / self.cell_size, True, "1"
            cur = nxt

        return cur / self.cell_size, True , "1"
    

#spike trap pops up and impales agent 
class SpikeTrap(Hazard):
    def __init__(self, pivot):
        self.pivot = np.array(pivot, dtype=np.float32)

    def update(self, dt):
        return 0

    def render(self, surface):
        return 0
        

    def checkpos_and_respond(self, agent_pos, walls=None):
        return 0

#agent drinks rum and is inhebriated 
class DrunkTrap(Hazard):
    def __init__(self, pivot):
        self.pivot = np.array(pivot, dtype=np.float32)

    def update(self, dt):
        return 0

    def render(self, surface):
        return 0
        

    def checkpos_and_respond(self, agent_pos, walls=None):
        return 0

#agent stepped in glue and is slowed down
class StickyTrap(Hazard):
    def __init__(self, pivot):
        self.pivot = np.array(pivot, dtype=np.float32)

    def update(self, dt):
        return 0

    def render(self, surface):
        return 0
        

    def checkpos_and_respond(self, agent_pos, walls=None):
        return 0
        

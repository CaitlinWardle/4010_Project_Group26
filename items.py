from dataclasses import dataclass, field
from typing import Dict, List

# -------- Tunable item stats --------
TREASURE_STATS = {
    # Map char -> {value, weight}
    "T": {"value": 50, "weight": 1.0},  # MVP treasure
    # (optional later) "C": {"value": 20, "weight": 0.5}, "G": {"value": 80, "weight": 1.5}
}

TOOL_STATS = {
    # Map char -> tool kind + params
    "P": {"kind": "potion",        "heal": 1,  "duration": 0},
    "B": {"kind": "speed_boost",   "speed": 0.5, "duration": 30},   # steps/frames
    "D": {"kind": "trap_detector", "reveal_radius": 3, "duration": 50},
    "K": {"kind": "key",           "duration": 0},                  # <-- key
}

# -------- Inventory & speed modeling (optional for human feel) --------
MAX_SLOTS = 3
BASE_SPEED = 1.0
SPEED_MIN = 0.5
SPEED_PER_WEIGHT = 0.10

# -------- Rewards (shaped baseline) --------
REWARD_TREASURE = 50.0
REWARD_TOOL = 10.0
REWARD_TOOL_USE = 5.0
REWARD_TOOL_USE_DETECTOR = 10.0
REWARD_UNLOCK = 5.0  # small bonus for unlocking a door
REWARD_EXIT_ALL = 200.0
REWARD_EXIT_PARTIAL = 100.0
REWARD_STEP = -1.0

# -------- Inventory object --------
@dataclass
class Inventory:
    treasures: List[str] = field(default_factory=list)       # e.g., ["T","T"]
    tools: Dict[str, int] = field(default_factory=lambda: {"P": 0, "B": 0, "D": 0, "K": 0})
    active_buffs: Dict[str, int] = field(default_factory=dict)  # e.g., {"speed_boost": 12}

    def total_weight(self) -> float:
        return sum(TREASURE_STATS[t]["weight"] for t in self.treasures)

    def slots_used(self) -> int:
        return len(self.treasures)

def current_speed(inv: Inventory) -> float:
    """For human-play animation only (RL still moves one tile per step)."""
    penalty = inv.total_weight() * SPEED_PER_WEIGHT
    boost = 0.5 if "speed_boost" in inv.active_buffs else 0.0
    return max(SPEED_MIN, BASE_SPEED + boost - penalty)

"""Hierarchical intrinsic progression & novelty reward tracker for self-directed Minecraft play."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple


@dataclass
class ProgressionConfig:
    grid_cell_size: float = 4.0
    new_chunk_reward: float = 0.25
    mine_first_reward: float = 2.5
    mine_repeat_reward: float = 0.8
    pickup_first_reward: float = 3.0
    pickup_repeat_reward: float = 1.0
    craft_first_reward: float = 6.0
    craft_repeat_reward: float = 2.0
    kill_first_reward: float = 5.0
    kill_repeat_reward: float = 2.0
    # Optional extensible tech-tree / endgame milestones (can be expanded via YAML later)
    milestone_bonuses: Dict[str, float] = field(
        default_factory=lambda: {
            "mine_block:oak_log": 2.0,
            "mine_block:birch_log": 2.0,
            "mine_block:spruce_log": 2.0,
            "mine_block:jungle_log": 2.0,
            "mine_block:acacia_log": 2.0,
            "mine_block:dark_oak_log": 2.0,
            "mine_block:stone": 3.0,
            "mine_block:cobblestone": 3.0,
            "mine_block:coal_ore": 4.0,
            "mine_block:iron_ore": 5.0,
            "mine_block:diamond_ore": 10.0,
            "pickup:oak_log": 2.0,
            "pickup:birch_log": 2.0,
            "pickup:spruce_log": 2.0,
            "pickup:cobblestone": 3.0,
            "pickup:coal": 4.0,
            "pickup:iron_ore": 5.0,
            "pickup:diamond": 12.0,
            "craft_item:oak_planks": 4.0,
            "craft_item:crafting_table": 6.0,
            "craft_item:wooden_pickaxe": 8.0,
            "craft_item:stone_pickaxe": 10.0,
            "craft_item:furnace": 10.0,
            "craft_item:iron_pickaxe": 15.0,
        }
    )


class ProgressionRewardTracker:
    """Computes self-supervised spatial novelty & interaction discovery rewards from MineRL stats.

    Rewards diminish smoothly with repetition (1 / sqrt(count)) so the agent does not farm
    a single trivial block forever, while first-time discoveries receive a strong curiosity boost.
    """

    STAT_CATEGORIES = (
        ("mine_block", "mine"),
        ("pickup", "pickup"),
        ("craft_item", "craft"),
        ("kill_entity", "kill"),
    )

    def __init__(self, config: Optional[ProgressionConfig] = None):
        self.config = config or ProgressionConfig()
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.prev_counts: Dict[str, Dict[str, int]] = {cat: {} for cat, _ in self.STAT_CATEGORIES}
        self.discovered_items: Set[str] = set()
        self.blocks_mined_total: int = 0
        self.items_picked_total: int = 0
        self.items_crafted_total: int = 0
        self.entities_killed_total: int = 0
        self.start_xz: Optional[Tuple[float, float]] = None
        self.max_displacement: float = 0.0

    def reset(self, initial_obs: dict) -> None:
        self.visited_cells.clear()
        self.prev_counts = {cat: {} for cat, _ in self.STAT_CATEGORIES}
        self.discovered_items.clear()
        self.blocks_mined_total = 0
        self.items_picked_total = 0
        self.items_crafted_total = 0
        self.entities_killed_total = 0
        self.start_xz = self._extract_xz(initial_obs)
        self.max_displacement = 0.0

        if self.start_xz is not None:
            self.visited_cells.add(self._to_cell(self.start_xz))

        # Snapshot initial stat counters so only newly earned deltas count
        for cat, _ in self.STAT_CATEGORIES:
            raw = initial_obs.get(cat)
            if isinstance(raw, dict):
                self.prev_counts[cat] = {k: int(v) for k, v in raw.items() if int(v) > 0}

    @staticmethod
    def _extract_xz(obs: dict) -> Optional[Tuple[float, float]]:
        loc = obs.get("location_stats")
        if isinstance(loc, dict) and "xpos" in loc and "zpos" in loc:
            return float(loc["xpos"]), float(loc["zpos"])
        return None

    def _to_cell(self, xz: Tuple[float, float]) -> Tuple[int, int]:
        s = self.config.grid_cell_size
        return int(math.floor(xz[0] / s)), int(math.floor(xz[1] / s))

    def step(self, obs: dict) -> Dict[str, float]:
        spatial_reward = 0.0
        discovery_reward = 0.0
        newly_discovered: list[str] = []

        xz = self._extract_xz(obs)
        if xz is not None:
            if self.start_xz is None:
                self.start_xz = xz
            disp = math.hypot(xz[0] - self.start_xz[0], xz[1] - self.start_xz[1])
            if disp > self.max_displacement:
                self.max_displacement = disp
            cell = self._to_cell(xz)
            if cell not in self.visited_cells:
                self.visited_cells.add(cell)
                spatial_reward += self.config.new_chunk_reward

        reward_params = {
            "mine": (self.config.mine_first_reward, self.config.mine_repeat_reward),
            "pickup": (self.config.pickup_first_reward, self.config.pickup_repeat_reward),
            "craft": (self.config.craft_first_reward, self.config.craft_repeat_reward),
            "kill": (self.config.kill_first_reward, self.config.kill_repeat_reward),
        }

        for cat, short in self.STAT_CATEGORIES:
            raw = obs.get(cat)
            if not isinstance(raw, dict):
                continue
            prev = self.prev_counts[cat]
            first_r, repeat_r = reward_params[short]

            for item_name, val in raw.items():
                count = int(val)
                if count <= 0:
                    continue
                old = prev.get(item_name, 0)
                if count > old:
                    delta = count - old
                    prev[item_name] = count
                    key = f"{cat}:{item_name}"

                    if short == "mine":
                        self.blocks_mined_total += delta
                    elif short == "pickup":
                        self.items_picked_total += delta
                    elif short == "craft":
                        self.items_crafted_total += delta
                    elif short == "kill":
                        self.entities_killed_total += delta

                    if key not in self.discovered_items:
                        self.discovered_items.add(key)
                        newly_discovered.append(key)
                        discovery_reward += first_r + self.config.milestone_bonuses.get(key, 0.0)
                        if delta > 1:
                            discovery_reward += repeat_r * (delta - 1) / math.sqrt(count)
                    else:
                        discovery_reward += repeat_r * delta / math.sqrt(count)

        return {
            "spatial_reward": spatial_reward,
            "discovery_reward": discovery_reward,
            "progression_reward": spatial_reward + discovery_reward,
            "visited_cells": float(len(self.visited_cells)),
            "blocks_mined": float(self.blocks_mined_total),
            "items_picked": float(self.items_picked_total),
            "items_crafted": float(self.items_crafted_total),
            "unique_discoveries": float(len(self.discovered_items)),
            "max_displacement": float(self.max_displacement),
            "new_events": len(newly_discovered),
            "newly_discovered": newly_discovered,
        }

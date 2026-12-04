"""YouTube-worthy smart highlight clip trigger engine for Minecraft self-learning AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set


# Low-value foliage items are grouped into a single representative clip so the clip folder
# does not get flooded with 15 different flower/grass species.
_FOLIAGE_KEYWORDS = (
    "grass",
    "fern",
    "leaves",
    "dandelion",
    "poppy",
    "orchid",
    "allium",
    "bluet",
    "tulip",
    "daisy",
    "cornflower",
    "lily",
    "rose",
    "peony",
    "lilac",
    "sunflower",
    "vine",
    "seagrass",
    "kelp",
    "wheat_seeds",
)


def _is_foliage(item_name: str) -> bool:
    low = item_name.lower()
    if low == "grass_block":
        return False
    return any(kw in low for kw in _FOLIAGE_KEYWORDS)


@dataclass
class ClipEvent:
    key: str            # Unique dedup key (or repeatable category tag)
    category: str       # intro | combat | damage | death | resource | craft | explore | milestone
    label: str          # Human-readable banner/filename suffix
    one_time: bool = True


class YouTubeClipTriggerEngine:
    """Detects compelling storytelling moments for YouTube editing and triggers FHD 60fps clips.

    Narrative coverage:
    - Intro: first spawn (~step 60) & early wandering (~step 360)
    - Survival & drama: taking damage, low-HP crisis, death
    - Combat: first/notable mob hits, first kill per mob type
    - Progression: first meaningful resource mined/picked (logs, dirt, stone, ores...), every first craft
    - Exploration: new biome discovered, distance milestones (50m/150m/300m)
    - Growth comparison: periodic evolution snapshots (5k/15k/30k/50k steps)
    """

    DISTANCE_MILESTONES = (50, 150, 300, 600)
    STEP_SNAPSHOTS = (5_000, 15_000, 30_000, 50_000)

    def __init__(self, already_recorded: Optional[Set[str]] = None):
        self.recorded_keys: Set[str] = set(already_recorded or set())
        self._last_life: Optional[float] = None
        self._last_damage_dealt_total: int = 0
        self._seen_biomes: Set[int] = set()
        self._cooldowns: Dict[str, int] = {}
        self._death_count: int = 0
        self._damage_clip_count: int = 0
        self._combat_clip_count: int = 0

    def reset_life(self, obs: dict) -> None:
        life_stats = obs.get("life_stats", {})
        if isinstance(life_stats, dict) and "life" in life_stats:
            self._last_life = float(life_stats["life"])
        else:
            self._last_life = 20.0

        self._last_damage_dealt_total = self._sum_stat_dict(obs.get("damage_dealt"))
        biome = self._extract_biome(obs)
        if biome is not None:
            self._seen_biomes.add(biome)

    @staticmethod
    def _sum_stat_dict(d) -> int:
        if not isinstance(d, dict):
            return 0
        total = 0
        for v in d.values():
            iv = int(v)
            if iv > 0:
                total += iv
        return total

    @staticmethod
    def _extract_biome(obs: dict) -> Optional[int]:
        loc = obs.get("location_stats", {})
        if isinstance(loc, dict) and "biome_id" in loc:
            return int(loc["biome_id"])
        return None

    def _can_fire_cooldown(self, tag: str, step: int, cooldown_steps: int) -> bool:
        last = self._cooldowns.get(tag, -10**9)
        if step - last >= cooldown_steps:
            self._cooldowns[tag] = step
            return True
        return False

    def evaluate(
        self,
        obs: dict,
        prog: dict,
        done: bool,
        global_step: int,
    ) -> List[ClipEvent]:
        events: List[ClipEvent] = []

        # 1) Early intro clips ("dropped a clueless AI into Minecraft")
        if global_step >= 60 and "intro_01_first_spawn" not in self.recorded_keys:
            events.append(ClipEvent("intro_01_first_spawn", "intro", "01_intro_first_spawn", one_time=True))
        if global_step >= 360 and "intro_02_early_wandering" not in self.recorded_keys:
            events.append(ClipEvent("intro_02_early_wandering", "intro", "02_intro_early_wandering", one_time=True))

        # 2) Evolution Before/After comparison snapshots
        for ms in self.STEP_SNAPSHOTS:
            key = f"milestone_step_{ms}"
            if global_step >= ms and key not in self.recorded_keys:
                events.append(ClipEvent(key, "milestone", f"milestone_step_{ms}", one_time=True))

        # 3) Health drop / Low-HP crisis / Death
        life_stats = obs.get("life_stats", {})
        cur_life = float(life_stats["life"]) if isinstance(life_stats, dict) and "life" in life_stats else self._last_life
        if cur_life is not None and self._last_life is not None:
            hp_loss = self._last_life - cur_life
            if hp_loss >= 2.0 and cur_life > 0.0:
                if "damage_first_hurt" not in self.recorded_keys:
                    events.append(ClipEvent("damage_first_hurt", "damage", "damage_first_hurt", one_time=True))
                elif self._damage_clip_count < 6 and self._can_fire_cooldown("damage_hurt", global_step, 400):
                    self._damage_clip_count += 1
                    events.append(
                        ClipEvent(
                            f"damage_hurt_{self._damage_clip_count}",
                            "damage",
                            f"damage_hurt_{self._damage_clip_count:02d}",
                            one_time=True,
                        )
                    )
            if 0.0 < cur_life <= 6.0 and self._last_life > 6.0:
                if self._can_fire_cooldown("danger_low_hp", global_step, 600):
                    key = f"danger_low_hp_{global_step}"
                    events.append(ClipEvent(key, "damage", "danger_low_hp", one_time=True))
            self._last_life = cur_life

        if done or (cur_life is not None and cur_life <= 0.0):
            self._death_count += 1
            if self._death_count <= 5 or self._can_fire_cooldown("death", global_step, 500):
                events.append(
                    ClipEvent(
                        f"death_{self._death_count:02d}_{global_step}",
                        "death",
                        f"death_{self._death_count:02d}",
                        one_time=True,
                    )
                )

        # 4) Combat: hitting mobs / animals
        dmg_total = self._sum_stat_dict(obs.get("damage_dealt"))
        if dmg_total > self._last_damage_dealt_total:
            if "combat_first_hit" not in self.recorded_keys:
                events.append(ClipEvent("combat_first_hit", "combat", "combat_first_hit", one_time=True))
            elif self._combat_clip_count < 6 and self._can_fire_cooldown("combat_hit", global_step, 400):
                self._combat_clip_count += 1
                events.append(
                    ClipEvent(
                        f"combat_hit_{self._combat_clip_count:02d}",
                        "combat",
                        f"combat_hit_{self._combat_clip_count:02d}",
                        one_time=True,
                    )
                )
        self._last_damage_dealt_total = dmg_total

        # 5) First-time resource mining, pickup, crafting, and entity kills
        for raw_key in prog.get("newly_discovered", []):
            cat, _, item_name = raw_key.partition(":")
            if cat == "craft_item":
                events.append(ClipEvent(raw_key, "craft", f"craft_{item_name}", one_time=True))
            elif cat == "kill_entity":
                events.append(ClipEvent(raw_key, "combat", f"kill_{item_name}", one_time=True))
            elif cat in ("mine_block", "pickup"):
                if _is_foliage(item_name):
                    foliage_key = f"first_{cat}_foliage"
                    if foliage_key not in self.recorded_keys:
                        events.append(ClipEvent(foliage_key, "resource", f"first_{cat}_foliage_{item_name}", one_time=True))
                else:
                    # Meaningful resource (wood logs, dirt, stone, ores, meat, tools, etc.)
                    events.append(ClipEvent(raw_key, "resource", f"{cat}_{item_name}", one_time=True))

        # 6) New biome & distance exploration milestones
        biome = self._extract_biome(obs)
        if biome is not None and biome not in self._seen_biomes:
            self._seen_biomes.add(biome)
            bkey = f"biome_new_{biome}"
            if len(self._seen_biomes) <= 8 and bkey not in self.recorded_keys:
                events.append(ClipEvent(bkey, "explore", f"explore_new_biome_{biome}", one_time=True))

        max_disp = float(prog.get("max_displacement", 0.0))
        for dist in self.DISTANCE_MILESTONES:
            dkey = f"explore_dist_{dist}m"
            if max_disp >= dist and dkey not in self.recorded_keys:
                events.append(ClipEvent(dkey, "explore", f"explore_reach_{dist}m", one_time=True))

        # Filter already-recorded one-time keys and mark them
        accepted: List[ClipEvent] = []
        for ev in events:
            if ev.one_time and ev.key in self.recorded_keys:
                continue
            self.recorded_keys.add(ev.key)
            accepted.append(ev)
        return accepted

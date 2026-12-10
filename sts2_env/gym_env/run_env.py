"""STS2 Full-Run Gymnasium Environment.

Wraps :class:`RunManager` to expose a complete STS2 run (Acts 0-2) as a
single Gymnasium episode.  Each ``step()`` call corresponds to one player
decision; non-interactive transitions (treasure collection, post-combat
bookkeeping, act transitions) are handled internally by RunManager.

Action space
------------
``Discrete(157)`` with **action masking** so that only the actions valid
for the current game phase are unmasked:

===========  ========  ====================================================
 Slice        Phase     Meaning
===========  ========  ====================================================
 0-114        COMBAT    Card/end-turn/potion actions from combat env
 115-119      MAP       Map choice 0-4
 120-123      CARD_RWD  Card reward pick 0-2, or skip
 124-126      CARD_RWD  Extra card reward picks 3-5 when present
 127-129      BOSS_REL  Boss relic choice 0-2
 130-139      SHOP      Shop action 0-9
 140-144      REST      Rest-site option 0-4
 145-148      EVENT     Event option 0-3
 149          TREASURE  Take and continue
 149          CARD_RWD  Reroll current card reward when available
 150-156      COMBAT    Select acting player 0-6
===========  ========  ====================================================

Observation space
-----------------
Flat ``float32`` vector of size ``RUN_OBS_SIZE``.

* Combat observation (202) -- reuses :func:`encode_observation`.
* Run-level state (20):
  - current_act, total_floor, and act_floor normalized by run scales (3)
  - player HP ratio and normalized gold                             (2)
  - normalized deck size and relic count                            (2)
  - num_potions / max_potion_slots (or 0)                        (2)
  - phase one-hot (8 phases)                                     (8)
  - ascension_level / 20                                         (1)
  - is_elite flag, is_boss flag                                  (2)
* Event-option memory scores (4) -- normalized prior floor averages for
  the currently offered event options, aligned with their action slots.
* Rest-site memory scores (5) -- normalized prior floor averages for the
  currently offered rest-site options, aligned with their action slots.
* Smith card-upgrade memory scores (114) -- normalized prior floor averages
  for offered upgrade cards, aligned with their choice action slots.
* Smith card identities (114 x 10) -- binary ``CardId`` values, aligned with
  offered cards.
* Smith upgrade profiles (114 x 11) -- upgrade availability, estimated impact,
  and normalized changes to card stats/effects, aligned with offered cards.
* Item candidate features -- card and relic identities, card stats/effects,
  rarity, and memory scores aligned with their action slots.

Reward
------
Sparse terminal component: **+1** for winning the run, **-1** for death or
timeout. Optional shaping also rewards floors and acts completed; card picks
and relic gains can receive bounded bonuses based on prior floor averages.
Event choices receive bonuses based on prior outcomes for that event-option pair.
Rest-site options receive bonuses based on prior outcomes for that option ID.
Smith upgrades receive separate card-specific bonuses based on previous runs.
Combat shaping uses a bounded potential based on enemy health removed and player
health remaining, discounted with the policy gamma.

Compatibility
-------------
Implements ``action_masks()`` for *sb3-contrib* ``MaskablePPO``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from sts2_env.cards.factory import create_card
from sts2_env.core.constants import (
    ACTION_SPACE_SIZE as COMBAT_ACTION_SPACE_SIZE,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
)
from sts2_env.core.enums import (
    CardId,
    CardRarity,
    CardTag,
    CardType,
    RelicRarity,
    RoomType,
)
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    get_action_mask,
    is_potion_action,
)
from sts2_env.gym_env.observation import OBS_SIZE as COMBAT_OBS_SIZE, encode_observation
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.relics.base import RelicId
from sts2_env.relics.registry import create_relic_by_name
from sts2_env.run.run_manager import RunManager

@dataclass(frozen=True)
class _ActionLayout:
    combat_start: int
    combat_size: int
    map_start: int
    map_size: int
    card_reward_start: int
    card_reward_size: int
    card_reward_extra_start: int
    card_reward_extra_size: int
    boss_relic_start: int
    boss_relic_size: int
    shop_start: int
    shop_size: int
    rest_start: int
    rest_size: int
    event_start: int
    event_size: int
    treasure_start: int
    treasure_size: int
    player_select_start: int
    player_select_size: int

    @property
    def card_reward_reroll(self) -> int:
        return self.treasure_start

    @property
    def total_actions(self) -> int:
        return self.player_select_start + self.player_select_size


def _build_action_layout() -> _ActionLayout:
    combat_start = 0
    combat_size = COMBAT_ACTION_SPACE_SIZE
    map_start = combat_start + combat_size
    map_size = 5
    card_reward_start = map_start + map_size
    card_reward_size = 4
    card_reward_extra_start = card_reward_start + card_reward_size
    card_reward_extra_size = 3
    boss_relic_start = card_reward_extra_start + card_reward_extra_size
    boss_relic_size = 3
    shop_start = boss_relic_start + boss_relic_size
    shop_size = 10
    rest_start = shop_start + shop_size
    rest_size = 5
    event_start = rest_start + rest_size
    event_size = 4
    treasure_start = event_start + event_size
    treasure_size = 1
    player_select_start = treasure_start + treasure_size
    player_select_size = 7
    return _ActionLayout(
        combat_start=combat_start,
        combat_size=combat_size,
        map_start=map_start,
        map_size=map_size,
        card_reward_start=card_reward_start,
        card_reward_size=card_reward_size,
        card_reward_extra_start=card_reward_extra_start,
        card_reward_extra_size=card_reward_extra_size,
        boss_relic_start=boss_relic_start,
        boss_relic_size=boss_relic_size,
        shop_start=shop_start,
        shop_size=shop_size,
        rest_start=rest_start,
        rest_size=rest_size,
        event_start=event_start,
        event_size=event_size,
        treasure_start=treasure_start,
        treasure_size=treasure_size,
        player_select_start=player_select_start,
        player_select_size=player_select_size,
    )


# ---------------------------------------------------------------------------
# Unified action-space layout
# ---------------------------------------------------------------------------

_LAYOUT = _build_action_layout()
TOTAL_ACTIONS = _LAYOUT.total_actions

# Export the legacy names that tests and callers already import.
_COMBAT_START = _LAYOUT.combat_start
_COMBAT_SIZE = _LAYOUT.combat_size
_MAP_START = _LAYOUT.map_start
_MAP_SIZE = _LAYOUT.map_size
_CARD_RWD_START = _LAYOUT.card_reward_start
_CARD_RWD_SIZE = _LAYOUT.card_reward_size
_CARD_RWD_EXTRA_START = _LAYOUT.card_reward_extra_start
_CARD_RWD_EXTRA_SIZE = _LAYOUT.card_reward_extra_size
_BOSS_RELIC_START = _LAYOUT.boss_relic_start
_BOSS_RELIC_SIZE = _LAYOUT.boss_relic_size
_SHOP_START = _LAYOUT.shop_start
_SHOP_SIZE = _LAYOUT.shop_size
_REST_START = _LAYOUT.rest_start
_REST_SIZE = _LAYOUT.rest_size
_EVENT_START = _LAYOUT.event_start
_EVENT_SIZE = _LAYOUT.event_size
_TREASURE_START = _LAYOUT.treasure_start
_TREASURE_SIZE = _LAYOUT.treasure_size
_CARD_RWD_REROLL = _LAYOUT.card_reward_reroll
_PLAYER_SELECT_START = _LAYOUT.player_select_start
_PLAYER_SELECT_SIZE = _LAYOUT.player_select_size

# ---------------------------------------------------------------------------
# Phase index for one-hot encoding (8 phases)
# ---------------------------------------------------------------------------

_PHASE_INDEX: dict[str, int] = {
    RunManager.PHASE_MAP_CHOICE: 0,
    RunManager.PHASE_COMBAT:     1,
    RunManager.PHASE_CARD_REWARD: 2,
    RunManager.PHASE_BOSS_RELIC:  3,
    RunManager.PHASE_SHOP:        4,
    RunManager.PHASE_REST_SITE:   5,
    RunManager.PHASE_EVENT:       6,
    RunManager.PHASE_TREASURE:    7,
}
NUM_PHASES = len(_PHASE_INDEX)

# ---------------------------------------------------------------------------
# Observation size
# ---------------------------------------------------------------------------

_RUN_STATE_SIZE = 20   # see module docstring
_EVENT_MEMORY_FEATURES = _LAYOUT.event_size
_REST_MEMORY_FEATURES = _LAYOUT.rest_size
_CARD_UPGRADE_MEMORY_FEATURES = _LAYOUT.combat_size - 1
_CARD_UPGRADE_MEMORY_START = (
    COMBAT_OBS_SIZE
    + _RUN_STATE_SIZE
    + _EVENT_MEMORY_FEATURES
    + _REST_MEMORY_FEATURES
)
_CARD_UPGRADE_ID_BITS = max(card_id.value for card_id in CardId).bit_length()
_CARD_UPGRADE_PROFILE_FEATURE_NAMES = (
    "upgrade_available",
    "upgrade_value_score",
    "damage_delta",
    "block_delta",
    "cost_delta",
    "star_cost_delta",
    "effect_vars_positive_delta",
    "effect_vars_negative_delta",
    "effect_vars_changed",
    "keyword_delta",
    "tag_delta",
)
_CARD_UPGRADE_PROFILE_FEATURES = len(_CARD_UPGRADE_PROFILE_FEATURE_NAMES)
_CARD_UPGRADE_SLOT_FEATURES = (
    _CARD_UPGRADE_ID_BITS + _CARD_UPGRADE_PROFILE_FEATURES
)
_CARD_UPGRADE_DETAIL_START = (
    _CARD_UPGRADE_MEMORY_START + _CARD_UPGRADE_MEMORY_FEATURES
)
_BASE_RUN_OBS_SIZE = (
    COMBAT_OBS_SIZE
    + _RUN_STATE_SIZE
    + _EVENT_MEMORY_FEATURES
    + _REST_MEMORY_FEATURES
    + _CARD_UPGRADE_MEMORY_FEATURES
    + _CARD_UPGRADE_MEMORY_FEATURES * _CARD_UPGRADE_SLOT_FEATURES
)
_CARD_CANDIDATE_COUNT = (
    _LAYOUT.card_reward_size - 1 + _LAYOUT.card_reward_extra_size
)
_SINGLE_RELIC_CANDIDATE_SLOT = _CARD_CANDIDATE_COUNT
_BOSS_RELIC_CANDIDATE_START = _SINGLE_RELIC_CANDIDATE_SLOT + 1
_SHOP_CANDIDATE_START = _BOSS_RELIC_CANDIDATE_START + _LAYOUT.boss_relic_size
_EVENT_CANDIDATE_START = _SHOP_CANDIDATE_START + _LAYOUT.shop_size - 1
ITEM_CANDIDATE_COUNT = _EVENT_CANDIDATE_START + _LAYOUT.event_size
ITEM_CANDIDATE_START = _BASE_RUN_OBS_SIZE

ITEM_KIND_FEATURES = 2
_CARD_TYPE_FEATURES = len(CardType)
_CARD_RARITY_FEATURES = len(CardRarity)
_RELIC_RARITY_FEATURES = len(RelicRarity)
_ITEM_NUMERIC_FEATURE_NAMES = (
    "cost",
    "star_cost",
    "damage",
    "block",
    "has_energy_cost_x",
    "has_star_cost_x",
    "upgraded",
    "effect_var_count",
    "effect_var_positive",
    "effect_var_negative",
    "keyword_count",
    "tag_count",
    "memory_score",
    "price",
    "enchantment_count",
    "enchantment_value",
)
_ITEM_METADATA_FEATURES = (
    _CARD_TYPE_FEATURES
    + _CARD_RARITY_FEATURES
    + _RELIC_RARITY_FEATURES
    + len(_ITEM_NUMERIC_FEATURE_NAMES)
)
_CARD_ID_CODES = {
    card_id: index for index, card_id in enumerate(CardId, start=1)
}
_RELIC_ID_CODES = {
    relic_id: len(_CARD_ID_CODES) + index
    for index, relic_id in enumerate(RelicId, start=1)
}
ITEM_ID_COUNT = len(_CARD_ID_CODES) + len(_RELIC_ID_CODES)
ITEM_ID_BITS = max(1, ITEM_ID_COUNT.bit_length())
ITEM_CANDIDATE_FEATURES = (
    ITEM_KIND_FEATURES + ITEM_ID_BITS + _ITEM_METADATA_FEATURES
)
RUN_OBS_SIZE = (
    ITEM_CANDIDATE_START + ITEM_CANDIDATE_COUNT * ITEM_CANDIDATE_FEATURES
)

_ITEM_METADATA_INDEX = {
    name: index
    for index, name in enumerate(
        _ITEM_NUMERIC_FEATURE_NAMES,
        start=_CARD_TYPE_FEATURES + _CARD_RARITY_FEATURES + _RELIC_RARITY_FEATURES,
    )
}


def _normalized_item_value(value: float, scale: float) -> float:
    return float(np.clip(value / scale, 0.0, 1.0))


@lru_cache(maxsize=None)
def _card_item_profile(card_id: CardId, upgraded: bool) -> tuple[float, ...]:
    card = create_card(card_id, upgraded=upgraded)
    features = np.zeros(_ITEM_METADATA_FEATURES, dtype=np.float32)
    features[list(CardType).index(card.card_type)] = 1.0
    rarity_start = _CARD_TYPE_FEATURES
    features[rarity_start + list(CardRarity).index(card.rarity)] = 1.0
    effect_values = tuple(card.effect_vars.values())
    positive_effect = sum(max(value, 0) for value in effect_values)
    negative_effect = sum(max(-value, 0) for value in effect_values)
    values = {
        "cost": _normalized_item_value(max(card.cost, 0), 5.0),
        "star_cost": _normalized_item_value(card.star_cost, 6.0),
        "damage": _normalized_item_value(card.base_damage or 0, 30.0),
        "block": _normalized_item_value(card.base_block or 0, 30.0),
        "has_energy_cost_x": float(card.has_energy_cost_x),
        "has_star_cost_x": float(card.has_star_cost_x),
        "upgraded": float(card.upgraded),
        "effect_var_count": _normalized_item_value(len(effect_values), 10.0),
        "effect_var_positive": _normalized_item_value(positive_effect, 30.0),
        "effect_var_negative": _normalized_item_value(negative_effect, 30.0),
        "keyword_count": _normalized_item_value(len(card.keywords), 10.0),
        "tag_count": _normalized_item_value(len(card.tags), 10.0),
    }
    for name, value in values.items():
        features[_ITEM_METADATA_INDEX[name]] = value
    return tuple(float(value) for value in features)


@lru_cache(maxsize=None)
def _relic_item_profile(relic_id: RelicId) -> tuple[float, ...]:
    relic = create_relic_by_name(relic_id)
    features = np.zeros(_ITEM_METADATA_FEATURES, dtype=np.float32)
    rarity_start = _CARD_TYPE_FEATURES + _CARD_RARITY_FEATURES
    features[rarity_start + list(RelicRarity).index(relic.rarity)] = 1.0
    return tuple(float(value) for value in features)


def _coerce_relic_id(value: object) -> RelicId | None:
    if isinstance(value, RelicId):
        return value
    if not isinstance(value, str):
        return None
    name = value.strip().replace(" ", "_").upper()
    return RelicId.__members__.get(name)


def _event_option_relic_id(
    event: object, action: Mapping[str, Any]
) -> RelicId | None:
    option_id = action.get("option_id")
    choices = getattr(event, "_choices", {})
    mapped_relic = (
        choices.get(option_id)
        if isinstance(choices, Mapping) and isinstance(option_id, str)
        else None
    )
    for value in (
        action.get("relic_id"),
        mapped_relic,
        option_id,
        action.get("label"),
    ):
        relic_id = _coerce_relic_id(value)
        if relic_id is not None:
            return relic_id
    return None


DEFAULT_MAX_STEPS = 10_000
DEFAULT_MAX_COMBAT_TURNS = 200

OBS_VALUE_LOW = -1.0
OBS_VALUE_HIGH = 10.0
OBS_CURRENT_ACT_SCALE = 3.0
OBS_TOTAL_FLOOR_SCALE = 50.0
OBS_ACT_FLOOR_SCALE = 20.0
OBS_GOLD_SCALE = 1000.0
OBS_DECK_SIZE_SCALE = 40.0
OBS_RELIC_COUNT_SCALE = 30.0
OBS_MAX_POTION_SLOTS_SCALE = 5.0
OBS_ASCENSION_SCALE = 20.0

# ---------------------------------------------------------------------------
# Reward constants
# ---------------------------------------------------------------------------

REWARD_WIN = 1.0
REWARD_DEATH = -1.0
FLOOR_PROGRESSION_REWARD = 0.02
ACT_COMPLETION_REWARD = 0.1
HP_DELTA_REWARD = 0.002
ITEM_MEMORY_FLOOR_NORMALIZER = 50.0
ITEM_MEMORY_PICK_REWARD = 0.1
COMBAT_POTENTIAL_WEIGHT = 0.1
DEFAULT_REWARD_GAMMA = 0.995
REST_SITE_HP_THRESHOLD = 0.5
REST_SITE_HP_PREFERENCE_REWARD = 0.1
REST_SITE_NON_HEAL_HP_PREFERENCE_REWARD = 0.5
CARD_UPGRADE_BASE_PICK_REWARD = 0.01
CARD_UPGRADE_EFFECT_PICK_REWARD = 0.05
STARTER_CARD_BONUS_MULTIPLIER = 0.5
STARTER_STRIKE_DEFEND_BONUS_MULTIPLIER = 0.1

_REWARD_COMPONENTS = (
    "card_memory",
    "card_upgrade_memory",
    "card_upgrade_effect",
    "event_memory",
    "relic_memory",
    "rest_site_memory",
    "rest_site_hp_preference",
    "floor_progression",
    "act_completion",
    "combat_potential",
    "terminal",
    "hp_delta",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CardUpgradeProfile:
    available: bool
    value_score: float
    damage_delta: int
    block_delta: int
    cost_delta: int
    star_cost_delta: int
    effect_vars_positive_delta: int
    effect_vars_negative_delta: int
    effect_vars_changed: int
    keyword_delta: int
    tag_delta: int

    def observation_features(self) -> tuple[float, ...]:
        return (
            float(self.available),
            self.value_score,
            _normalize_upgrade_delta(self.damage_delta, 20.0),
            _normalize_upgrade_delta(self.block_delta, 20.0),
            _normalize_upgrade_delta(self.cost_delta, 3.0),
            _normalize_upgrade_delta(self.star_cost_delta, 6.0),
            _normalize_upgrade_delta(self.effect_vars_positive_delta, 20.0),
            _normalize_upgrade_delta(self.effect_vars_negative_delta, 20.0),
            _normalize_upgrade_delta(self.effect_vars_changed, 10.0),
            _normalize_upgrade_delta(self.keyword_delta, 5.0),
            _normalize_upgrade_delta(self.tag_delta, 5.0),
        )

    def as_record(self) -> dict[str, int | float | bool]:
        return {
            "upgrade_available": self.available,
            "upgrade_value_score": self.value_score,
            "damage_delta": self.damage_delta,
            "block_delta": self.block_delta,
            "cost_delta": self.cost_delta,
            "star_cost_delta": self.star_cost_delta,
            "effect_vars_positive_delta": self.effect_vars_positive_delta,
            "effect_vars_negative_delta": self.effect_vars_negative_delta,
            "effect_vars_changed": self.effect_vars_changed,
            "keyword_delta": self.keyword_delta,
            "tag_delta": self.tag_delta,
        }


def _normalize_upgrade_delta(value: int, scale: float) -> float:
    return float(np.clip(value / scale, -1.0, 1.0))


@lru_cache(maxsize=None)
def _card_reward_bonus_multiplier(card_id: CardId) -> float:
    card = create_card(card_id)
    if card.rarity == CardRarity.BASIC and (
        CardTag.STRIKE in card.tags or CardTag.DEFEND in card.tags
    ):
        return STARTER_STRIKE_DEFEND_BONUS_MULTIPLIER
    if card.rarity == CardRarity.BASIC:
        return STARTER_CARD_BONUS_MULTIPLIER
    return 1.0


def card_reward_bonus_multiplier(card_id: str | CardId) -> float:
    if isinstance(card_id, str):
        card_id = CardId.__members__.get(card_id)
        if card_id is None:
            return 1.0
    return _card_reward_bonus_multiplier(card_id)


@lru_cache(maxsize=None)
def _card_upgrade_profile(card_id: CardId) -> _CardUpgradeProfile:
    base = create_card(card_id)
    upgraded = create_card(card_id, upgraded=True)
    if not upgraded.upgraded:
        return _CardUpgradeProfile(
            available=False,
            value_score=0.0,
            damage_delta=0,
            block_delta=0,
            cost_delta=0,
            star_cost_delta=0,
            effect_vars_positive_delta=0,
            effect_vars_negative_delta=0,
            effect_vars_changed=0,
            keyword_delta=0,
            tag_delta=0,
        )

    damage_delta = (upgraded.base_damage or 0) - (base.base_damage or 0)
    block_delta = (upgraded.base_block or 0) - (base.base_block or 0)
    cost_delta = upgraded.cost - base.cost
    star_cost_delta = upgraded.star_cost - base.star_cost
    effect_var_deltas = {
        key: upgraded.effect_vars.get(key, 0) - base.effect_vars.get(key, 0)
        for key in base.effect_vars.keys() | upgraded.effect_vars.keys()
    }
    positive_effect_delta = sum(
        max(delta, 0) for delta in effect_var_deltas.values()
    )
    negative_effect_delta = sum(
        min(delta, 0) for delta in effect_var_deltas.values()
    )
    beneficial_effect_delta = sum(
        max(
            -delta if "cost" in key.lower() or "loss" in key.lower() else delta,
            0,
        )
        for key, delta in effect_var_deltas.items()
    )
    keyword_delta = len(upgraded.keywords - base.keywords) - len(
        base.keywords - upgraded.keywords
    )
    tag_delta = len(upgraded.tags - base.tags) - len(base.tags - upgraded.tags)
    value_score = min(
        1.0,
        max(damage_delta, 0) / 10.0
        + max(block_delta, 0) / 10.0
        + max(-cost_delta, 0) / 2.0
        + max(-star_cost_delta, 0) / 4.0
        + beneficial_effect_delta / 20.0
        + max(keyword_delta, 0) * 0.1
        + max(tag_delta, 0) * 0.05,
    )
    return _CardUpgradeProfile(
        available=True,
        value_score=float(value_score),
        damage_delta=damage_delta,
        block_delta=block_delta,
        cost_delta=cost_delta,
        star_cost_delta=star_cost_delta,
        effect_vars_positive_delta=positive_effect_delta,
        effect_vars_negative_delta=negative_effect_delta,
        effect_vars_changed=sum(
            delta != 0 for delta in effect_var_deltas.values()
        ),
        keyword_delta=keyword_delta,
        tag_delta=tag_delta,
    )


class STS2RunEnv(gymnasium.Env):
    """Gymnasium environment for a complete STS2 run.

    Wraps :class:`RunManager` with a ``Discrete(157)`` action space and
    action masking suitable for ``MaskablePPO``.

    Parameters
    ----------
    character_id : str
        Character to play (``"Ironclad"``, ``"Silent"``, etc.).
    ascension_level : int
        Ascension level (0-20).
    max_steps : int
        Maximum environment steps before the episode is truncated.
    max_combat_turns : int
        Maximum turns within a single combat before it is force-ended
        as a loss.
    render_mode : str or None
        ``"ansi"`` for text rendering.
    start_with_neow : bool
        Start the run with Neow's ancient relic choice.
    floor_progression_reward : float
        Reward added for each newly reached floor when shaping is enabled.
    act_completion_reward : float
        Reward added for each completed act when shaping is enabled.
    gamma : float
        Discount factor used by the policy; must match it for potential-based shaping.
    combat_potential_weight : float
        Scale for the bounded combat potential, enabled with reward shaping.
    item_memory_floor_normalizer : float
        Floor count that scales item-memory scores to the range [0, 1].
    item_memory_pick_reward : float
        Maximum bonus reward for a remembered item pick.
    card_memory, relic_memory : mapping[str, float] or None
        Average prior floor count per item ID, used to shape card or relic picks.
    card_upgrade_memory : mapping[str, float] or None
        Average prior floor count per card ID upgraded at a Smith rest site.
    event_memory : mapping[tuple[str, str], float] or None
        Average prior floor count per event and option ID, used to shape event choices.
    rest_site_memory : mapping[str, float] or None
        Average prior floor count per selected rest-site option ID.

    Notes
    -----
    Episode end contract (Gymnasium termination convention): once ``step()``
    returns ``terminated=True`` or ``truncated=True`` the episode is over and
    the wrapped :class:`RunManager` is frozen -- any further ``step()`` call
    raises :class:`gymnasium.error.ClosedEnvironmentError`; ``reset()``
    starts a new episode and clears the flag.  On truncation (``step_count``
    reaches ``max_steps``) the run is judged a loss internally via
    ``RunState.lose_run()`` (matching the ``-1`` timeout reward and stopping
    the simulation from advancing), but the Gymnasium signal on that final
    step stays ``truncated=True`` with ``terminated=False``: ``is_over`` is
    the run layer's own loss state, and the environment keeps reporting the
    Gymnasium terminated/truncated separation unchanged.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        character_id: str = "Ironclad",
        ascension_level: int = 0,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_combat_turns: int = DEFAULT_MAX_COMBAT_TURNS,
        render_mode: str | None = None,
        act_count: int = 1, 
        reward_shaping: bool = False, 
        floor_progression_reward: float = FLOOR_PROGRESSION_REWARD,
        act_completion_reward: float = ACT_COMPLETION_REWARD,
        gamma: float = DEFAULT_REWARD_GAMMA,
        combat_potential_weight: float = COMBAT_POTENTIAL_WEIGHT,
        run_state: RunState = None,
        start_with_neow: bool = True,
        card_memory: Mapping[str, float] | None = None,
        card_upgrade_memory: Mapping[str, float] | None = None,
        relic_memory: Mapping[str, float] | None = None,
        event_memory: Mapping[tuple[str, str], float] | None = None,
        rest_site_memory: Mapping[str, float] | None = None,
        item_memory_floor_normalizer: float = ITEM_MEMORY_FLOOR_NORMALIZER,
        item_memory_pick_reward: float = ITEM_MEMORY_PICK_REWARD,
    ):
        super().__init__()

        self.observation_space = spaces.Box(
            low=OBS_VALUE_LOW,
            high=OBS_VALUE_HIGH,
            shape=(RUN_OBS_SIZE,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(_LAYOUT.total_actions)

        self._character_id = character_id
        self._ascension_level = ascension_level
        self.max_steps = max_steps
        self.max_combat_turns = max_combat_turns
        self.render_mode = render_mode
        self.act_count = act_count
        self.reward_shaping = reward_shaping
        self.floor_progression_reward = floor_progression_reward
        self.act_completion_reward = act_completion_reward
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if not combat_potential_weight >= 0.0:
            raise ValueError("combat_potential_weight must be non-negative.")
        if (
            not np.isfinite(item_memory_floor_normalizer)
            or item_memory_floor_normalizer <= 0.0
        ):
            raise ValueError(
                "item_memory_floor_normalizer must be finite and positive."
            )
        if not np.isfinite(item_memory_pick_reward) or item_memory_pick_reward < 0.0:
            raise ValueError("item_memory_pick_reward must be finite and non-negative.")
        self.gamma = gamma
        self.combat_potential_weight = combat_potential_weight
        self.item_memory_floor_normalizer = item_memory_floor_normalizer
        self.item_memory_pick_reward = item_memory_pick_reward
        self.run_state = run_state
        self.start_with_neow = start_with_neow
        self.card_memory = dict(card_memory or {})
        self.card_upgrade_memory = dict(card_upgrade_memory or {})
        self.relic_memory = dict(relic_memory or {})
        self.event_memory = dict(event_memory or {})
        self.rest_site_memory = dict(rest_site_memory or {})

        # Mutable state -- set during reset()
        self._mgr: RunManager | None = None
        self._step_count: int = 0
        self._card_reward_picks: list[dict[str, Any]] = []
        self._card_reward_decisions: list[dict[str, Any]] = []
        self._event_option_picks: list[dict[str, Any]] = []
        self._rest_site_decisions: list[dict[str, Any]] = []
        self._card_upgrade_picks: list[dict[str, Any]] = []
        self._pending_rest_site_smith_index: int | None = None
        #: Set when the episode ends (terminated or truncated). While set,
        #: step() raises ClosedEnvironmentError and the run manager is frozen.
        self._episode_ended: bool = False

        self._relic_reward_picks: list[dict[str, Any]] = []
        self._episode_reward_components = dict.fromkeys(
            _REWARD_COMPONENTS, 0.0
        )

    def set_card_memory(self, card_memory: Mapping[str, float]) -> None:
        self.card_memory = dict(card_memory)

    def set_card_upgrade_memory(
        self, card_upgrade_memory: Mapping[str, float]
    ) -> None:
        self.card_upgrade_memory = dict(card_upgrade_memory)

    def set_relic_memory(self, relic_memory: Mapping[str, float]) -> None:
        self.relic_memory = dict(relic_memory)

    def set_event_memory(
        self, event_memory: Mapping[tuple[str, str], float]
    ) -> None:
        self.event_memory = dict(event_memory)

    def set_rest_site_memory(self, rest_site_memory: Mapping[str, float]) -> None:
        self.rest_site_memory = dict(rest_site_memory)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        run_seed = int(self.np_random.integers(0, INT_MAX_EXCLUSIVE))
        self._mgr = RunManager(
            seed=run_seed,
            character_id=self._character_id,
            ascension_level=self._ascension_level,
            start_with_neow=self.start_with_neow,
        )
        self._step_count = 0
        self._card_reward_picks = []
        self._card_reward_decisions = []
        self._event_option_picks = []
        self._rest_site_decisions = []
        self._card_upgrade_picks = []
        self._pending_rest_site_smith_index = None
        self._relic_reward_picks = []
        self._episode_reward_components = dict.fromkeys(
            _REWARD_COMPONENTS, 0.0
        )
        self._episode_ended = False

        obs = self._encode_obs()
        info = self._build_info()
        return obs, info

    def step(
        self, action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._episode_ended:
            raise gymnasium.error.ClosedEnvironmentError(
                "STS2RunEnv episode has ended (terminated or truncated); "
                "call reset() before stepping again."
            )
        assert self._mgr is not None, "Must call reset() before step()"
        self._step_count += 1
        previous_relic_ids = set(self._mgr.run_state.player.relics)

        reward_components = dict.fromkeys(_REWARD_COMPONENTS, 0.0)
        previous_combat_potential = (
            self._combat_potential() if self.reward_shaping else 0.0
        )
        previous_floor = self._mgr.run_state.total_floor
        previous_act = self._mgr.run_state.current_act_index

        player = self._mgr.run_state.player
        previous_hp_ratio = player.current_hp / max(player.max_hp, 1)

        phase = self._mgr.phase
        actions = self._mgr.get_available_actions()

        # ---- dispatch action to RunManager ----
        try:
            if phase != RunManager.PHASE_COMBAT and any(a.get("action") in {"choose", "confirm_choice"} for a in actions):
                memory_reward, effect_reward = self._step_noncombat_choice(
                    action
                )
                reward_components["card_upgrade_memory"] += memory_reward
                reward_components["card_upgrade_effect"] += effect_reward
            elif phase == RunManager.PHASE_COMBAT:
                self._step_combat(action)
            elif phase == RunManager.PHASE_MAP_CHOICE:
                self._step_map_choice(action)
            elif phase == RunManager.PHASE_CARD_REWARD:
                reward_components["card_memory"] += self._step_card_reward(action)
            elif phase == RunManager.PHASE_BOSS_RELIC:
                self._step_boss_relic(action)
            elif phase == RunManager.PHASE_SHOP:
                self._step_shop(action)
            elif phase == RunManager.PHASE_REST_SITE:
                memory_reward, hp_preference_reward = self._step_rest_site(
                    action
                )
                reward_components["rest_site_memory"] += memory_reward
                reward_components["rest_site_hp_preference"] += (
                    hp_preference_reward
                )
            elif phase == RunManager.PHASE_EVENT:
                reward_components["event_memory"] += self._step_event(action)
            elif phase == RunManager.PHASE_TREASURE:
                self._step_treasure()
        except Exception:
            # Guard against simulation bugs so the episode can finish.
            # Force-end as a loss if the run is not already over.
            logger.exception("STS2RunEnv.step failed during phase %s with action %s", phase, action)
            if not self._mgr.is_over:
                self._mgr.run_state.lose_run()

        reward_components["relic_memory"] += self._record_new_relic_rewards(
            previous_relic_ids
        )

        # ---- terminal conditions ----
        terminated = self._mgr.is_over
        truncated = False

        if not terminated and self._step_count >= self.max_steps:
            truncated = True

        if truncated:
            # Timeout is judged as a loss (matches the -1 timeout reward):
            # end the run at the run-layer so no further simulation state
            # advances.  The Gymnasium signal on this final step stays
            # truncated=True / terminated=False (see class docstring).
            self._mgr.run_state.lose_run()
        if terminated or truncated:
            self._episode_ended = True

        if self.reward_shaping:
            run_state = self._mgr.run_state
            floors_gained = max(run_state.total_floor - previous_floor, 0)
            acts_completed = max(run_state.current_act_index - previous_act, 0)
            if terminated and self._mgr.player_won and acts_completed == 0:
                acts_completed = 1
            reward_components["floor_progression"] = (
                floors_gained * self.floor_progression_reward
            )
            reward_components["act_completion"] = (
                acts_completed * self.act_completion_reward
            )
            next_combat_potential = (
                0.0
                if terminated or truncated
                else self._combat_potential()
            )
            reward_components["combat_potential"] = (
                self.gamma * next_combat_potential
                - previous_combat_potential
            )
            new_player = self._mgr.run_state.player
            new_hp_ratio = new_player.current_hp / max(new_player.max_hp, 1)
            hp_delta = new_hp_ratio - previous_hp_ratio

            # penalize loss only
            if hp_delta < 0.0:
                reward_components["hp_delta"] = hp_delta * HP_DELTA_REWARD

        if terminated:
            reward_components["terminal"] = (
                REWARD_WIN if self._mgr.player_won else REWARD_DEATH
            )
        elif truncated:
            reward_components["terminal"] = REWARD_DEATH

        obs = self._encode_obs()
        info = self._build_info()
        reward = float(sum(reward_components.values()))
        for component, component_reward in reward_components.items():
            self._episode_reward_components[component] += component_reward
        info["reward_components"] = reward_components
        info["episode_reward_components"] = dict(self._episode_reward_components)
        if terminated or truncated:
            info["is_success"] = bool(terminated and self._mgr.player_won)
        return obs, float(reward), terminated, truncated, info

    def _combat_potential(self) -> float:
        mgr = self._mgr
        if mgr is None:
            return 0.0
        combat = mgr.get_combat_state()
        if combat is None or combat.is_over:
            return 0.0

        enemy_max_hp = sum(max(enemy.max_hp, 0) for enemy in combat.enemies)
        enemy_current_hp = sum(
            min(max(enemy.current_hp, 0), max(enemy.max_hp, 0))
            for enemy in combat.enemies
        )
        enemy_progress = (
            1.0 - enemy_current_hp / enemy_max_hp
            if enemy_max_hp > 0
            else 0.0
        )

        player_states = combat.combat_player_states
        if player_states:
            max_player_hp = sum(
                max(state.creature.max_hp, 0) for state in player_states
            )
            current_player_hp = sum(
                min(
                    max(state.creature.current_hp, 0),
                    max(state.creature.max_hp, 0),
                )
                for state in player_states
            )
            player_health = (
                current_player_hp / max_player_hp if max_player_hp > 0 else 0.0
            )
        else:
            player = combat.player
            player_health = (
                min(max(player.current_hp, 0), max(player.max_hp, 0))
                / player.max_hp
                if player.max_hp > 0
                else 0.0
            )

        return self.combat_potential_weight * (
            enemy_progress + player_health
        )

    def action_masks(self) -> np.ndarray:
        """Return a boolean mask over the unified discrete action space.

        Required by *sb3-contrib* ``MaskablePPO``.
        """
        layout = _LAYOUT
        mask = np.zeros(layout.total_actions, dtype=np.int8)

        if self._mgr is None or self._episode_ended or self._mgr.is_over:
            # Fallback: unmask a single action so sampling never fails.
            mask[0] = 1
            return mask

        phase = self._mgr.phase
        actions = self._mgr.get_available_actions()

        if phase != RunManager.PHASE_COMBAT and any(a.get("action") in {"choose", "confirm_choice"} for a in actions):
            if any(a.get("action") == "confirm_choice" for a in actions):
                mask[layout.combat_start] = 1
            choose_actions = [a for a in actions if a.get("action") == "choose"]
            for i in range(min(len(choose_actions), layout.combat_size - 1)):
                mask[layout.combat_start + 1 + i] = 1
        elif phase == RunManager.PHASE_COMBAT:
            combat = self._mgr.get_combat_state()
            if combat is not None:
                selected_action = next(
                    (a for a in actions if a.get("action") == "select_player" and a.get("selected")),
                    None,
                )
                selected_owner = combat.primary_player
                if selected_action is not None:
                    for state in combat.combat_player_states:
                        if state.player_state.player_id == selected_action.get("player_id"):
                            selected_owner = state.creature
                            break
                combat_mask = get_action_mask(combat, owner=selected_owner)
                available_combat_slots = max(0, len(mask) - layout.combat_start)
                n = min(len(combat_mask), layout.combat_size, available_combat_slots)
                mask[layout.combat_start: layout.combat_start + n] = combat_mask[:n]
                select_actions = [
                    a for a in actions if a.get("action") == "select_player"
                ]
                for i in range(min(len(select_actions), layout.player_select_size)):
                    mask[layout.player_select_start + i] = 1
            else:
                mask[layout.combat_start] = 1  # end turn fallback

        elif phase == RunManager.PHASE_MAP_CHOICE:
            n = min(len(actions), layout.map_size)
            for i in range(n):
                mask[layout.map_start + i] = 1

        elif phase == RunManager.PHASE_CARD_REWARD:
            if any(a.get("action") == "pick_potion" for a in actions):
                mask[layout.card_reward_start] = 1
                mask[layout.card_reward_start + 3] = 1
            elif any(a.get("action") == "pick_relic_reward" for a in actions):
                mask[layout.card_reward_start] = 1
                if any(a.get("action") == "skip_relic" for a in actions):
                    mask[layout.card_reward_start + 3] = 1
            else:
                mask[layout.card_reward_start + 3] = 1
                pick_actions = [a for a in actions if a.get("action") == "pick_card"]
                for i in range(min(len(pick_actions), 3)):
                    mask[layout.card_reward_start + i] = 1
                extra_cards = max(0, len(pick_actions) - 3)
                for i in range(min(extra_cards, layout.card_reward_extra_size)):
                    mask[layout.card_reward_extra_start + i] = 1
                if any(a.get("action") == "reroll_card_reward" for a in actions):
                    mask[layout.card_reward_reroll] = 1

        elif phase == RunManager.PHASE_BOSS_RELIC:
            n = min(
                sum(1 for a in actions if a.get("action") == "pick_relic"),
                layout.boss_relic_size,
            )
            for i in range(n):
                mask[layout.boss_relic_start + i] = 1

        elif phase == RunManager.PHASE_SHOP:
            # Action 0 = leave (always valid when in shop)
            mask[layout.shop_start] = 1
            self._mask_shop(actions, mask)

        elif phase == RunManager.PHASE_REST_SITE:
            rest_actions = [
                a for a in actions if a.get("action") == "rest_option"
            ]
            for i in range(min(len(rest_actions), layout.rest_size)):
                mask[layout.rest_start + i] = 1

        elif phase == RunManager.PHASE_EVENT:
            event_actions = [
                a for a in actions if a.get("action") == "event_choice"
            ]
            for i in range(min(len(event_actions), layout.event_size)):
                mask[layout.event_start + i] = 1

        elif phase == RunManager.PHASE_TREASURE:
            mask[layout.treasure_start] = 1

        # Safety: guarantee at least one action is unmasked.
        if mask.sum() == 0:
            mask[0] = 1

        return mask

    # ------------------------------------------------------------------
    # Action dispatch helpers
    # ------------------------------------------------------------------

    def _step_combat(self, action: int) -> None:
        """Translate a unified action index into a RunManager combat action."""
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        combat = mgr.get_combat_state()
        if combat is None or combat.is_over:
            return

        if layout.player_select_start <= action < layout.player_select_start + layout.player_select_size:
            select_actions = [
                a for a in mgr.get_available_actions()
                if a.get("action") == "select_player"
            ]
            idx = action - layout.player_select_start
            if 0 <= idx < len(select_actions):
                mgr.take_action(select_actions[idx])
            return

        local = max(0, min(action - layout.combat_start, layout.combat_size - 1))
        if combat.pending_choice is not None:
            if local == 0:
                mgr.take_action({"action": "confirm_choice"})
            else:
                mgr.take_action({"action": "choose", "index": local - 1})
        else:
            if is_potion_action(local):
                slot_idx, target_idx = action_to_potion_and_target(local)
                if slot_idx is not None:
                    combat_now = mgr.get_combat_state()
                    if combat_now is not None and not combat_now.is_over:
                        combat_now.use_potion(slot_idx, target_index=target_idx)
            else:
                hand_idx, target_idx = action_to_card_and_target(local)

                if hand_idx is None:
                    mgr.take_action({"action": "end_turn"})
                else:
                    act: dict[str, Any] = {
                        "action": "play_card",
                        "hand_index": hand_idx,
                    }
                    if target_idx is not None:
                        act["target_index"] = target_idx
                    result = mgr.take_action(act)
                    if not result.get("success", True) and not mgr.is_over:
                        if mgr.phase == RunManager.PHASE_COMBAT:
                            combat2 = mgr.get_combat_state()
                            if combat2 is not None and not combat2.is_over:
                                mgr.take_action({"action": "end_turn"})

        # Force-end combat if it exceeds the turn limit.
        if mgr.phase == RunManager.PHASE_COMBAT:
            combat_now = mgr.get_combat_state()
            if (
                combat_now is not None
                and not combat_now.is_over
                and combat_now.turn_count > self.max_combat_turns
            ):
                mgr.run_state.player.current_hp = 0
                mgr.run_state.lose_run()

    def _step_map_choice(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = mgr.get_available_actions()
        if not actions:
            return
        local = max(0, min(action - layout.map_start, len(actions) - 1))
        mgr.take_action(actions[local])

    def _card_memory_pick_record(
        self, actions: list[dict], card_index: int
    ) -> dict[str, Any] | None:
        selected = next(
            (
                item for item in actions
                if item.get("action") == "pick_card"
                and item.get("index") == card_index
            ),
            None,
        )
        if selected is None:
            return None
        card_id = selected.get("card_id")
        if not isinstance(card_id, str):
            raise TypeError("Pick-card action is missing a string card_id.")
        average_floors = self.card_memory.get(card_id)
        bonus = 0.0
        if average_floors is not None:
            floor_score = min(
                max(average_floors / self.item_memory_floor_normalizer, 0.0),
                1.0,
            )
            bonus = (
                self.item_memory_pick_reward
                * floor_score
                * card_reward_bonus_multiplier(card_id)
            )
        return {"card_id": card_id, "bonus_reward": bonus}

    def _record_new_relic_rewards(self, previous_relic_ids: set[str]) -> float:
        mgr = self._mgr
        assert mgr is not None
        total_bonus = 0.0
        for relic_id in mgr.run_state.player.relics:
            if relic_id in previous_relic_ids:
                continue
            average_floors = self.relic_memory.get(relic_id)
            bonus = 0.0
            if average_floors is not None:
                floor_score = min(
                    max(average_floors / self.item_memory_floor_normalizer, 0.0),
                    1.0,
                )
                bonus = self.item_memory_pick_reward * floor_score
            self._relic_reward_picks.append({
                "relic_id": relic_id,
                "bonus_reward": bonus,
            })
            total_bonus += bonus
            previous_relic_ids.add(relic_id)
        return total_bonus

    def _card_reward_decision_record(
        self,
        actions: list[dict],
        decision: str,
        selected_index: int | None = None,
        bonus_reward: float = 0.0,
    ) -> dict[str, Any] | None:
        mgr = self._mgr
        assert mgr is not None
        card_actions = [
            item for item in actions
            if item.get("action") == "pick_card"
        ]
        if not card_actions:
            return None

        offered_cards = []
        for item in card_actions:
            card_id = item.get("card_id")
            if not isinstance(card_id, str):
                raise TypeError("Pick-card offer is missing a string card_id.")
            offered_cards.append({
                "card_id": card_id,
                "rarity": item.get("rarity"),
                "upgraded": bool(item.get("upgraded", False)),
                "enchantments": dict(item.get("enchantments", {})),
            })

        selected_card_id = None
        if decision == "pick":
            selected = next(
                (
                    item for item in card_actions
                    if item.get("index") == selected_index
                ),
                None,
            )
            if selected is None:
                raise RuntimeError(
                    "Selected card index was not present in the current offer."
                )
            selected_card_id = selected["card_id"]

        return {
            "floor": int(mgr.run_state.total_floor),
            "offered_cards": offered_cards,
            "decision": decision,
            "selected_card_id": selected_card_id,
            "selected_card_index": (
                int(selected_index) if decision == "pick" else None
            ),
            "bonus_reward": float(bonus_reward),
        }

    def _step_card_reward(self, action: int) -> float:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = mgr.get_available_actions()
        if any(a.get("action") == "pick_potion" for a in actions):
            local = action - layout.card_reward_start
            if local == 0:
                mgr.take_action({"action": "pick_potion"})
            else:
                mgr.take_action({"action": "skip_potion"})
            return 0.0
        if any(a.get("action") == "pick_relic_reward" for a in actions):
            local = action - layout.card_reward_start
            if local == 0:
                mgr.take_action({"action": "pick_relic_reward"})
            else:
                mgr.take_action({"action": "skip_relic"})
            return 0.0

        if action == layout.card_reward_reroll and any(a.get("action") == "reroll_card_reward" for a in actions):
            decision_record = self._card_reward_decision_record(
                actions, "reroll"
            )
            mgr.take_action({"action": "reroll_card_reward"})
            if decision_record is not None:
                self._card_reward_decisions.append(decision_record)
            return 0.0

        if layout.card_reward_extra_start <= action < layout.card_reward_extra_start + layout.card_reward_extra_size:
            card_index = 3 + (action - layout.card_reward_extra_start)
            pick_record = self._card_memory_pick_record(actions, card_index)
            decision_record = self._card_reward_decision_record(
                actions,
                "pick",
                selected_index=card_index,
                bonus_reward=(
                    float(pick_record["bonus_reward"])
                    if pick_record is not None
                    else 0.0
                ),
            )
            mgr.take_action({"action": "pick_card", "index": card_index})
            if pick_record is not None:
                self._card_reward_picks.append(pick_record)
                if decision_record is not None:
                    self._card_reward_decisions.append(decision_record)
                return float(pick_record["bonus_reward"])
            return 0.0

        local = action - layout.card_reward_start

        if local == 3 or local < 0 or local > 3:
            # Skip
            decision_record = self._card_reward_decision_record(
                actions, "skip"
            )
            mgr.take_action({"action": "skip"})
            if decision_record is not None:
                self._card_reward_decisions.append(decision_record)
            return 0.0
        else:
            pick_record = self._card_memory_pick_record(actions, local)
            decision_record = self._card_reward_decision_record(
                actions,
                "pick",
                selected_index=local,
                bonus_reward=(
                    float(pick_record["bonus_reward"])
                    if pick_record is not None
                    else 0.0
                ),
            )
            mgr.take_action({"action": "pick_card", "index": local})
            if pick_record is not None:
                self._card_reward_picks.append(pick_record)
                if decision_record is not None:
                    self._card_reward_decisions.append(decision_record)
                return float(pick_record["bonus_reward"])
            return 0.0

    def _step_boss_relic(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        local = max(0, min(action - layout.boss_relic_start, layout.boss_relic_size - 1))
        mgr.take_action({"action": "pick_relic", "index": local})

    def _step_shop(self, action: int) -> None:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        local = action - layout.shop_start

        if local <= 0 or local >= layout.shop_size:
            mgr.take_action({"action": "leave_shop"})
            return

        # Map local index to a concrete shop action from RunManager.
        # We build a canonical ordered list of buyable actions and pick by
        # index.  Action 0 = leave (handled above), 1-N = buy items.
        buyable = self._get_shop_buy_actions()
        idx = local - 1
        if 0 <= idx < len(buyable):
            mgr.take_action(buyable[idx])
        else:
            # Index out of range -- just leave the shop.
            mgr.take_action({"action": "leave_shop"})

    def _rest_site_pick_record(
        self, actions: list[dict], option_index: int
    ) -> dict[str, Any] | None:
        mgr = self._mgr
        assert mgr is not None
        option = next(
            (
                item for index, item in enumerate(actions)
                if index == option_index
                and item.get("action") == "rest_option"
            ),
            None,
        )
        if option is None:
            return None

        option_id = option.get("option_id")
        if not isinstance(option_id, str) or not option_id:
            raise TypeError("Rest-site option is missing a non-empty option_id.")

        player = mgr.run_state.player
        hp_before = int(player.current_hp)
        max_hp_before = int(player.max_hp)
        hp_ratio = (
            hp_before / max_hp_before if max_hp_before > 0 else 0.0
        )
        offered_option_ids = list(dict.fromkeys(
            item["option_id"]
            for item in actions
            if item.get("action") == "rest_option"
            and isinstance(item.get("option_id"), str)
        ))
        preferred_option_ids = (
            [
                option_id
                for option_id in offered_option_ids
                if option_id != "HEAL"
            ]
            if hp_ratio > REST_SITE_HP_THRESHOLD
            else (["HEAL"] if "HEAL" in offered_option_ids else [])
        )
        preference_reward = (
            REST_SITE_NON_HEAL_HP_PREFERENCE_REWARD
            if hp_ratio > REST_SITE_HP_THRESHOLD
            else REST_SITE_HP_PREFERENCE_REWARD
        )
        hp_preference_bonus = (
            preference_reward if option_id in preferred_option_ids else 0.0
        )

        average_floors = self.rest_site_memory.get(option_id)
        floor_score = 0.0
        if average_floors is not None:
            floor_score = min(
                max(average_floors / self.item_memory_floor_normalizer, 0.0),
                1.0,
            )
        bonus = self.item_memory_pick_reward * floor_score
        offered_options = [
            {
                "option_id": item["option_id"],
                "label": item.get("label", item["option_id"]),
                "description": item.get("description", ""),
                "target_player_id": (
                    int(item["target_player_id"])
                    if item.get("target_player_id") is not None
                    else None
                ),
            }
            for item in actions
            if item.get("action") == "rest_option"
        ]
        record: dict[str, Any] = {
            "floor": int(mgr.run_state.total_floor),
            "offered_options": offered_options,
            "option_id": option_id,
            "label": option.get("label", option_id),
            "description": option.get("description", ""),
            "target_player_id": (
                int(option["target_player_id"])
                if option.get("target_player_id") is not None
                else None
            ),
            "hp_before": hp_before,
            "max_hp_before": max_hp_before,
            "hp_threshold_preferred_options": preferred_option_ids,
            "hp_threshold_preferred_option": (
                preferred_option_ids[0]
                if len(preferred_option_ids) == 1
                else None
            ),
            "hp_preference_bonus": float(hp_preference_bonus),
            "bonus_reward": float(bonus),
            "result": "",
        }
        if option_id == "SMITH":
            record["upgraded_card_ids"] = []
            record["upgraded_cards"] = []
        return record

    def _step_rest_site(self, action: int) -> tuple[float, float]:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = [
            a for a in mgr.get_available_actions()
            if a.get("action") == "rest_option"
        ]
        if not actions:
            return 0.0, 0.0
        local = max(0, min(action - layout.rest_start, len(actions) - 1))
        record = self._rest_site_pick_record(actions, local)
        result = mgr.take_action(actions[local])
        if record is None:
            return 0.0, 0.0
        record["result"] = result.get("description", "")
        if record["option_id"] in {"HEAL", "MEND"}:
            record["hp_healed"] = int(result["hp_healed"])
        self._rest_site_decisions.append(record)
        if (
            record["option_id"] == "SMITH"
            and mgr.run_state.pending_choice is not None
        ):
            self._pending_rest_site_smith_index = (
                len(self._rest_site_decisions) - 1
            )
        return (
            float(record["bonus_reward"]),
            float(record["hp_preference_bonus"]),
        )

    def _event_option_pick_record(
        self, actions: list[dict], option_index: int
    ) -> dict[str, Any] | None:
        mgr = self._mgr
        assert mgr is not None
        option = next(
            (
                item for index, item in enumerate(actions)
                if index == option_index
                and item.get("action") == "event_choice"
            ),
            None,
        )
        if option is None:
            return None

        event_id = self._event_memory_event_id()
        option_id = option.get("option_id")
        if not isinstance(option_id, str):
            raise TypeError("Event choice is missing a string option_id.")

        average_floors = self.event_memory.get((event_id, option_id))
        bonus = 0.0
        if average_floors is not None:
            floor_score = min(
                max(average_floors / self.item_memory_floor_normalizer, 0.0),
                1.0,
            )
            bonus = self.item_memory_pick_reward * floor_score
        offered_options = []
        for item in actions:
            offered_option_id = item.get("option_id")
            if not isinstance(offered_option_id, str):
                raise TypeError("Event choice is missing a string option_id.")
            label = item.get("label", offered_option_id)
            description = item.get("description", "")
            if not isinstance(label, str) or not isinstance(description, str):
                raise TypeError("Event choice labels and descriptions must be strings.")
            offered_options.append({
                "option_id": offered_option_id,
                "label": label,
                "description": description,
            })
        return {
            "event_id": event_id,
            "option_id": option_id,
            "label": option.get("label", option_id),
            "offered_options": offered_options,
            "bonus_reward": bonus,
        }

    def _event_memory_event_id(self) -> str:
        mgr = self._mgr
        assert mgr is not None
        event = mgr._event_model
        event_id = getattr(event, "event_id", "") if event is not None else ""
        if not isinstance(event_id, str) or not event_id:
            return type(event).__name__ if event is not None else "NoEvent"
        return event_id

    def _step_event(self, action: int) -> float:
        layout = _LAYOUT
        mgr = self._mgr
        assert mgr is not None
        actions = mgr.get_available_actions()
        if any(a.get("action") in {"choose", "confirm_choice"} for a in actions):
            local = max(0, min(action - layout.combat_start, layout.combat_size - 1))
            if local == 0:
                mgr.take_action({"action": "confirm_choice"})
            else:
                mgr.take_action({"action": "choose", "index": local - 1})
            return 0.0

        actions = [
            a for a in actions
            if a.get("action") == "event_choice"
        ]
        if not actions:
            return 0.0
        local = max(0, min(action - layout.event_start, len(actions) - 1))
        pick_record = self._event_option_pick_record(actions, local)
        mgr.take_action(actions[local])
        if pick_record is not None:
            self._event_option_picks.append(pick_record)
            return float(pick_record["bonus_reward"])
        return 0.0

    def _step_noncombat_choice(self, action: int) -> tuple[float, float]:
        mgr = self._mgr
        assert mgr is not None
        layout = _LAYOUT
        local = max(0, min(action - layout.combat_start, layout.combat_size - 1))
        pending_choice = mgr.run_state.pending_choice
        choice_options = pending_choice.options if pending_choice is not None else []
        if local == 0:
            selected_indices = (
                set(pending_choice.selected_indices)
                if pending_choice is not None
                else set()
            )
            mgr.take_action({"action": "confirm_choice"})
        else:
            selected_index = local - 1
            mgr.take_action({"action": "choose", "index": selected_index})
            updated_choice = mgr.run_state.pending_choice
            if updated_choice is not None:
                selected_indices = set(updated_choice.selected_indices)
            elif pending_choice is not None and not pending_choice.is_multi:
                selected_indices = {selected_index}
            elif pending_choice is not None:
                selected_indices = set(pending_choice.selected_indices)
            else:
                selected_indices = set()

        if self._pending_rest_site_smith_index is None:
            return 0.0, 0.0

        record = self._rest_site_decisions[
            self._pending_rest_site_smith_index
        ]
        selected_card_ids = [
            choice_options[index].card.card_id.name
            for index in sorted(selected_indices)
            if 0 <= index < len(choice_options)
        ]
        record["selected_card_ids"] = selected_card_ids

        if pending_choice is not None and mgr.run_state.pending_choice is None:
            upgraded_cards = [
                choice_options[index].card
                for index in sorted(selected_indices)
                if 0 <= index < len(choice_options)
            ]
            upgraded_card_ids = [
                card.card_id.name for card in upgraded_cards if card.upgraded
            ]
            record["upgraded_card_ids"] = upgraded_card_ids
            record["upgraded_cards"] = [
                {
                    "card_id": card.card_id.name,
                    "instance_id": int(card.instance_id),
                    "upgraded": bool(card.upgraded),
                    "upgrade_effects": _card_upgrade_profile(
                        card.card_id
                    ).as_record(),
                    "enchantments": {
                        name: int(amount)
                        for name, amount in card.enchantments.items()
                    },
                }
                for card in upgraded_cards
            ]
            memory_bonus = 0.0
            effect_bonus = 0.0
            for card in upgraded_cards:
                if not card.upgraded:
                    continue
                card_id = card.card_id.name
                profile = _card_upgrade_profile(card.card_id)
                average_floors = self.card_upgrade_memory.get(card_id)
                bonus_multiplier = card_reward_bonus_multiplier(card_id)
                memory_card_bonus = 0.0
                if average_floors is not None:
                    floor_score = min(
                        max(
                            average_floors / self.item_memory_floor_normalizer,
                            0.0,
                        ),
                        1.0,
                    )
                    memory_card_bonus = (
                        self.item_memory_pick_reward
                        * floor_score
                        * bonus_multiplier
                    )
                base_bonus = (
                    CARD_UPGRADE_BASE_PICK_REWARD * bonus_multiplier
                )
                effect_card_bonus = (
                    CARD_UPGRADE_EFFECT_PICK_REWARD
                    * profile.value_score
                    * bonus_multiplier
                )
                card_bonus = (
                    memory_card_bonus + base_bonus + effect_card_bonus
                )
                self._card_upgrade_picks.append({
                    "floor": int(mgr.run_state.total_floor),
                    "card_id": card_id,
                    "upgrade_effects": profile.as_record(),
                    "memory_bonus_reward": float(memory_card_bonus),
                    "base_bonus_reward": float(base_bonus),
                    "upgrade_effect_bonus_reward": float(
                        effect_card_bonus
                    ),
                    "bonus_reward": float(card_bonus),
                })
                memory_bonus += memory_card_bonus
                effect_bonus += base_bonus + effect_card_bonus
            record["card_upgrade_effect_bonus_reward"] = float(effect_bonus)
            self._pending_rest_site_smith_index = None
            return float(memory_bonus), float(effect_bonus)

        return 0.0, 0.0

    def _step_treasure(self) -> None:
        mgr = self._mgr
        assert mgr is not None
        mgr.take_action({"action": "collect"})

    # ------------------------------------------------------------------
    # Shop helpers
    # ------------------------------------------------------------------

    def _get_shop_buy_actions(self) -> list[dict]:
        """Return the ordered list of buyable shop actions (excludes leave)."""
        mgr = self._mgr
        assert mgr is not None
        return [
            a for a in mgr.get_available_actions()
            if a.get("action") not in ("leave_shop",)
        ]

    def _mask_shop(self, actions: list[dict], mask: np.ndarray) -> None:
        """Populate *mask* for shop buy-actions at indices 1..N."""
        layout = _LAYOUT
        buyable = [
            a for a in actions if a.get("action") != "leave_shop"
        ]
        for i in range(min(len(buyable), layout.shop_size - 1)):
            mask[layout.shop_start + 1 + i] = 1

    # ------------------------------------------------------------------
    # Observation encoding
    # ------------------------------------------------------------------

    def _encode_item_candidates(self, mgr: RunManager) -> np.ndarray:
        candidates = np.zeros(
            (ITEM_CANDIDATE_COUNT, ITEM_CANDIDATE_FEATURES),
            dtype=np.float32,
        )
        phase = mgr.phase
        if phase not in {
            RunManager.PHASE_CARD_REWARD,
            RunManager.PHASE_BOSS_RELIC,
            RunManager.PHASE_SHOP,
            RunManager.PHASE_EVENT,
        }:
            return candidates.reshape(-1)

        actions = mgr.get_available_actions()
        metadata_start = ITEM_KIND_FEATURES + ITEM_ID_BITS

        def write_candidate(
            slot: int,
            kind: int,
            item_code: int,
            metadata: tuple[float, ...] | np.ndarray,
        ) -> None:
            row = candidates[slot]
            row[kind - 1] = 1.0
            for bit in range(ITEM_ID_BITS):
                row[ITEM_KIND_FEATURES + bit] = float(
                    (item_code >> bit) & 1
                )
            row[metadata_start:] = metadata

        def write_card_candidate(slot: int, action: Mapping[str, Any]) -> None:
            card_value = action.get("card_id")
            if isinstance(card_value, CardId):
                card_id = card_value
            elif isinstance(card_value, str):
                card_id = CardId.__members__.get(card_value)
                if card_id is None:
                    raise ValueError(
                        f"Unknown card id in item candidate: {card_value!r}."
                    )
            else:
                raise TypeError("Card item candidate is missing a card_id.")

            upgraded = action.get("upgraded", False)
            if not isinstance(upgraded, bool):
                raise TypeError("Card item candidate upgraded must be a bool.")

            metadata = np.asarray(
                _card_item_profile(card_id, upgraded), dtype=np.float32
            )
            average_floors = self.card_memory.get(card_id.name)
            if average_floors is not None:
                metadata[_ITEM_METADATA_INDEX["memory_score"]] = min(
                    max(
                        average_floors / self.item_memory_floor_normalizer,
                        0.0,
                    ),
                    1.0,
                )

            enchantments = action.get("enchantments", {})
            if not isinstance(enchantments, Mapping):
                raise TypeError("Card item candidate enchantments must be a mapping.")
            enchantment_values = tuple(enchantments.values())
            if any(
                not isinstance(value, (int, float))
                for value in enchantment_values
            ):
                raise TypeError("Card enchantment values must be numeric.")
            metadata[_ITEM_METADATA_INDEX["enchantment_count"]] = (
                _normalized_item_value(len(enchantment_values), 5.0)
            )
            metadata[_ITEM_METADATA_INDEX["enchantment_value"]] = (
                _normalized_item_value(
                    sum(abs(value) for value in enchantment_values),
                    20.0,
                )
            )
            price = action.get("price", 0)
            if not isinstance(price, (int, float)):
                raise TypeError("Item candidate price must be numeric.")
            metadata[_ITEM_METADATA_INDEX["price"]] = (
                _normalized_item_value(price, 1000.0)
            )
            write_candidate(
                slot,
                1,
                _CARD_ID_CODES[card_id],
                metadata,
            )

        def write_relic_candidate(
            slot: int,
            relic_id: RelicId,
            price: int | float = 0,
        ) -> None:
            metadata = np.asarray(
                _relic_item_profile(relic_id), dtype=np.float32
            )
            average_floors = self.relic_memory.get(relic_id.name)
            if average_floors is not None:
                metadata[_ITEM_METADATA_INDEX["memory_score"]] = min(
                    max(
                        average_floors / self.item_memory_floor_normalizer,
                        0.0,
                    ),
                    1.0,
                )
            metadata[_ITEM_METADATA_INDEX["price"]] = (
                _normalized_item_value(price, 1000.0)
            )
            write_candidate(
                slot,
                2,
                _RELIC_ID_CODES[relic_id],
                metadata,
            )

        if phase == RunManager.PHASE_CARD_REWARD:
            for action in actions:
                action_type = action.get("action")
                if action_type == "pick_card":
                    index = action.get("index")
                    if not isinstance(index, int):
                        raise TypeError("Pick-card action index must be an int.")
                    if 0 <= index < _CARD_CANDIDATE_COUNT:
                        write_card_candidate(index, action)
                elif action_type == "pick_relic_reward":
                    relic_id = _coerce_relic_id(action.get("relic_id"))
                    if relic_id is None:
                        raise ValueError(
                            "Relic reward candidate is missing a valid relic_id."
                        )
                    write_relic_candidate(
                        _SINGLE_RELIC_CANDIDATE_SLOT,
                        relic_id,
                    )

        elif phase == RunManager.PHASE_BOSS_RELIC:
            for action in actions:
                if action.get("action") != "pick_relic":
                    continue
                index = action.get("index")
                if not isinstance(index, int):
                    raise TypeError("Boss relic action index must be an int.")
                if 0 <= index < _LAYOUT.boss_relic_size:
                    relic_id = _coerce_relic_id(action.get("relic_id"))
                    if relic_id is None:
                        raise ValueError(
                            "Boss relic candidate is missing a valid relic_id."
                        )
                    write_relic_candidate(
                        _BOSS_RELIC_CANDIDATE_START + index,
                        relic_id,
                    )

        elif phase == RunManager.PHASE_SHOP:
            buyable = [
                action
                for action in actions
                if action.get("action") != "leave_shop"
            ]
            for index, action in enumerate(
                buyable[:_LAYOUT.shop_size - 1]
            ):
                action_type = action.get("action")
                slot = _SHOP_CANDIDATE_START + index
                if action_type == "buy_card":
                    write_card_candidate(slot, action)
                elif action_type == "buy_relic":
                    relic_id = _coerce_relic_id(action.get("relic_id"))
                    if relic_id is None:
                        raise ValueError(
                            "Shop relic candidate is missing a valid relic_id."
                        )
                    price = action.get("price", 0)
                    if not isinstance(price, (int, float)):
                        raise TypeError("Shop relic price must be numeric.")
                    write_relic_candidate(slot, relic_id, price)

        elif phase == RunManager.PHASE_EVENT:
            event_actions = [
                action
                for action in actions
                if action.get("action") == "event_choice"
            ]
            event = getattr(mgr, "_event_model", None)
            for index, action in enumerate(event_actions[:_LAYOUT.event_size]):
                relic_id = _event_option_relic_id(event, action)
                if relic_id is not None:
                    write_relic_candidate(
                        _EVENT_CANDIDATE_START + index,
                        relic_id,
                    )

        return candidates.reshape(-1)

    def _encode_obs(self) -> np.ndarray:
        """Encode the full run state as a flat float32 vector."""
        obs = np.zeros(RUN_OBS_SIZE, dtype=np.float32)

        mgr = self._mgr
        if mgr is None:
            return obs

        # ---- Combat observation (217 dims) ----
        combat = mgr.get_combat_state()
        if combat is not None:
            combat_obs = encode_observation(combat)
            n = min(len(combat_obs), COMBAT_OBS_SIZE)
            obs[:n] = combat_obs[:n]

        # ---- Run-level state (20 dims) ----
        self.run_state = mgr.run_state
        player = self.run_state.player
        idx = COMBAT_OBS_SIZE

        # Act / floor (3)
        obs[idx + 0] = self.run_state.current_act_index / OBS_CURRENT_ACT_SCALE
        obs[idx + 1] = self.run_state.total_floor / OBS_TOTAL_FLOOR_SCALE
        obs[idx + 2] = self.run_state.act_floor / OBS_ACT_FLOOR_SCALE

        # HP ratio, gold (2)
        obs[idx + 3] = (
            player.current_hp / max(player.max_hp, 1)
        )
        obs[idx + 4] = player.gold / OBS_GOLD_SCALE

        # Deck size, relic count (2)
        obs[idx + 5] = len(player.deck) / OBS_DECK_SIZE_SCALE
        obs[idx + 6] = len(self.run_state.relics) / OBS_RELIC_COUNT_SCALE

        # Potions (2)
        num_potions = sum(1 for p in player.potions if p is not None)
        max_slots = max(player.max_potion_slots, 1)
        obs[idx + 7] = num_potions / max_slots
        obs[idx + 8] = player.max_potion_slots / OBS_MAX_POTION_SLOTS_SCALE

        # Phase one-hot (8)
        phase_idx = _PHASE_INDEX.get(mgr.phase, 0)
        obs[idx + 9 + phase_idx] = 1.0

        # Ascension (1)
        obs[idx + 17] = self.run_state.ascension_level / OBS_ASCENSION_SCALE

        # is_elite, is_boss flags (2)
        room = mgr._current_room_type
        obs[idx + 18] = 1.0 if room == RoomType.ELITE else 0.0
        obs[idx + 19] = 1.0 if room == RoomType.BOSS else 0.0

        if mgr.phase == RunManager.PHASE_EVENT:
            event_actions = [
                action for action in mgr.get_available_actions()
                if action.get("action") == "event_choice"
            ]
            event_id = self._event_memory_event_id()
            memory_start = COMBAT_OBS_SIZE + _RUN_STATE_SIZE
            for index, event_action in enumerate(
                event_actions[:_EVENT_MEMORY_FEATURES]
            ):
                option_id = event_action.get("option_id")
                if isinstance(option_id, str):
                    average_floors = self.event_memory.get(
                        (event_id, option_id)
                    )
                    if average_floors is not None:
                        obs[memory_start + index] = min(
                            max(
                                average_floors / self.item_memory_floor_normalizer,
                                0.0,
                            ),
                            1.0,
                        )

        if mgr.phase == RunManager.PHASE_REST_SITE:
            rest_actions = [
                action for action in mgr.get_available_actions()
                if action.get("action") == "rest_option"
            ]
            memory_start = (
                COMBAT_OBS_SIZE
                + _RUN_STATE_SIZE
                + _EVENT_MEMORY_FEATURES
            )
            for index, rest_action in enumerate(
                rest_actions[:_REST_MEMORY_FEATURES]
            ):
                option_id = rest_action.get("option_id")
                if isinstance(option_id, str):
                    average_floors = self.rest_site_memory.get(option_id)
                    if average_floors is not None:
                        obs[memory_start + index] = min(
                            max(
                                average_floors / self.item_memory_floor_normalizer,
                                0.0,
                            ),
                            1.0,
                        )

        if (
            self._pending_rest_site_smith_index is not None
            and mgr.run_state.pending_choice is not None
        ):
            memory_start = _CARD_UPGRADE_MEMORY_START
            detail_start = _CARD_UPGRADE_DETAIL_START
            for index, option in enumerate(
                mgr.run_state.pending_choice.options[
                    :_CARD_UPGRADE_MEMORY_FEATURES
                ]
            ):
                card_id = option.card.card_id.name
                average_floors = self.card_upgrade_memory.get(card_id)
                if average_floors is not None:
                    obs[memory_start + index] = min(
                        max(
                            average_floors
                            / self.item_memory_floor_normalizer
                            * card_reward_bonus_multiplier(
                                option.card.card_id
                            ),
                            0.0,
                        ),
                        1.0,
                    )
                slot_start = (
                    detail_start + index * _CARD_UPGRADE_SLOT_FEATURES
                )
                card_id_value = option.card.card_id.value
                for bit in range(_CARD_UPGRADE_ID_BITS):
                    obs[slot_start + bit] = float(
                        (card_id_value >> bit) & 1
                    )
                profile = _card_upgrade_profile(option.card.card_id)
                profile_start = slot_start + _CARD_UPGRADE_ID_BITS
                obs[
                    profile_start:
                    profile_start + _CARD_UPGRADE_PROFILE_FEATURES
                ] = profile.observation_features()

        obs[ITEM_CANDIDATE_START:] = self._encode_item_candidates(mgr)
        np.clip(obs, OBS_VALUE_LOW, OBS_VALUE_HIGH, out=obs)
        return obs

    # ------------------------------------------------------------------
    # Info dict
    # ------------------------------------------------------------------

    def _build_info(self) -> dict[str, Any]:
        """Build the ``info`` dict returned by ``reset()`` and ``step()``."""
        info: dict[str, Any] = {"action_mask": self.action_masks()}
        if self._mgr is not None:
            rs = self._mgr.run_state
            info.update({
                "phase": self._mgr.phase,
                "act": rs.current_act_index,
                "floor": rs.total_floor,
                "hp": rs.player.current_hp,
                "max_hp": rs.player.max_hp,
                "gold": rs.player.gold,
                "deck_size": len(rs.player.deck),
                "relics": len(rs.relics),
                "step": self._step_count,
            })
            if self._mgr.is_over:
                info["final_deck"] = [
                    {
                        "card_id": card.card_id.name,
                        "upgraded": card.upgraded,
                        "enchantments": dict(card.enchantments),
                    }
                    for card in rs.player.deck
                ]
                info["final_relics"] = list(rs.player.relics)
                info["card_reward_picks"] = [
                    dict(pick) for pick in self._card_reward_picks
                ]
                info["card_reward_decisions"] = [
                    dict(decision)
                    for decision in self._card_reward_decisions
                ]
                info["relic_reward_picks"] = [
                    dict(pick) for pick in self._relic_reward_picks
                ]
                info["event_option_picks"] = [
                    dict(pick) for pick in self._event_option_picks
                ]
                info["rest_site_decisions"] = [
                    dict(decision)
                    for decision in self._rest_site_decisions
                ]
                info["card_upgrade_picks"] = [
                    dict(pick) for pick in self._card_upgrade_picks
                ]
        return info

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(self) -> str | None:
        if self.render_mode != "ansi" or self._mgr is None:
            return None
        s = self._mgr.summary()
        lines = [
            "=== STS2 Run ===",
            f"Phase: {s['phase']}  |  Act {s['act']}  Floor {s['floor']}",
            f"HP: {s['hp']}  Gold: {s['gold']}  Deck: {s['deck_size']}",
            f"Relics: {s['relics']}",
            f"Step: {self._step_count}",
        ]
        combat = self._mgr.get_combat_state()
        if combat is not None:
            lines.append(str(combat))
        return "\n".join(lines)

"""Run a trained policy in the full-run environment with readable output."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from scripts.train_full_run import MAX_EPISODE_STEPS
from sts2_env.core.constants import ACTION_END_TURN
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    is_potion_action,
)
from sts2_env.gym_env.run_env import STS2RunEnv, _LAYOUT
from sts2_env.run.run_manager import RunManager


_REPO_ROOT = Path(__file__).resolve().parents[1]
_REWARD_CONFIG_KEYS = (
    "reward_shaping",
    "floor_progression_reward",
    "act_completion_reward",
    "gamma",
    "combat_potential_weight",
    "item_memory_floor_normalizer",
    "item_memory_pick_reward",
)


def _read_reward_config(output_dir: Path) -> dict[str, bool | float]:
    evaluations_path = output_dir / "eval_logs" / "evaluations.npz"
    if not evaluations_path.is_file():
        raise FileNotFoundError(
            f"Training evaluation archive not found: {evaluations_path}"
        )

    with np.load(evaluations_path) as evaluations:
        missing_keys = [
            key for key in _REWARD_CONFIG_KEYS if key not in evaluations.files
        ]
        if missing_keys:
            raise ValueError(
                f"Training evaluation archive {evaluations_path} is missing "
                f"reward settings: {', '.join(missing_keys)}."
            )
        return {
            "reward_shaping": bool(evaluations["reward_shaping"].item()),
            **{
                key: float(evaluations[key].item())
                for key in _REWARD_CONFIG_KEYS
                if key != "reward_shaping"
            },
        }


def _neow_action_label(env: Any, action: int, info: dict[str, Any]) -> str | None:
    manager = env.unwrapped._mgr
    event = getattr(manager, "_event_model", None)
    if info.get("phase") != "EVENT" or getattr(event, "event_id", None) != "Neow":
        return None
    options = manager.get_available_actions()
    index = action - _LAYOUT.event_start
    if 0 <= index < len(options):
        return f"Neow relic choice: {options[index]['label']}"
    return None


def _describe_action(env: Any, action: int, info: dict[str, Any]) -> str:
    phase = info.get("phase")
    if phase != RunManager.PHASE_COMBAT:
        manager = env.unwrapped._mgr
        choices = manager.get_available_actions()
        if phase == RunManager.PHASE_MAP_CHOICE:
            choice = choices[action - _LAYOUT.map_start]
            return f"Go to {choice['point_type']} at {choice['coord']}"
        if phase == RunManager.PHASE_BOSS_RELIC:
            choice = choices[action - _LAYOUT.boss_relic_start]
            return f"Choose boss relic: {choice['relic_id']}"
        if phase == RunManager.PHASE_TREASURE:
            choice = choices[0]
            return f"Collect treasure: {choice.get('relic_id', 'reward')}"
        return f"{phase}: action {action}; options={choices}"

    manager = env.unwrapped._mgr
    combat = manager.get_combat_state() if manager is not None else None
    if combat is None:
        return f"Combat action {action}"
    if combat.pending_choice is not None:
        if action == ACTION_END_TURN:
            return "Confirm choice"
        return f"Choose option {action - 1}"
    if action == ACTION_END_TURN:
        return "End turn"
    if is_potion_action(action):
        slot, target = action_to_potion_and_target(action)
        suffix = f" on target {target}" if target is not None else ""
        return f"Use potion in slot {slot}{suffix}"

    hand_index, target_index = action_to_card_and_target(action)
    if hand_index is None or hand_index >= len(combat.hand):
        return f"Combat action {action}"
    card = combat.hand[hand_index]
    target = (
        f" on {combat.enemies[target_index]}"
        if target_index is not None and target_index < len(combat.enemies)
        else ""
    )
    return f"Play {card}{target}"


def _show_state(env: Any, info: dict[str, Any]) -> None:
    manager = env.unwrapped._mgr
    combat = manager.get_combat_state() if manager is not None else None
    if info.get("phase") == RunManager.PHASE_COMBAT and combat is not None:
        player = combat.primary_player
        hp, max_hp = player.current_hp, player.max_hp
    else:
        hp, max_hp = info.get("hp"), info.get("max_hp")

    print(
        f"\n{info.get('phase')} | Act {info.get('act')} Floor {info.get('floor')} "
        f"| HP {hp}/{max_hp} | Gold {info.get('gold')}"
    )
    if combat is not None:
        print(
            f"Round {combat.round_number} | Energy {combat.energy} "
            f"| Block {combat.primary_player.block}"
        )
        print("Hand:", ", ".join(str(card) for card in combat.hand) or "(empty)")
        print("Enemies:")
        for index, enemy in enumerate(combat.enemies):
            print(f"  [{index}] {enemy}")


def simulate_full_run(
    model: Any,
    output_dir: Path,
    act_count: int,
    seed: int = 0,
    deterministic: bool = True,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Run one policy episode; optionally stop after a bounded number of actions."""
    if max_actions is not None and (
        isinstance(max_actions, bool)
        or not isinstance(max_actions, int)
        or max_actions < 1
    ):
        raise ValueError("max_actions must be a positive integer or None.")

    output_dir = Path(output_dir).resolve()
    reward_config = _read_reward_config(output_dir)
    original_cwd = Path.cwd()
    env = None
    try:
        os.chdir(_REPO_ROOT)
        env = STS2RunEnv(
            act_count=act_count,
            max_steps=MAX_EPISODE_STEPS,
            **reward_config,
        )
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Model observation shape {model.observation_space.shape} does not "
                f"match full-run environment {env.observation_space.shape}."
            )
        if model.action_space.n != env.action_space.n:
            raise ValueError(
                f"Model action count {model.action_space.n} does not match "
                f"full-run environment {env.action_space.n}."
            )

        print(f"Running full-run model from {output_dir}")
        print(f"Seed: {seed}; deterministic: {deterministic}")
        print(f"Reward shaping: {reward_config['reward_shaping']}")
        obs, info = env.reset(seed=seed)
        done = False
        action_count = 0
        while not done and (max_actions is None or action_count < max_actions):
            action, _ = model.predict(
                obs,
                action_masks=env.action_masks(),
                deterministic=deterministic,
            )
            action = int(action)
            label = _neow_action_label(env, action, info)
            if label is None:
                label = _describe_action(env, action, info)
            print("Policy chose:", label)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            print(
                f"\n{action_count}, {info['phase']}: action {action}, "
                f"reward={reward}"
            )
            _show_state(env, info)
            action_count += 1

        if done:
            print("Simulation finished.")
        else:
            print(f"Simulation paused after {action_count} actions.")
        return info
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            os.chdir(original_cwd)

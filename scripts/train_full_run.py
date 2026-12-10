"""Train a MaskablePPO agent on the STS2 full-run environment.

Usage:
    pip install "sts2-rl-agent[train]"
    python scripts/train_full_run.py

Requires: stable-baselines3, sb3-contrib, torch
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MAX_EPISODE_STEPS = 4_000


def _resolve_reward_scales(
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
) -> tuple[float, float]:
    if floor_progression_reward is None or act_completion_reward is None:
        from sts2_env.gym_env.run_env import (
            ACT_COMPLETION_REWARD,
            FLOOR_PROGRESSION_REWARD,
        )

        if floor_progression_reward is None:
            floor_progression_reward = FLOOR_PROGRESSION_REWARD
        if act_completion_reward is None:
            act_completion_reward = ACT_COMPLETION_REWARD
    return floor_progression_reward, act_completion_reward


def _resolve_item_memory_parameters(
    item_memory_floor_normalizer: float | None = None,
    item_memory_pick_reward: float | None = None,
) -> tuple[float, float]:
    if item_memory_floor_normalizer is None or item_memory_pick_reward is None:
        from sts2_env.gym_env.run_env import (
            ITEM_MEMORY_FLOOR_NORMALIZER,
            ITEM_MEMORY_PICK_REWARD,
        )

        if item_memory_floor_normalizer is None:
            item_memory_floor_normalizer = ITEM_MEMORY_FLOOR_NORMALIZER
        if item_memory_pick_reward is None:
            item_memory_pick_reward = ITEM_MEMORY_PICK_REWARD

    if (
        not np.isfinite(item_memory_floor_normalizer)
        or item_memory_floor_normalizer <= 0.0
    ):
        raise ValueError("item_memory_floor_normalizer must be finite and positive.")
    if not np.isfinite(item_memory_pick_reward) or item_memory_pick_reward < 0.0:
        raise ValueError("item_memory_pick_reward must be finite and non-negative.")
    return float(item_memory_floor_normalizer), float(item_memory_pick_reward)


def make_env(
    seed: int = 0,
    act_count: int = 1,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
    gamma: float = 0.995,
    combat_potential_weight: float = 0.1,
    item_memory_floor_normalizer: float | None = None,
    item_memory_pick_reward: float | None = None,
):
    """Create a single STS2RunEnv wrapped with ActionMasker."""
    from sts2_env.gym_env.run_env import STS2RunEnv

    item_memory_floor_normalizer, item_memory_pick_reward = (
        _resolve_item_memory_parameters(
            item_memory_floor_normalizer,
            item_memory_pick_reward,
        )
    )

    def _init():
        env = STS2RunEnv(
            act_count=act_count,
            reward_shaping=reward_shaping,
            floor_progression_reward=floor_progression_reward,
            act_completion_reward=act_completion_reward,
            gamma=gamma,
            combat_potential_weight=combat_potential_weight,
            item_memory_floor_normalizer=item_memory_floor_normalizer,
            item_memory_pick_reward=item_memory_pick_reward,
            max_steps=MAX_EPISODE_STEPS,
        )
        env.reset(seed=seed)
        return env

    return _init


def make_masked_env(
    seed: int,
    act_count: int = 1,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
    gamma: float = 0.995,
    combat_potential_weight: float = 0.1,
    item_memory_floor_normalizer: float | None = None,
    item_memory_pick_reward: float | None = None,
):
    """Create a masked env factory for vectorised envs."""
    try:
        from sb3_contrib.common.wrappers import ActionMasker
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    from sts2_env.gym_env.run_env import STS2RunEnv

    item_memory_floor_normalizer, item_memory_pick_reward = (
        _resolve_item_memory_parameters(
            item_memory_floor_normalizer,
            item_memory_pick_reward,
        )
    )

    def mask_fn(env):
        return env.action_masks()

    def _init():
        env = STS2RunEnv(
            act_count=act_count,
            reward_shaping=reward_shaping,
            floor_progression_reward=floor_progression_reward,
            act_completion_reward=act_completion_reward,
            gamma=gamma,
            combat_potential_weight=combat_potential_weight,
            item_memory_floor_normalizer=item_memory_floor_normalizer,
            item_memory_pick_reward=item_memory_pick_reward,
            max_steps=MAX_EPISODE_STEPS,
        )
        env = ActionMasker(env, mask_fn)
        return env

    return _init


def _make_floor_eval_callback(
    eval_callback_class: Any,
    eval_env: Any,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
    gamma: float = 0.995,
    combat_potential_weight: float = 0.1,
    item_memory_floor_normalizer: float | None = None,
    item_memory_pick_reward: float | None = None,
    **callback_kwargs: Any,
) -> Any:
    floor_reward, act_reward = _resolve_reward_scales(
        floor_progression_reward,
        act_completion_reward,
    )
    item_memory_floor_normalizer, item_memory_pick_reward = (
        _resolve_item_memory_parameters(
            item_memory_floor_normalizer,
            item_memory_pick_reward,
        )
    )

    class FloorEvalCallback(eval_callback_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.reward_shaping = reward_shaping
            self.floor_progression_reward = floor_reward
            self.act_completion_reward = act_reward
            self.gamma = gamma
            self.combat_potential_weight = combat_potential_weight
            self.item_memory_floor_normalizer = item_memory_floor_normalizer
            self.item_memory_pick_reward = item_memory_pick_reward
            self.evaluations_floors: list[list[int]] = []
            self._current_evaluation_floors: list[int] = []
            self.evaluations_acts: list[list[int]] = []
            self._current_evaluation_acts: list[int] = []
            self._card_floor_totals: dict[str, tuple[int, int]] = {}
            self._card_upgrade_floor_totals: dict[str, tuple[int, int]] = {}
            self._relic_floor_totals: dict[str, tuple[int, int]] = {}
            self._event_floor_totals: dict[tuple[str, str], tuple[int, int]] = {}
            self._rest_site_floor_totals: dict[str, tuple[int, int]] = {}
            self.card_memory: dict[str, float] = {}
            self.card_upgrade_memory: dict[str, float] = {}
            self.relic_memory: dict[str, float] = {}
            self.event_memory: dict[tuple[str, str], float] = {}
            self.rest_site_memory: dict[str, float] = {}
            self.training_item_reward_episodes: list[dict[str, Any]] = []
            super().__init__(*args, **kwargs)

        def _update_item_memory(self) -> None:
            local_values = getattr(self, "locals", {})
            infos = local_values.get("infos")
            dones = local_values.get("dones")
            if infos is None or dones is None:
                return

            updated = False
            for worker_index, (done, info) in enumerate(zip(dones, infos)):
                if not done:
                    continue
                if (
                    "final_deck" not in info
                    or "final_relics" not in info
                    or "floor" not in info
                    or "max_hp" not in info
                ):
                    raise RuntimeError(
                        "A completed training episode was missing its final "
                        "deck, relics, max HP, or floor count."
                    )
                card_picks = info.get("card_reward_picks")
                card_decisions = info.get("card_reward_decisions")
                card_upgrade_picks = info.get("card_upgrade_picks")
                relic_picks = info.get("relic_reward_picks")
                event_picks = info.get("event_option_picks")
                rest_site_decisions = info.get("rest_site_decisions")
                reward_components = info.get("episode_reward_components")
                if (
                    not isinstance(card_picks, list)
                    or not isinstance(card_decisions, list)
                    or not isinstance(card_upgrade_picks, list)
                    or not isinstance(relic_picks, list)
                    or not isinstance(event_picks, list)
                    or not isinstance(rest_site_decisions, list)
                    or not isinstance(reward_components, dict)
                    or "is_success" not in info
                ):
                    raise RuntimeError(
                        "A completed training episode was missing its reward "
                        "picks, card-offer decisions, component totals, or outcome."
                    )

                floor = int(info["floor"])
                self.training_item_reward_episodes.append({
                    "episode": len(self.training_item_reward_episodes) + 1,
                    "worker": worker_index,
                    "floors_reached": floor,
                    "is_success": bool(info["is_success"]),
                    "final_deck": info["final_deck"],
                    "final_relics": info["final_relics"],
                    "max_hp": int(info["max_hp"]),
                    "card_picks": card_picks,
                    "card_reward_decisions": card_decisions,
                    "card_upgrade_picks": card_upgrade_picks,
                    "relic_picks": relic_picks,
                    "event_picks": event_picks,
                    "rest_site_decisions": rest_site_decisions,
                    "reward_components": reward_components,
                })
                card_ids = {card["card_id"] for card in info["final_deck"]}
                for card_id in card_ids:
                    if not isinstance(card_id, str):
                        raise TypeError("Final deck card IDs must be strings.")
                    count, total_floors = self._card_floor_totals.get(
                        card_id, (0, 0)
                    )
                    self._card_floor_totals[card_id] = (
                        count + 1,
                        total_floors + floor,
                    )
                upgraded_card_ids = {
                    pick["card_id"] for pick in card_upgrade_picks
                }
                for card_id in upgraded_card_ids:
                    if not isinstance(card_id, str) or not card_id:
                        raise TypeError(
                            "Card upgrade picks must have non-empty card IDs."
                        )
                    count, total_floors = (
                        self._card_upgrade_floor_totals.get(card_id, (0, 0))
                    )
                    self._card_upgrade_floor_totals[card_id] = (
                        count + 1,
                        total_floors + floor,
                    )
                relic_ids = set(info["final_relics"])
                for relic_id in relic_ids:
                    if not isinstance(relic_id, str):
                        raise TypeError("Final relic IDs must be strings.")
                    count, total_floors = self._relic_floor_totals.get(
                        relic_id, (0, 0)
                    )
                    self._relic_floor_totals[relic_id] = (
                        count + 1,
                        total_floors + floor,
                    )
                event_options = {
                    (pick["event_id"], pick["option_id"])
                    for pick in event_picks
                }
                for event_option in event_options:
                    if not all(
                        isinstance(value, str) and value
                        for value in event_option
                    ):
                        raise TypeError(
                            "Event picks must have non-empty event and option IDs."
                        )
                    count, total_floors = self._event_floor_totals.get(
                        event_option, (0, 0)
                    )
                    self._event_floor_totals[event_option] = (
                        count + 1,
                        total_floors + floor,
                    )
                rest_site_options = {
                    decision["option_id"]
                    for decision in rest_site_decisions
                }
                for option_id in rest_site_options:
                    if not isinstance(option_id, str) or not option_id:
                        raise TypeError(
                            "Rest-site decisions must have non-empty option IDs."
                        )
                    count, total_floors = self._rest_site_floor_totals.get(
                        option_id, (0, 0)
                    )
                    self._rest_site_floor_totals[option_id] = (
                        count + 1,
                        total_floors + floor,
                    )
                updated = True

            if not updated:
                return

            self.card_memory = {
                card_id: total_floors / count
                for card_id, (count, total_floors)
                in self._card_floor_totals.items()
            }
            self.card_upgrade_memory = {
                card_id: total_floors / count
                for card_id, (count, total_floors)
                in self._card_upgrade_floor_totals.items()
            }
            self.relic_memory = {
                relic_id: total_floors / count
                for relic_id, (count, total_floors)
                in self._relic_floor_totals.items()
            }
            self.event_memory = {
                event_option: total_floors / count
                for event_option, (count, total_floors)
                in self._event_floor_totals.items()
            }
            self.rest_site_memory = {
                option_id: total_floors / count
                for option_id, (count, total_floors)
                in self._rest_site_floor_totals.items()
            }
            for vector_env in (
                getattr(self, "training_env", None),
                getattr(self, "eval_env", None),
            ):
                if vector_env is not None:
                    vector_env.env_method("set_card_memory", self.card_memory)
                    vector_env.env_method(
                        "set_card_upgrade_memory", self.card_upgrade_memory
                    )
                    vector_env.env_method("set_relic_memory", self.relic_memory)
                    vector_env.env_method("set_event_memory", self.event_memory)
                    vector_env.env_method(
                        "set_rest_site_memory", self.rest_site_memory
                    )

        def save_item_reward_history(self, output_path: Path) -> None:
            from sts2_env.gym_env.run_env import (
                card_reward_bonus_multiplier,
            )

            def format_item_memory(
                item_totals: dict[str, tuple[int, int]],
                item_key: str,
            ) -> list[dict[str, Any]]:
                result = []
                for item_id, (count, total_floors) in sorted(item_totals.items()):
                    average_floors = total_floors / count
                    floor_score = min(
                        max(
                            average_floors / self.item_memory_floor_normalizer,
                            0.0,
                        ),
                        1.0,
                    )
                    result.append({
                        item_key: item_id,
                        "runs_in_final_inventory": count,
                        "average_floors": average_floors,
                        "final_pick_bonus": (
                            self.item_memory_pick_reward
                            * floor_score
                            * (
                                card_reward_bonus_multiplier(item_id)
                                if item_key == "card_id"
                                else 1.0
                            )
                        ),
                    })
                return result

            final_event_memory = []
            for (event_id, option_id), (count, total_floors) in sorted(
                self._event_floor_totals.items()
            ):
                average_floors = total_floors / count
                floor_score = min(
                    max(
                        average_floors / self.item_memory_floor_normalizer,
                        0.0,
                    ),
                    1.0,
                )
                final_event_memory.append({
                    "event_id": event_id,
                    "option_id": option_id,
                    "runs_with_option": count,
                    "average_floors": average_floors,
                    "final_pick_bonus": self.item_memory_pick_reward * floor_score,
                })

            final_rest_site_memory = []
            for option_id, (count, total_floors) in sorted(
                self._rest_site_floor_totals.items()
            ):
                average_floors = total_floors / count
                floor_score = min(
                    max(
                        average_floors / self.item_memory_floor_normalizer,
                        0.0,
                    ),
                    1.0,
                )
                final_rest_site_memory.append({
                    "option_id": option_id,
                    "runs_with_option": count,
                    "average_floors": average_floors,
                    "final_pick_bonus": self.item_memory_pick_reward * floor_score,
                })

            final_card_upgrade_memory = []
            for card_id, (count, total_floors) in sorted(
                self._card_upgrade_floor_totals.items()
            ):
                average_floors = total_floors / count
                floor_score = min(
                    max(
                        average_floors / self.item_memory_floor_normalizer,
                        0.0,
                    ),
                    1.0,
                )
                final_card_upgrade_memory.append({
                    "card_id": card_id,
                    "runs_upgraded": count,
                    "average_floors": average_floors,
                    "final_upgrade_bonus": (
                        self.item_memory_pick_reward
                        * floor_score
                        * card_reward_bonus_multiplier(card_id)
                    ),
                })

            report = {
                "item_memory_floor_normalizer": self.item_memory_floor_normalizer,
                "item_memory_pick_reward": self.item_memory_pick_reward,
                "training_episodes": self.training_item_reward_episodes,
                "final_card_memory": format_item_memory(
                    self._card_floor_totals, "card_id"
                ),
                "final_card_upgrade_memory": final_card_upgrade_memory,
                "final_relic_memory": format_item_memory(
                    self._relic_floor_totals, "relic_id"
                ),
                "final_event_memory": final_event_memory,
                "final_rest_site_memory": final_rest_site_memory,
            }
            temporary_path = output_path.with_name(f".{output_path.name}.tmp")
            temporary_path.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            temporary_path.replace(output_path)

        def _log_success_callback(
            self, locals_: dict[str, Any], globals_: dict[str, Any]
        ) -> None:
            super()._log_success_callback(locals_, globals_)
            if locals_["done"]:
                info = locals_["info"]
                self._current_evaluation_floors.append(int(info["floor"]))
                self._current_evaluation_acts.append(int(info["act"]))

        def _on_step(self) -> bool:
            is_evaluation_step = (
                self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
            )
            if is_evaluation_step:
                self._current_evaluation_floors = []
                self._current_evaluation_acts = []

            self._update_item_memory()
            continue_training = super()._on_step()
            if is_evaluation_step and self.log_path is not None:
                if len(self._current_evaluation_floors) != self.n_eval_episodes:
                    raise RuntimeError(
                        "Floor metrics did not match the number of evaluation episodes."
                    )
                if len(self._current_evaluation_acts) != self.n_eval_episodes:
                    raise RuntimeError(
                        "Act metrics did not match the number of evaluation episodes."
                    )
                self.evaluations_floors.append(
                    self._current_evaluation_floors.copy()
                )
                self.evaluations_acts.append(self._current_evaluation_acts.copy())
                save_kwargs: dict[str, Any] = {}
                if self.evaluations_successes:
                    save_kwargs["successes"] = self.evaluations_successes
                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    floors_reached=self.evaluations_floors,
                    act_indices_reached=self.evaluations_acts,
                    reward_shaping=self.reward_shaping,
                    floor_progression_reward=self.floor_progression_reward,
                    act_completion_reward=self.act_completion_reward,
                    gamma=self.gamma,
                    combat_potential_weight=self.combat_potential_weight,
                    item_memory_floor_normalizer=(
                        self.item_memory_floor_normalizer
                    ),
                    item_memory_pick_reward=self.item_memory_pick_reward,
                    **save_kwargs,
                )
            return continue_training

    return FloorEvalCallback(eval_env, **callback_kwargs)


def train(args):
    try:
        from sb3_contrib import MaskablePPO
        from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    if __package__:
        from .shared_weight_encoder import STS2RunItemExtractor
    else:
        project_root = str(Path(__file__).resolve().parent.parent)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from scripts.shared_weight_encoder import STS2RunItemExtractor

    print(f"Training MaskablePPO on STS2 Full Run")
    print(f"  act_count:       {args.act_count}")
    print(f"  n_envs:          {args.n_envs}")
    print(f"  total_timesteps: {args.total_timesteps}")
    print(f"  learning_rate:   {args.lr}")
    print(f"  batch_size:      {args.batch_size}")
    print(f"  n_steps:         {args.n_steps}")
    print(f"  n_epochs:        {args.n_epochs}")
    print(f"  gamma:           {args.gamma}")
    print(f"  gae_lambda:      {args.gae_lambda}")
    print(f"  clip_range:      {args.clip_range}")
    print(f"  ent_coef:        {args.ent_coef}")
    print(f"  vf_coef:         {args.vf_coef}")
    print(f"  max_grad_norm:   {args.max_grad_norm}")
    print(f"  target_kl:       {args.target_kl}")
    print(f"  policy layers:   {args.policy_hidden_layers}")
    print(
        "  candidate dims:  "
        f"global={args.global_embed_dim}, item={args.item_embed_dim}"
    )
    print(f"  reward_shaping:  {args.reward_shaping}")
    floor_reward, act_reward = _resolve_reward_scales(
        args.floor_progression_reward,
        args.act_completion_reward,
    )
    item_memory_floor_normalizer, item_memory_pick_reward = (
        _resolve_item_memory_parameters(
            getattr(args, "item_memory_floor_normalizer", None),
            getattr(args, "item_memory_pick_reward", None),
        )
    )
    if args.reward_shaping:
        print(f"  floor reward:    {floor_reward}")
        print(f"  act reward:      {act_reward}")
        print(f"  combat potential: {args.combat_potential_weight}")
    print(f"  item memory floor normalizer: {item_memory_floor_normalizer}")
    print(f"  item memory pick reward:     {item_memory_pick_reward}")
    print(f"  output_dir:      {args.output_dir}")
    print()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_staging_dir = output_dir / "_best_model_staging"

    # Create vectorised environments
    if args.n_envs > 1:
        train_env = SubprocVecEnv([
            make_masked_env(
                i,
                args.act_count,
                args.reward_shaping,
                floor_reward,
                act_reward,
                gamma=args.gamma,
                combat_potential_weight=args.combat_potential_weight,
                item_memory_floor_normalizer=item_memory_floor_normalizer,
                item_memory_pick_reward=item_memory_pick_reward,
            )
            for i in range(args.n_envs)
        ])
    else:
        train_env = DummyVecEnv([
            make_masked_env(
                0,
                args.act_count,
                args.reward_shaping,
                floor_reward,
                act_reward,
                gamma=args.gamma,
                combat_potential_weight=args.combat_potential_weight,
                item_memory_floor_normalizer=item_memory_floor_normalizer,
                item_memory_pick_reward=item_memory_pick_reward,
            )
        ])

    # Eval env (always single)
    eval_env = DummyVecEnv([
        make_masked_env(
            9999,
            args.act_count,
            args.reward_shaping,
            floor_reward,
            act_reward,
            gamma=args.gamma,
            combat_potential_weight=args.combat_potential_weight,
            item_memory_floor_normalizer=item_memory_floor_normalizer,
            item_memory_pick_reward=item_memory_pick_reward,
        )
    ])

    # Create or resume model
    if args.resume_from:
        resume_path = Path(args.resume_from)
        if not resume_path.is_file():
            print(f"Resume checkpoint not found: {resume_path}")
            sys.exit(1)
        print(f"  resuming from:  {resume_path}")
        model = MaskablePPO.load(
            str(resume_path),
            env=train_env,
            tensorboard_log=str(output_dir / "tb_logs"),
        )
    else:
        model = MaskablePPO(
            "MlpPolicy",
            train_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            target_kl=args.target_kl,
            verbose=1,
            tensorboard_log=str(output_dir / "tb_logs"),
            policy_kwargs=dict(
                net_arch=dict(
                    pi=args.policy_hidden_layers,
                    vf=args.policy_hidden_layers,
                ),
                features_extractor_class=STS2RunItemExtractor,
                features_extractor_kwargs=dict(
                    global_embed_dim=args.global_embed_dim,
                    item_embed_dim=args.item_embed_dim,
                ),
            ),
        )

    # Eval callback
    eval_callback = _make_floor_eval_callback(
        MaskableEvalCallback,
        eval_env,
        reward_shaping=args.reward_shaping,
        floor_progression_reward=floor_reward,
        act_completion_reward=act_reward,
        gamma=args.gamma,
        combat_potential_weight=args.combat_potential_weight,
        item_memory_floor_normalizer=item_memory_floor_normalizer,
        item_memory_pick_reward=item_memory_pick_reward,
        best_model_save_path=str(best_model_staging_dir),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        use_masking=True,
    )

    # Train
    start = time.perf_counter()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=eval_callback,
        progress_bar=not args.no_progress_bar,
        reset_num_timesteps=not bool(args.resume_from),
    )
    elapsed = time.perf_counter() - start
    reward_history_path = output_dir / "training_card_rewards.json"
    eval_callback.save_item_reward_history(reward_history_path)
    print(f"Training item rewards saved to: {reward_history_path}")

    # Save final model
    final_path = output_dir / "final_model"
    model.save(str(final_path))
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final model saved to: {final_path}.zip")

    best_model_staging_path = best_model_staging_dir / "best_model.zip"
    best_model_dir = output_dir / "best_model"
    best_model_path = best_model_dir / "best_model.zip"
    if best_model_staging_path.is_file():
        best_model_dir.mkdir(exist_ok=True)
        best_model_staging_path.replace(best_model_path)
        print(f"Best model saved to: {best_model_path}")
    else:
        print("No best model checkpoint was saved during training.")

    # Quick evaluation
    print(f"\n--- Final Evaluation (reward shaping: {args.reward_shaping}) ---")
    evaluate(
        model,
        act_count=args.act_count,
        n_episodes=args.final_eval_episodes,
        reward_shaping=args.reward_shaping,
        floor_progression_reward=floor_reward,
        act_completion_reward=act_reward,
        output_path=output_dir / "final_evaluation.json",
        card_memory=eval_callback.card_memory,
        relic_memory=eval_callback.relic_memory,
        event_memory=eval_callback.event_memory,
        rest_site_memory=eval_callback.rest_site_memory,
        card_upgrade_memory=eval_callback.card_upgrade_memory,
        gamma=args.gamma,
        combat_potential_weight=args.combat_potential_weight,
        item_memory_floor_normalizer=item_memory_floor_normalizer,
        item_memory_pick_reward=item_memory_pick_reward,
    )

    train_env.close()
    eval_env.close()


def evaluate(
    model,
    act_count: int = 1,
    n_episodes: int = 100,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
    output_path: Path | None = None,
    card_memory: dict[str, float] | None = None,
    card_upgrade_memory: dict[str, float] | None = None,
    relic_memory: dict[str, float] | None = None,
    event_memory: dict[tuple[str, str], float] | None = None,
    rest_site_memory: dict[str, float] | None = None,
    gamma: float = 0.995,
    combat_potential_weight: float = 0.1,
    item_memory_floor_normalizer: float | None = None,
    item_memory_pick_reward: float | None = None,
) -> dict[str, Any]:
    """Evaluate a trained model on the full-run environment."""
    if n_episodes < 1:
        raise ValueError("n_episodes must be at least 1.")

    from sb3_contrib.common.wrappers import ActionMasker
    from sts2_env.gym_env.run_env import STS2RunEnv

    floor_reward, act_reward = _resolve_reward_scales(
        floor_progression_reward,
        act_completion_reward,
    )
    item_memory_floor_normalizer, item_memory_pick_reward = (
        _resolve_item_memory_parameters(
            item_memory_floor_normalizer,
            item_memory_pick_reward,
        )
    )

    def mask_fn(env):
        return env.action_masks()

    env = ActionMasker(
        STS2RunEnv(
            act_count=act_count,
            reward_shaping=reward_shaping,
            floor_progression_reward=floor_reward,
            act_completion_reward=act_reward,
            gamma=gamma,
            combat_potential_weight=combat_potential_weight,
            item_memory_floor_normalizer=item_memory_floor_normalizer,
            item_memory_pick_reward=item_memory_pick_reward,
            max_steps=MAX_EPISODE_STEPS,
            card_memory=card_memory,
            card_upgrade_memory=card_upgrade_memory,
            relic_memory=relic_memory,
            event_memory=event_memory,
            rest_site_memory=rest_site_memory,
        ),
        mask_fn,
    )

    wins = 0
    total_rewards = []
    floors_reached = []
    act_indices_reached = []
    episode_lengths = []
    episode_decks = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep + 10000)
        done = False
        ep_reward = 0.0
        steps = 0
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += reward
            steps += 1
            done = terminated or truncated
            if terminated:
                wins += int(info["is_success"])
        episode_decks.append({
            "episode": ep + 1,
            "cards": info["final_deck"],
            "relics": info["final_relics"],
            "event_picks": info["event_option_picks"],
            "rest_site_decisions": info["rest_site_decisions"],
            "max_hp": int(info["max_hp"]),
        })
        total_rewards.append(ep_reward)
        episode_lengths.append(steps)
        # Access the unwrapped env's run_state for stats
        unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
        run_state = getattr(unwrapped, "run_state", None)
        if run_state is not None:
            floors_reached.append(run_state.total_floor)
            act_indices_reached.append(run_state.current_act_index)
        else:
            floors_reached.append(0)
            act_indices_reached.append(0)

    win_rate = wins / n_episodes
    act_2_reach_rate = (
        sum(act_index >= 1 for act_index in act_indices_reached) / n_episodes
        if act_count >= 2 else None
    )
    act_3_reach_rate = (
        sum(act_index >= 2 for act_index in act_indices_reached) / n_episodes
        if act_count >= 3 else None
    )
    metrics: dict[str, Any] = {
        "episodes": n_episodes,
        "reward_shaping": reward_shaping,
        "floor_progression_reward": floor_reward if reward_shaping else None,
        "act_completion_reward": act_reward if reward_shaping else None,
        "gamma": gamma,
        "combat_potential_weight": (
            combat_potential_weight if reward_shaping else None
        ),
        "item_memory_floor_normalizer": item_memory_floor_normalizer,
        "item_memory_pick_reward": item_memory_pick_reward,
        "win_rate": win_rate,
        "act_2_reach_rate": act_2_reach_rate,
        "act_3_reach_rate": act_3_reach_rate,
        "mean_reward": float(np.mean(total_rewards)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "mean_floors": float(np.mean(floors_reached)),
        "max_floors": max(floors_reached),
        "episode_decks": episode_decks,
    }

    print(f"Episodes:         {n_episodes}")
    print(f"Reward shaping:   {reward_shaping}")
    print(f"Win rate:         {win_rate:.1%}")
    if act_2_reach_rate is not None:
        print(f"Reached Act 2:    {act_2_reach_rate:.1%}")
    if act_3_reach_rate is not None:
        print(f"Reached Act 3:    {act_3_reach_rate:.1%}")
    print(f"Avg reward:       {metrics['mean_reward']:.3f}")
    print(f"Avg ep length:    {metrics['mean_episode_length']:.1f}")
    print(f"Avg floors:       {metrics['mean_floors']:.1f}")
    print(f"Max floors:       {metrics['max_floors']}")

    if output_path is not None:
        temporary_path = output_path.with_name(f".{output_path.name}.tmp")
        temporary_path.write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        temporary_path.replace(output_path)
        print(f"Final evaluation saved to: {output_path}")

    return metrics


def random_baseline(
    act_count: int = 1,
    n_episodes: int = 100,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
    gamma: float = 0.995,
    combat_potential_weight: float = 0.1,
    item_memory_floor_normalizer: float | None = None,
    item_memory_pick_reward: float | None = None,
):
    """Run a random-action baseline for comparison."""
    from sts2_env.gym_env.run_env import STS2RunEnv

    floor_reward, act_reward = _resolve_reward_scales(
        floor_progression_reward,
        act_completion_reward,
    )
    item_memory_floor_normalizer, item_memory_pick_reward = (
        _resolve_item_memory_parameters(
            item_memory_floor_normalizer,
            item_memory_pick_reward,
        )
    )

    env = STS2RunEnv(
        act_count=act_count,
        reward_shaping=reward_shaping,
        floor_progression_reward=floor_reward,
        act_completion_reward=act_reward,
        gamma=gamma,
        combat_potential_weight=combat_potential_weight,
        item_memory_floor_normalizer=item_memory_floor_normalizer,
        item_memory_pick_reward=item_memory_pick_reward,
        max_steps=MAX_EPISODE_STEPS,
    )
    rng = np.random.RandomState(42)

    wins = 0
    total_rewards = []
    floors_reached = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        done = False
        ep_reward = 0.0
        while not done:
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            if terminated:
                wins += int(info["is_success"])
        total_rewards.append(ep_reward)
        floors_reached.append(env.run_state.total_floor if env.run_state else 0)

    print(f"=== Random Baseline ===")
    print(f"Episodes:         {n_episodes}")
    print(f"Reward shaping:   {reward_shaping}")
    print(f"Win rate:         {wins / n_episodes:.1%}")
    print(f"Avg reward:       {np.mean(total_rewards):.3f}")
    print(f"Avg floors:       {np.mean(floors_reached):.1f}")
    print(f"Max floors:       {max(floors_reached)}")


def main():
    parser = argparse.ArgumentParser(
        description="Train MaskablePPO on STS2 full run"
    )
    parser.add_argument(
        "--total-timesteps", type=int, default=1_000_000,
        help="Total training timesteps (default: 1000000)",
    )
    parser.add_argument(
        "--n-envs", type=int, default=4,
        help="Number of parallel environments (default: 4)",
    )
    parser.add_argument(
        "--act-count", type=int, default=1,
        help="Number of acts to play per run (1=Act0 only, 3=full game; default: 1)",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Minibatch size (default: 256)",
    )
    parser.add_argument(
        "--n-steps", type=int, default=2048,
        help="Steps per rollout per env (default: 2048)",
    )
    parser.add_argument(
        "--n-epochs", type=int, default=10,
        help="PPO epochs per update (default: 10)",
    )
    parser.add_argument(
        "--gae-lambda", type=float, default=0.95,
        help="GAE lambda for advantage estimation (default: 0.95)",
    )
    parser.add_argument(
        "--clip-range", type=float, default=0.2,
        help="PPO policy clipping range (default: 0.2)",
    )
    parser.add_argument(
        "--gamma", type=float, default=0.995,
        help="Discount factor (default: 0.995, higher for long episodes)",
    )
    parser.add_argument(
        "--ent-coef", type=float, default=0.02,
        help="Entropy coefficient (default: 0.02)",
    )
    parser.add_argument(
        "--vf-coef", type=float, default=0.5,
        help="Value-function loss coefficient (default: 0.5)",
    )
    parser.add_argument(
        "--max-grad-norm", type=float, default=0.5,
        help="Maximum gradient norm for clipping (default: 0.5)",
    )
    parser.add_argument(
        "--target-kl", type=float, default=None,
        help="Optional target KL divergence for early stopping (default: disabled)",
    )
    parser.add_argument(
        "--policy-hidden-layers", type=int, nargs="+", default=[256, 256],
        help="Hidden layer widths for the actor and critic (default: 256 256)",
    )
    parser.add_argument(
        "--global-embed-dim", type=int, default=128,
        help="Global-state feature size for the candidate encoder (default: 128)",
    )
    parser.add_argument(
        "--item-embed-dim", type=int, default=32,
        help="Per-candidate feature size for the shared encoder (default: 32)",
    )
    parser.add_argument(
        "--reward-shaping", action="store_true", default=True,
        help="Add floor, act, and combat-potential shaping (default: True)",
    )
    parser.add_argument(
        "--no-reward-shaping", action="store_false", dest="reward_shaping",
        help="Disable floor, act, and combat-potential shaping",
    )
    parser.add_argument(
        "--floor-progression-reward",
        type=float,
        default=None,
        help="Reward per newly reached floor (default: environment setting)",
    )
    parser.add_argument(
        "--act-completion-reward",
        type=float,
        default=None,
        help="Reward per completed act (default: environment setting)",
    )
    parser.add_argument(
        "--combat-potential-weight",
        type=float,
        default=0.1,
        help="Scale for bounded combat-progress and health shaping (default: 0.1)",
    )
    parser.add_argument(
        "--item-memory-floor-normalizer",
        type=float,
        default=None,
        help="Floor count used to normalize item-memory scores (default: environment setting)",
    )
    parser.add_argument(
        "--item-memory-pick-reward",
        type=float,
        default=None,
        help="Maximum bonus reward for a remembered item pick (default: environment setting)",
    )
    parser.add_argument(
        "--eval-freq", type=int, default=20_000,
        help="Evaluate every N steps (default: 20000)",
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=10,
        help="Episodes per evaluation (default: 10)",
    )
    parser.add_argument(
        "--final-eval-episodes", type=int, default=100,
        help="Episodes in the final post-training evaluation (default: 100)",
    )
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable Stable-Baselines3's Rich training progress bar",
    )
    parser.add_argument(
        "--output-dir", type=str, default="output/run_ppo",
        help="Output directory (default: output/run_ppo)",
    )
    parser.add_argument(
        "--baseline-only", action="store_true",
        help="Only run random baseline evaluation (no training)",
    )
    parser.add_argument(
        "--resume-from", type=str, default=None,
        help=(
            "Resume from a candidate-aware MaskablePPO checkpoint; "
            "checkpoints from earlier observation layouts are incompatible"
        ),
    )
    args = parser.parse_args()

    if args.baseline_only:
        random_baseline(
            act_count=args.act_count,
            reward_shaping=args.reward_shaping,
            floor_progression_reward=args.floor_progression_reward,
            act_completion_reward=args.act_completion_reward,
            gamma=args.gamma,
            combat_potential_weight=args.combat_potential_weight,
            item_memory_floor_normalizer=args.item_memory_floor_normalizer,
            item_memory_pick_reward=args.item_memory_pick_reward,
        )
    else:
        # Print random baseline first for reference
        print("Running random baseline for reference...")
        random_baseline(
            act_count=args.act_count,
            n_episodes=50,
            reward_shaping=args.reward_shaping,
            floor_progression_reward=args.floor_progression_reward,
            act_completion_reward=args.act_completion_reward,
            gamma=args.gamma,
            combat_potential_weight=args.combat_potential_weight,
            item_memory_floor_normalizer=args.item_memory_floor_normalizer,
            item_memory_pick_reward=args.item_memory_pick_reward,
        )
        print()
        train(args)


if __name__ == "__main__":
    main()

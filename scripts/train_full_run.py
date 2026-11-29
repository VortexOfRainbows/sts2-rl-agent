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


def make_env(
    seed: int = 0,
    act_count: int = 1,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
):
    """Create a single STS2RunEnv wrapped with ActionMasker."""
    from sts2_env.gym_env.run_env import STS2RunEnv

    def _init():
        env = STS2RunEnv(
            act_count=act_count,
            reward_shaping=reward_shaping,
            floor_progression_reward=floor_progression_reward,
            act_completion_reward=act_completion_reward,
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
):
    """Create a masked env factory for vectorised envs."""
    try:
        from sb3_contrib.common.wrappers import ActionMasker
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    from sts2_env.gym_env.run_env import STS2RunEnv

    def mask_fn(env):
        return env.action_masks()

    def _init():
        env = STS2RunEnv(
            act_count=act_count,
            reward_shaping=reward_shaping,
            floor_progression_reward=floor_progression_reward,
            act_completion_reward=act_completion_reward,
            max_steps=MAX_EPISODE_STEPS,
        )
        env = ActionMasker(env, mask_fn)
        return env

    return _init


def get_reward_tag(
    reward_shaping: bool,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
) -> str:
    if not reward_shaping:
        return "sparse_reward"

    floor_reward, act_reward = _resolve_reward_scales(
        floor_progression_reward,
        act_completion_reward,
    )
    return (
        f"reward_shaped_floor_{floor_reward:g}"
        f"_act_{act_reward:g}"
    ).replace(".", "p")


def _make_floor_eval_callback(
    eval_callback_class: Any,
    eval_env: Any,
    reward_shaping: bool = True,
    floor_progression_reward: float | None = None,
    act_completion_reward: float | None = None,
    **callback_kwargs: Any,
) -> Any:
    floor_reward, act_reward = _resolve_reward_scales(
        floor_progression_reward,
        act_completion_reward,
    )

    class FloorEvalCallback(eval_callback_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.reward_shaping = reward_shaping
            self.floor_progression_reward = floor_reward
            self.act_completion_reward = act_reward
            self.evaluations_floors: list[list[int]] = []
            self._current_evaluation_floors: list[int] = []
            self.evaluations_acts: list[list[int]] = []
            self._current_evaluation_acts: list[int] = []
            self._card_floor_totals: dict[str, tuple[int, int]] = {}
            self.card_memory: dict[str, float] = {}
            super().__init__(*args, **kwargs)

        def _update_card_memory(self) -> None:
            local_values = getattr(self, "locals", {})
            infos = local_values.get("infos")
            dones = local_values.get("dones")
            if infos is None or dones is None:
                return

            updated = False
            for done, info in zip(dones, infos):
                if not done:
                    continue
                if "final_deck" not in info or "floor" not in info:
                    raise RuntimeError(
                        "A completed training episode was missing its final "
                        "deck or floor count."
                    )

                floor = int(info["floor"])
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
                updated = True

            if not updated:
                return

            self.card_memory = {
                card_id: total_floors / count
                for card_id, (count, total_floors)
                in self._card_floor_totals.items()
            }
            for vector_env in (
                getattr(self, "training_env", None),
                getattr(self, "eval_env", None),
            ):
                if vector_env is not None:
                    vector_env.env_method("set_card_memory", self.card_memory)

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

            self._update_card_memory()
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

    print(f"Training MaskablePPO on STS2 Full Run")
    print(f"  act_count:       {args.act_count}")
    print(f"  n_envs:          {args.n_envs}")
    print(f"  total_timesteps: {args.total_timesteps}")
    print(f"  learning_rate:   {args.lr}")
    print(f"  batch_size:      {args.batch_size}")
    print(f"  reward_shaping:  {args.reward_shaping}")
    floor_reward, act_reward = _resolve_reward_scales(
        args.floor_progression_reward,
        args.act_completion_reward,
    )
    if args.reward_shaping:
        print(f"  floor reward:    {floor_reward}")
        print(f"  act reward:      {act_reward}")
    print(f"  output_dir:      {args.output_dir}")
    print()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_tag = get_reward_tag(
        args.reward_shaping,
        floor_reward,
        act_reward,
    )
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
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            verbose=1,
            tensorboard_log=str(output_dir / "tb_logs"),
            policy_kwargs=dict(
                net_arch=dict(pi=[256, 256], vf=[256, 256]),
            ),
        )

    # Eval callback
    eval_callback = _make_floor_eval_callback(
        MaskableEvalCallback,
        eval_env,
        reward_shaping=args.reward_shaping,
        floor_progression_reward=floor_reward,
        act_completion_reward=act_reward,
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

    # Save final model
    final_path = output_dir / f"final_model_{reward_tag}"
    model.save(str(final_path))
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final model saved to: {final_path}.zip")

    best_model_staging_path = best_model_staging_dir / "best_model.zip"
    best_model_dir = output_dir / "best_model"
    best_model_path = best_model_dir / f"best_model_{reward_tag}.zip"
    if best_model_staging_path.is_file():
        best_model_dir.mkdir(exist_ok=True)
        best_model_staging_path.replace(best_model_path)
        best_model_staging_dir.rmdir()
        print(f"Best model saved to: {best_model_path}")
    else:
        print("No best model checkpoint was saved during training.")

    # Quick evaluation
    print(f"\n--- Final Evaluation (reward shaping: {args.reward_shaping}) ---")
    evaluate(
        model,
        act_count=args.act_count,
        n_episodes=100,
        reward_shaping=args.reward_shaping,
        floor_progression_reward=floor_reward,
        act_completion_reward=act_reward,
        output_path=output_dir / "final_evaluation.json",
        card_memory=eval_callback.card_memory,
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

    def mask_fn(env):
        return env.action_masks()

    env = ActionMasker(
        STS2RunEnv(
            act_count=act_count,
            reward_shaping=reward_shaping,
            floor_progression_reward=floor_reward,
            act_completion_reward=act_reward,
            max_steps=MAX_EPISODE_STEPS,
            card_memory=card_memory,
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
):
    """Run a random-action baseline for comparison."""
    from sts2_env.gym_env.run_env import STS2RunEnv

    floor_reward, act_reward = _resolve_reward_scales(
        floor_progression_reward,
        act_completion_reward,
    )

    env = STS2RunEnv(
        act_count=act_count,
        reward_shaping=reward_shaping,
        floor_progression_reward=floor_reward,
        act_completion_reward=act_reward,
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
        "--gamma", type=float, default=0.995,
        help="Discount factor (default: 0.995, higher for long episodes)",
    )
    parser.add_argument(
        "--ent-coef", type=float, default=0.02,
        help="Entropy coefficient (default: 0.02)",
    )
    parser.add_argument(
        "--reward-shaping", action="store_true", default=True,
        help="Add per-floor and per-act rewards (default: True)",
    )
    parser.add_argument(
        "--no-reward-shaping", action="store_false", dest="reward_shaping",
        help="Disable reward shaping (sparse only)",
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
        "--eval-freq", type=int, default=20_000,
        help="Evaluate every N steps (default: 20000)",
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=10,
        help="Episodes per evaluation (default: 10)",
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
        help="Resume training from a saved MaskablePPO .zip checkpoint",
    )
    args = parser.parse_args()

    if args.baseline_only:
        random_baseline(
            act_count=args.act_count,
            reward_shaping=args.reward_shaping,
            floor_progression_reward=args.floor_progression_reward,
            act_completion_reward=args.act_completion_reward,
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
        )
        print()
        train(args)


if __name__ == "__main__":
    main()

"""Reusable plots for full-run training and continuation reports."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


_RELIC_CHOICE_EVENT_IDS = {"Neow", "Orobas", "Pael", "Vakuu"}
_RELIC_SOURCE_COLORS = {
    "Neow": "tab:purple",
    "Orobas": "tab:blue",
    "Pael": "tab:orange",
    "Vakuu": "tab:green",
}


def plot_training_progress(output_dir: Path, act_count: int = 1) -> None:
    """Plot evaluation metrics saved during the original training run."""
    output_dir = Path(output_dir)
    evaluations_path = output_dir / "eval_logs" / "evaluations.npz"
    if not evaluations_path.is_file():
        raise FileNotFoundError(
            f"Evaluation metrics not found at {evaluations_path}. Run the training cell first."
        )

    with np.load(evaluations_path) as evaluations:
        timesteps = evaluations["timesteps"]
        rewards = evaluations["results"]
        episode_lengths = evaluations["ep_lengths"]
        if "floors_reached" not in evaluations.files:
            raise ValueError(
                "This run has no floor metrics. Rerun training with the updated trainer "
                "and a fresh output directory to collect them."
            )
        floors_reached = evaluations["floors_reached"]
        has_successes = "successes" in evaluations.files
        successes = evaluations["successes"] if has_successes else None
        has_act_metrics = "act_indices_reached" in evaluations.files
        act_indices_reached = (
            evaluations["act_indices_reached"] if has_act_metrics else None
        )
        has_reward_shaping_metadata = "reward_shaping" in evaluations.files
        run_reward_shaping = (
            bool(evaluations["reward_shaping"].item())
            if has_reward_shaping_metadata
            else None
        )

    final_evaluation_path = output_dir / "final_evaluation.json"
    if final_evaluation_path.is_file():
        with final_evaluation_path.open(encoding="utf-8") as final_evaluation_file:
            final_evaluation = json.load(final_evaluation_file)
    else:
        final_evaluation = None

    if len(timesteps) == 0:
        raise ValueError(f"No evaluation checkpoints found in {evaluations_path}.")
    if floors_reached.ndim != 2 or floors_reached.shape[0] != len(timesteps):
        raise ValueError(
            f"Floor metrics do not match evaluation checkpoints in {evaluations_path}."
        )
    if has_successes and (
        successes.ndim != 2 or successes.shape[0] != len(timesteps)
    ):
        raise ValueError(
            f"Win-rate metrics do not match evaluation checkpoints in {evaluations_path}."
        )
    if has_act_metrics and (
        act_indices_reached.ndim != 2
        or act_indices_reached.shape[0] != len(timesteps)
    ):
        raise ValueError(
            f"Act metrics do not match evaluation checkpoints in {evaluations_path}."
        )

    mean_rewards = rewards.mean(axis=1)
    std_rewards = rewards.std(axis=1)
    mean_episode_lengths = episode_lengths.mean(axis=1)
    mean_floors = floors_reached.mean(axis=1)
    max_floors = floors_reached.max(axis=1)
    print(
        f"Latest checkpoint ({int(timesteps[-1]):,} timesteps): "
        f"average floors = {mean_floors[-1]:.2f}, max floors = {int(max_floors[-1])}."
    )
    if final_evaluation is None:
        print("Final evaluation floor metrics are unavailable.")
    else:
        final_mean_floors = final_evaluation.get("mean_floors")
        final_max_floors = final_evaluation.get("max_floors")
        if final_mean_floors is None or final_max_floors is None:
            print("Final evaluation floor metrics were not saved.")
        else:
            print(
                f"Final evaluation: average floors = {final_mean_floors:.2f}, "
                f"max floors = {int(final_max_floors)}."
            )
    win_rates = successes.mean(axis=1) * 100 if has_successes else None
    act_2_reach_rates = (
        (act_indices_reached >= 1).mean(axis=1) * 100
        if has_act_metrics
        else None
    )
    act_3_reach_rates = (
        (act_indices_reached >= 2).mean(axis=1) * 100
        if has_act_metrics
        else None
    )

    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    axes = axes.ravel()
    axes[0].plot(timesteps, mean_rewards, marker="o", color="tab:blue")
    axes[0].fill_between(
        timesteps,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        color="tab:blue",
        alpha=0.2,
        label="one standard deviation",
    )
    axes[0].set_title("Evaluation reward")
    axes[0].set_xlabel("Training timesteps")
    if has_reward_shaping_metadata:
        reward_label = "shaped" if run_reward_shaping else "unshaped"
    else:
        reward_label = "shaping unknown"
    axes[0].set_ylabel(f"Mean episode reward ({reward_label})")
    axes[0].legend()

    axes[1].plot(timesteps, mean_episode_lengths, marker="o", color="tab:green")
    axes[1].set_title("Evaluation episode length")
    axes[1].set_xlabel("Training timesteps")
    axes[1].set_ylabel("Mean steps per episode")

    axes[2].plot(timesteps, mean_floors, marker="o", color="tab:orange")
    axes[2].set_title("Average floor reached")
    axes[2].set_xlabel("Training timesteps")
    axes[2].set_ylabel("Mean total floor")

    axes[3].plot(timesteps, max_floors, marker="o", color="tab:red")
    axes[3].set_title("Maximum floor reached")
    axes[3].set_xlabel("Training timesteps")
    axes[3].set_ylabel("Max total floor")

    axes[4].set_title("Evaluation win rate")
    axes[4].set_xlabel("Training timesteps")
    axes[4].set_ylabel("Win rate (%)")
    axes[4].set_ylim(0, 100)
    if has_successes:
        axes[4].plot(timesteps, win_rates, marker="o", color="tab:purple")
    else:
        axes[4].text(
            0.5,
            0.5,
            "Not recorded for this run",
            ha="center",
            va="center",
            transform=axes[4].transAxes,
        )

    axes[5].set_title("Act reach rates during evaluation")
    axes[5].set_xlabel("Training timesteps")
    axes[5].set_ylabel("Episodes reaching act (%)")
    axes[5].set_ylim(0, 100)
    if not has_act_metrics:
        axes[5].text(
            0.5,
            0.5,
            "Not recorded for this run",
            ha="center",
            va="center",
            transform=axes[5].transAxes,
        )
    else:
        if act_count >= 2:
            axes[5].plot(
                timesteps, act_2_reach_rates, marker="o", label="Reached Act 2"
            )
        if act_count >= 3:
            axes[5].plot(
                timesteps, act_3_reach_rates, marker="o", label="Reached Act 3"
            )
        if act_count >= 2:
            axes[5].legend()
        else:
            axes[5].text(
                0.5,
                0.5,
                "This run includes Act 1 only",
                ha="center",
                va="center",
                transform=axes[5].transAxes,
            )

    axes[6].set_title("Final evaluation outcomes")
    axes[6].set_ylabel("Episodes (%)")
    axes[6].set_ylim(0, 100)
    if final_evaluation is None:
        axes[6].text(
            0.5,
            0.5,
            "Not saved for this run",
            ha="center",
            va="center",
            transform=axes[6].transAxes,
        )
    else:
        final_outcomes = [("Win", final_evaluation["win_rate"] * 100)]
        for key, label in (
            ("act_2_reach_rate", "Reached Act 2"),
            ("act_3_reach_rate", "Reached Act 3"),
        ):
            rate = final_evaluation.get(key)
            if rate is not None:
                final_outcomes.append((label, rate * 100))
        outcome_labels, outcome_rates = zip(*final_outcomes)
        bars = axes[6].bar(outcome_labels, outcome_rates, color="tab:purple")
        axes[6].tick_params(axis="x", labelrotation=15)
        for bar, rate in zip(bars, outcome_rates):
            axes[6].text(
                bar.get_x() + bar.get_width() / 2,
                rate,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
            )
    axes[7].set_visible(False)

    for axis in axes[:6]:
        axis.grid(True, alpha=0.3)
        axis.ticklabel_format(axis="x", style="plain")
    axes[6].grid(True, alpha=0.3)

    fig.suptitle("Agent progress during training")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plt.show()


def plot_card_opinions(
    output_dir: Path,
    recent_episode_count: int = 2000,
    min_card_offers: int = 20,
    relic_min_offers: int = 5,
) -> None:
    """Plot observed card, relic-option, and upgrade choices from training."""
    output_dir = Path(output_dir)
    report_path = output_dir / "training_card_rewards.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Card reward history not found: {report_path}")
    with report_path.open(encoding="utf-8") as report_file:
        report = json.load(report_file)
    training_episodes = report.get("training_episodes")
    if not isinstance(training_episodes, list) or not training_episodes:
        raise ValueError(f"No training episodes were recorded in {report_path}")
    recent_episodes = training_episodes[-recent_episode_count:]

    offer_counts: Counter[str] = Counter()
    pick_counts: Counter[str] = Counter()
    pick_bonus_totals: Counter[str] = Counter()
    card_upgrade_counts: Counter[str] = Counter()
    relic_offer_counts: Counter[tuple[str, str]] = Counter()
    relic_pick_counts: Counter[tuple[str, str]] = Counter()
    rarity_by_card: dict[str, str] = {}

    for episode in recent_episodes:
        decisions = episode.get("card_reward_decisions")
        if not isinstance(decisions, list):
            raise ValueError(f"Episode {episode.get('episode')} has no card decisions.")
        upgrade_picks = episode.get("card_upgrade_picks")
        if not isinstance(upgrade_picks, list):
            raise ValueError(
                f"Episode {episode.get('episode')} has no card upgrade picks."
            )
        for upgrade_pick in upgrade_picks:
            card_id = upgrade_pick.get("card_id")
            if not isinstance(card_id, str) or not card_id:
                raise ValueError("A card upgrade pick contains an invalid card_id.")
            card_upgrade_counts[card_id] += 1

        event_picks = episode.get("event_picks")
        if not isinstance(event_picks, list):
            raise ValueError(f"Episode {episode.get('episode')} has no event picks.")
        for event_pick in event_picks:
            if not isinstance(event_pick, dict):
                raise ValueError("An event pick record must be a mapping.")
            event_id = event_pick.get("event_id")
            if not isinstance(event_id, str):
                raise ValueError("An event pick is missing a string event_id.")
            if event_id not in _RELIC_CHOICE_EVENT_IDS:
                continue
            if "offered_options" not in event_pick:
                continue
            offered_options = event_pick["offered_options"]
            if not isinstance(offered_options, list):
                raise ValueError(f"Event {event_id} has invalid offered options.")
            relic_options = []
            for offered_option in offered_options:
                if not isinstance(offered_option, dict):
                    raise ValueError(f"Event {event_id} has an invalid relic option.")
                option_id = offered_option.get("option_id")
                label = offered_option.get("label")
                description = offered_option.get("description", "")
                if not all(
                    isinstance(value, str) and value
                    for value in (option_id, label)
                ):
                    raise ValueError(f"Event {event_id} has an invalid relic option.")
                if not isinstance(description, str):
                    raise ValueError(
                        f"Event {event_id} has an invalid option description."
                    )
                if event_id == "Neow" and description not in {
                    "Gain a positive relic",
                    "Gain a cursed relic",
                }:
                    continue
                relic_options.append((option_id, label))
            if not relic_options:
                continue
            relic_offer_counts.update(
                (event_id, label) for _, label in relic_options
            )
            selected_option_id = event_pick.get("option_id")
            selected_relic = next(
                (
                    label
                    for option_id, label in relic_options
                    if option_id == selected_option_id
                ),
                None,
            )
            if selected_relic is None:
                raise ValueError(
                    f"Selected relic option was not offered by {event_id}."
                )
            relic_pick_counts[(event_id, selected_relic)] += 1

        for decision in decisions:
            offered_cards = decision.get("offered_cards")
            if not isinstance(offered_cards, list):
                raise ValueError("A card decision has no offered_cards list.")
            offered_ids = set()
            for card in offered_cards:
                card_id, rarity = card.get("card_id"), card.get("rarity")
                if not isinstance(card_id, str) or not card_id:
                    raise ValueError("A card offer contains an invalid card_id.")
                if not isinstance(rarity, str) or not rarity:
                    raise ValueError(f"Card {card_id} has no rarity trait.")
                rarity = rarity.upper()
                previous_rarity = rarity_by_card.setdefault(card_id, rarity)
                if previous_rarity != rarity:
                    raise ValueError(f"Card {card_id} has inconsistent rarity traits.")
                offered_ids.add(card_id)
            offer_counts.update(offered_ids)
            selected = decision.get("selected_card_id")
            if decision.get("decision") == "pick":
                if selected not in offered_ids:
                    raise ValueError(f"Selected card {selected!r} was not in its offer.")
                pick_counts[selected] += 1
                pick_bonus_totals[selected] += float(
                    decision.get("bonus_reward", 0.0)
                )

    if not offer_counts:
        raise RuntimeError(
            f"No card offers found in the last {len(recent_episodes)} episodes."
        )
    memory = {
        item["card_id"]: item for item in report.get("final_card_memory", [])
    }
    rows = []
    for card_id, offers in offer_counts.items():
        picks = pick_counts[card_id]
        memory_entry = memory.get(card_id, {})
        rows.append(
            (
                card_id,
                rarity_by_card[card_id],
                picks,
                offers,
                picks / offers,
                memory_entry.get("average_floors"),
                pick_bonus_totals[card_id] / picks if picks else 0.0,
            )
        )
    rarity_order = {"COMMON": 0, "UNCOMMON": 1, "RARE": 2}
    rows.sort(
        key=lambda row: (
            rarity_order.get(row[1], len(rarity_order)),
            row[1],
            row[0],
        )
    )

    filtered_chart = [row for row in rows if row[3] >= min_card_offers]
    if filtered_chart:
        rarity_colors = {
            "COMMON": "tab:blue",
            "UNCOMMON": "tab:orange",
            "RARE": "tab:purple",
        }
        rarity_rows = {
            rarity: sorted(
                (row for row in filtered_chart if row[1] == rarity),
                key=lambda row: (-row[4], row[0]),
            )
            for rarity in rarity_colors
        }
        chart_height = max(4, 0.22 * max(map(len, rarity_rows.values())))
        fig, axes = plt.subplots(1, 3, figsize=(18, chart_height), sharex=True)
        for axis, (rarity, color) in zip(axes, rarity_colors.items()):
            group = rarity_rows[rarity]
            axis.set_title(rarity.title())
            axis.set_xlim(0, 70)
            axis.set_xticks(range(0, 71, 10))
            axis.set_xlabel("Pick rate (%)")
            axis.grid(axis="x", alpha=0.3)
            if group:
                bars = axis.barh(
                    [row[0] for row in group],
                    [row[4] * 100 for row in group],
                    color=color,
                )
                for bar, row in zip(bars, group):
                    axis.text(
                        bar.get_width() + 0.5,
                        bar.get_y() + bar.get_height() / 2,
                        f"{row[2]}/{row[3]}",
                        va="center",
                        fontsize=8,
                    )
                axis.invert_yaxis()
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No cards meet offer threshold",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                    fontsize=9,
                )
        fig.suptitle(
            f"Card pick rates by rarity (at least {min_card_offers} offers)"
        )
        fig.tight_layout()
        plt.show()
    else:
        print(
            f"No cards appeared at least {min_card_offers} times; "
            "increase the recent episode window or lower the threshold."
        )

    relic_rows = [
        (
            event_id,
            relic_id,
            relic_pick_counts[(event_id, relic_id)],
            offers,
            relic_pick_counts[(event_id, relic_id)] / offers,
        )
        for (event_id, relic_id), offers in relic_offer_counts.items()
        if offers >= relic_min_offers
    ]
    relic_rows.sort(key=lambda row: (-row[4], -row[3], row[0], row[1]))
    if relic_rows:
        fig, axis = plt.subplots(
            figsize=(11, max(4, 0.22 * len(relic_rows)))
        )
        bars = axis.barh(
            [f"{event_id}: {relic_id}" for event_id, relic_id, *_ in relic_rows],
            [row[4] * 100 for row in relic_rows],
            color=[_RELIC_SOURCE_COLORS[row[0]] for row in relic_rows],
        )
        for bar, row in zip(bars, relic_rows):
            axis.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{row[2]}/{row[3]}",
                va="center",
                fontsize=8,
            )
        axis.invert_yaxis()
        axis.set_xlim(0, 105)
        axis.set_xlabel("Pick rate when offered (%)")
        axis.set_title(
            f"Neow and ancient relic pick rates (at least {relic_min_offers} offers)"
        )
        sources = {row[0] for row in relic_rows}
        axis.legend(
            handles=[
                Patch(color=_RELIC_SOURCE_COLORS[source], label=source)
                for source in _RELIC_SOURCE_COLORS
                if source in sources
            ],
            title="Offer source",
        )
        axis.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        plt.show()
    else:
        print(
            "No Neow or ancient relic offer snapshots are available. "
            "Run a new training session to record relic pick rates."
        )

    top_upgrades = sorted(
        card_upgrade_counts.items(), key=lambda item: (-item[1], item[0])
    )[:20]
    if top_upgrades:
        upgrade_card_ids, upgrade_counts = zip(*top_upgrades)
        fig, axis = plt.subplots(
            figsize=(8, max(3, 0.2 * len(top_upgrades)))
        )
        bars = axis.barh(upgrade_card_ids, upgrade_counts, color="tab:cyan")
        for bar, count in zip(bars, upgrade_counts):
            axis.text(
                bar.get_width() + 0.2,
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
            )
        axis.invert_yaxis()
        axis.set_xlim(0, max(upgrade_counts) * 1.15)
        axis.set_xlabel("Number of upgrade selections")
        axis.set_title(
            f"Most selected card upgrades (last {len(recent_episodes)} episodes)"
        )
        axis.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        plt.show()
    else:
        print(
            f"No card upgrades were selected in the last {len(recent_episodes)} episodes."
        )


def plot_continuation_training(
    output_dir: Path,
    act_count: int = 1,
    continue_episodes: int = 100,
    completed_episodes: int | None = None,
) -> None:
    """Plot original plus continuation episode outcomes and evaluation curves."""
    output_dir = Path(output_dir)
    continuation_dirs = [
        path
        for path in output_dir.glob("continuation_*")
        if (path / "continued_model.zip").is_file()
    ]
    if not continuation_dirs:
        raise FileNotFoundError(f"No continuation checkpoint found in {output_dir}")
    latest_continuation = max(continuation_dirs, key=lambda path: path.stat().st_mtime)

    memory_report_path = output_dir / "training_card_rewards.json"
    if not memory_report_path.is_file():
        raise FileNotFoundError(f"Training episode report not found: {memory_report_path}")
    with memory_report_path.open(encoding="utf-8") as report_file:
        continuation_report = json.load(report_file)
    all_training_episodes = continuation_report.get("training_episodes")
    if not isinstance(all_training_episodes, list) or not all_training_episodes:
        raise ValueError(f"No training episodes were recorded in {memory_report_path}")

    summary_path = latest_continuation / "continuation_summary.json"
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8") as summary_file:
            continuation_summary = json.load(summary_file)
        first_episode = int(continuation_summary["first_episode"])
        last_episode = int(continuation_summary["last_episode"])
        continuation_episodes = [
            episode
            for episode in all_training_episodes
            if first_episode <= int(episode["episode"]) <= last_episode
        ]
        sample_note = f"episodes {first_episode}-{last_episode}"
    else:
        fallback_count = completed_episodes
        if not isinstance(fallback_count, int) or fallback_count <= 0:
            fallback_count = continue_episodes
        fallback_count = max(1, min(int(fallback_count), len(all_training_episodes)))
        continuation_episodes = all_training_episodes[-fallback_count:]
        sample_note = (
            f"latest {len(continuation_episodes)} episodes (no run summary found)"
        )
    if not continuation_episodes:
        raise ValueError("No episodes match the latest continuation summary.")

    episode_numbers = np.asarray(
        [int(episode["episode"]) for episode in all_training_episodes]
    )
    floors = np.asarray(
        [int(episode["floors_reached"]) for episode in all_training_episodes],
        dtype=float,
    )
    wins = np.asarray(
        [bool(episode["is_success"]) for episode in all_training_episodes],
        dtype=float,
    ) * 100
    episode_returns = np.asarray(
        [
            sum(float(value) for value in episode["reward_components"].values())
            for episode in all_training_episodes
        ]
    )
    window = min(20, len(all_training_episodes))

    def rolling_mean(values: np.ndarray) -> np.ndarray:
        return np.convolve(values, np.ones(window) / window, mode="valid")

    print(
        f"Plotting all {len(all_training_episodes)} training episodes, including "
        f"the latest continuation ({sample_note})."
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plots = [
        (episode_returns, "Episode reward (component total)", "tab:blue"),
        (floors, "Floors reached", "tab:orange"),
        (wins, "Episode success", "tab:purple"),
    ]
    for axis, (values, title, color) in zip(axes, plots):
        axis.plot(episode_numbers, values, color=color, alpha=0.25, label="per episode")
        axis.plot(
            episode_numbers[window - 1 :],
            rolling_mean(values),
            color=color,
            linewidth=2,
            label=f"{window}-episode moving average",
        )
        axis.set_title(title)
        axis.set_xlabel("Training episode")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[2].set_ylabel("Success rate (%)")
    axes[2].set_ylim(0, 100)
    fig.suptitle("Full training outcomes (original + continuation)")
    fig.tight_layout()
    plt.show()

    continuation_log_dir = latest_continuation / "eval_logs"
    continuation_evaluation_path = next(
        (
            path
            for path in (
                continuation_log_dir / "evaluations.npz",
                continuation_log_dir / "evaluations.npz" / "evaluations.npz",
            )
            if path.is_file()
        ),
        None,
    )
    evaluation_paths = [
        (output_dir / "eval_logs" / "evaluations.npz", "Original training")
    ]
    if continuation_evaluation_path is not None:
        evaluation_paths.append((continuation_evaluation_path, "Continuation"))

    evaluation_metadata_keys = (
        "reward_shaping",
        "floor_progression_reward",
        "act_completion_reward",
        "gamma",
        "combat_potential_weight",
        "item_memory_floor_normalizer",
        "item_memory_pick_reward",
    )
    evaluation_sources = []
    for path, label in evaluation_paths:
        if not path.is_file():
            continue
        with np.load(path) as evaluations:
            source_timesteps = evaluations["timesteps"]
            source_rewards = evaluations["results"]
            source_floors = evaluations["floors_reached"]
            source_successes = (
                evaluations["successes"]
                if "successes" in evaluations.files
                else None
            )
            source_acts = (
                evaluations["act_indices_reached"]
                if "act_indices_reached" in evaluations.files
                else None
            )
            reward_metadata = {
                key: evaluations[key].item()
                for key in evaluation_metadata_keys
                if key in evaluations.files
            }
        if len(source_timesteps) == 0:
            continue
        if (
            source_rewards.ndim != 2
            or source_rewards.shape[0] != len(source_timesteps)
        ):
            raise ValueError(
                f"Reward metrics do not match evaluation checkpoints in {path}."
            )
        if (
            source_floors.ndim != 2
            or source_floors.shape[0] != len(source_timesteps)
        ):
            raise ValueError(
                f"Floor metrics do not match evaluation checkpoints in {path}."
            )
        if source_successes is not None and (
            source_successes.ndim != 2
            or source_successes.shape[0] != len(source_timesteps)
        ):
            raise ValueError(
                f"Win-rate metrics do not match evaluation checkpoints in {path}."
            )
        if source_acts is not None and (
            source_acts.ndim != 2 or source_acts.shape[0] != len(source_timesteps)
        ):
            raise ValueError(
                f"Act metrics do not match evaluation checkpoints in {path}."
            )
        evaluation_sources.append(
            {
                "label": label,
                "timesteps": source_timesteps,
                "mean_rewards": source_rewards.mean(axis=1),
                "std_rewards": source_rewards.std(axis=1),
                "mean_floors": source_floors.mean(axis=1),
                "win_rates": (
                    source_successes.mean(axis=1) * 100
                    if source_successes is not None
                    else None
                ),
                "acts": source_acts,
                "reward_metadata": reward_metadata,
            }
        )

    if not evaluation_sources:
        print(
            "No periodic evaluation checkpoints were recorded for the original "
            "training or continuation."
        )
        return

    if len(evaluation_sources) > 1:
        original_metadata = evaluation_sources[0]["reward_metadata"]
        continuation_metadata = evaluation_sources[1]["reward_metadata"]
        for key in evaluation_metadata_keys:
            original_value = original_metadata.get(key)
            continuation_value = continuation_metadata.get(key)
            if original_value is None or continuation_value is None:
                continue
            if isinstance(original_value, (int, float, np.number)) and isinstance(
                continuation_value, (int, float, np.number)
            ):
                values_match = np.isclose(original_value, continuation_value)
            else:
                values_match = original_value == continuation_value
            if not values_match:
                raise ValueError(
                    "Original and continuation evaluation reward settings differ "
                    f"for {key}: {original_value!r} != {continuation_value!r}."
                )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    has_win_rates = False
    has_act_rates = False
    for source in evaluation_sources:
        label = source["label"]
        timesteps = source["timesteps"]
        reward_line, = axes[0, 0].plot(
            timesteps, source["mean_rewards"], marker="o", label=label
        )
        axes[0, 0].fill_between(
            timesteps,
            source["mean_rewards"] - source["std_rewards"],
            source["mean_rewards"] + source["std_rewards"],
            color=reward_line.get_color(),
            alpha=0.2,
            label=f"{label}: one standard deviation",
        )
        axes[0, 1].plot(timesteps, source["mean_floors"], marker="o", label=label)
        if source["win_rates"] is not None:
            axes[1, 0].plot(timesteps, source["win_rates"], marker="o", label=label)
            has_win_rates = True
        acts = source["acts"]
        if acts is not None:
            if act_count >= 2:
                axes[1, 1].plot(
                    timesteps,
                    (acts >= 1).mean(axis=1) * 100,
                    marker="o",
                    label=f"{label}: Reached Act 2",
                )
                has_act_rates = True
            if act_count >= 3:
                axes[1, 1].plot(
                    timesteps,
                    (acts >= 2).mean(axis=1) * 100,
                    marker="o",
                    label=f"{label}: Reached Act 3",
                )
                has_act_rates = True
    axes[0, 0].set_title("Evaluation reward")
    reward_shaping = evaluation_sources[0]["reward_metadata"].get(
        "reward_shaping"
    )
    if reward_shaping is None:
        reward_scale_label = "scale not recorded"
    else:
        reward_scale_label = "shaped" if reward_shaping else "unshaped"
    axes[0, 0].set_ylabel(f"Mean episode reward ({reward_scale_label})")
    axes[0, 1].set_title("Average floor reached")
    axes[0, 1].set_ylabel("Mean total floor")
    axes[1, 0].set_title("Evaluation win rate")
    axes[1, 0].set_ylabel("Win rate (%)")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 1].set_title("Act reach rate")
    axes[1, 1].set_ylabel("Episodes (%)")
    axes[1, 1].set_ylim(0, 100)
    for axis in axes.ravel():
        axis.set_xlabel("Training timesteps")
        axis.grid(alpha=0.3)
    for axis in (axes[0, 0], axes[0, 1]):
        axis.legend()
    if has_win_rates:
        axes[1, 0].legend()
    if has_act_rates:
        axes[1, 1].legend()
    fig.suptitle("Full training evaluation progress (original + continuation)")
    fig.tight_layout()
    plt.show()

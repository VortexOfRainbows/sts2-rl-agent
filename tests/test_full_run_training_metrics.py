import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from scripts.train_full_run import (
    MAX_EPISODE_STEPS,
    _make_floor_eval_callback,
    evaluate,
)


class FakeEvalCallback:
    def __init__(
        self,
        _eval_env,
        *,
        log_path,
        eval_freq,
        n_eval_episodes,
    ):
        assert _eval_env is None
        self.log_path = log_path
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.n_calls = 0
        self.num_timesteps = 0
        self.evaluations_timesteps = []
        self.evaluations_results = []
        self.evaluations_length = []
        self.evaluations_successes = []
        self.next_episode_floors = []
        self.next_episode_acts = []

    def _log_success_callback(self, _locals_, _globals_):
        assert _locals_["done"] is True
        assert not _globals_

    def _on_step(self):
        self.evaluations_timesteps.append(self.num_timesteps)
        self.evaluations_results.append([-1.0] * self.n_eval_episodes)
        self.evaluations_length.append([10] * self.n_eval_episodes)
        for floor, act in zip(self.next_episode_floors, self.next_episode_acts):
            self._log_success_callback(
                {"done": True, "info": {"floor": floor, "act": act}},
                {},
            )
        return True


def test_floor_eval_callback_saves_floors_for_each_checkpoint(tmp_path):
    callback = _make_floor_eval_callback(
        FakeEvalCallback,
        eval_env=None,
        log_path=str(tmp_path / "evaluations"),
        eval_freq=1,
        n_eval_episodes=2,
    )

    callback.n_calls = 1
    callback.num_timesteps = 50
    callback.next_episode_floors = [3, 8]
    callback.next_episode_acts = [0, 1]
    assert callback._on_step()

    callback.n_calls = 2
    callback.num_timesteps = 100
    callback.next_episode_floors = [4, 9]
    callback.next_episode_acts = [1, 2]
    assert callback._on_step()

    with np.load(tmp_path / "evaluations.npz") as evaluations:
        np.testing.assert_array_equal(evaluations["timesteps"], [50, 100])
        np.testing.assert_array_equal(
            evaluations["floors_reached"],
            [[3, 8], [4, 9]],
        )
        np.testing.assert_array_equal(
            evaluations["act_indices_reached"],
            [[0, 1], [1, 2]],
        )
        assert bool(evaluations["reward_shaping"])
        assert float(evaluations["floor_progression_reward"]) == 0.02
        assert float(evaluations["act_completion_reward"]) == 0.1
        assert float(evaluations["gamma"]) == 0.995
        assert float(evaluations["combat_potential_weight"]) == 0.1
        assert float(evaluations["item_memory_floor_normalizer"]) == 50.0
        assert float(evaluations["item_memory_pick_reward"]) == 0.1


def test_card_memory_report_discounts_basic_starter_cards(tmp_path):
    callback = _make_floor_eval_callback(
        FakeEvalCallback,
        eval_env=None,
        log_path=None,
        eval_freq=1,
        n_eval_episodes=1,
    )
    card_totals = {
        "STRIKE_IRONCLAD": (1, 25),
        "DEFEND_IRONCLAD": (1, 25),
        "BASH": (1, 25),
        "ANGER": (1, 25),
    }
    callback._card_floor_totals = dict(card_totals)
    callback._card_upgrade_floor_totals = dict(card_totals)
    output_path = tmp_path / "training_card_rewards.json"

    callback.save_item_reward_history(output_path)

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert {
        item["card_id"]: item["final_pick_bonus"]
        for item in report["final_card_memory"]
    } == pytest.approx({
        "STRIKE_IRONCLAD": 0.005,
        "DEFEND_IRONCLAD": 0.005,
        "BASH": 0.025,
        "ANGER": 0.05,
    })
    assert {
        item["card_id"]: item["final_upgrade_bonus"]
        for item in report["final_card_upgrade_memory"]
    } == pytest.approx({
        "STRIKE_IRONCLAD": 0.005,
        "DEFEND_IRONCLAD": 0.005,
        "BASH": 0.025,
        "ANGER": 0.05,
    })


def test_card_memory_report_uses_configured_item_memory_parameters(tmp_path):
    callback = _make_floor_eval_callback(
        FakeEvalCallback,
        eval_env=None,
        log_path=None,
        eval_freq=1,
        n_eval_episodes=1,
        item_memory_floor_normalizer=25.0,
        item_memory_pick_reward=0.2,
    )
    callback._card_floor_totals = {"ANGER": (1, 25)}
    callback._card_upgrade_floor_totals = {"ANGER": (1, 25)}
    output_path = tmp_path / "training_card_rewards.json"

    callback.save_item_reward_history(output_path)

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["item_memory_floor_normalizer"] == 25.0
    assert report["item_memory_pick_reward"] == 0.2
    assert report["final_card_memory"][0]["final_pick_bonus"] == pytest.approx(0.2)
    assert report["final_card_upgrade_memory"][0]["final_upgrade_bonus"] == (
        pytest.approx(0.2)
    )


def test_floor_eval_callback_remembers_cards_by_average_floors(tmp_path):
    class MemoryEnv:
        def __init__(self):
            self.memories = []

        def env_method(self, method_name, memory):
            assert method_name in {
                "set_card_memory",
                "set_card_upgrade_memory",
                "set_relic_memory",
                "set_event_memory",
                "set_rest_site_memory",
            }
            self.memories.append((method_name, memory))

    callback = _make_floor_eval_callback(
        FakeEvalCallback,
        eval_env=None,
        log_path=None,
        eval_freq=100,
        n_eval_episodes=1,
    )
    callback.training_env = MemoryEnv()
    callback.eval_env = MemoryEnv()
    callback.n_calls = 1
    callback.locals = {
        "dones": np.array([True, True]),
        "infos": [
            {
                "floor": 10,
                "max_hp": 78,
                "final_deck": [
                    {
                        "card_id": "CARD_A",
                        "upgraded": True,
                        "enchantments": {"Sharp": 1},
                    },
                    {
                        "card_id": "CARD_A",
                        "upgraded": False,
                        "enchantments": {},
                    },
                ],
                "final_relics": ["RELIC_A"],
                "is_success": False,
                "card_reward_picks": [
                    {"card_id": "CARD_A", "bonus_reward": 0.02}
                ],
                "card_reward_decisions": [
                    {
                        "floor": 10,
                        "offered_cards": [
                            {
                                "card_id": "CARD_A",
                                "rarity": "COMMON",
                                "upgraded": False,
                                "enchantments": {},
                            }
                        ],
                        "decision": "pick",
                        "selected_card_id": "CARD_A",
                        "selected_card_index": 0,
                        "bonus_reward": 0.02,
                    }
                ],
                "card_upgrade_picks": [],
                "relic_reward_picks": [
                    {"relic_id": "RELIC_A", "bonus_reward": 0.01}
                ],
                "event_option_picks": [
                    {
                        "event_id": "DOLL_ROOM",
                        "option_id": "examine",
                        "label": "Examine",
                        "bonus_reward": 0.0,
                    }
                ],
                "rest_site_decisions": [
                    {
                        "option_id": "HEAL",
                        "label": "Rest",
                        "upgraded_card_ids": [],
                        "hp_healed": 12,
                        "hp_before": 60,
                        "max_hp_before": 80,
                        "hp_threshold_preferred_options": ["SMITH"],
                        "hp_threshold_preferred_option": "SMITH",
                        "hp_preference_bonus": 0.0,
                        "bonus_reward": 0.0,
                    }
                ],
                "episode_reward_components": {"combat_potential": 0.0},
            },
            {
                "floor": 20,
                "max_hp": 83,
                "final_deck": [
                    {
                        "card_id": "CARD_A",
                        "upgraded": False,
                        "enchantments": {},
                    },
                    {
                        "card_id": "CARD_B",
                        "upgraded": False,
                        "enchantments": {},
                    },
                ],
                "final_relics": ["RELIC_A", "RELIC_B"],
                "is_success": True,
                "card_reward_picks": [
                    {"card_id": "CARD_B", "bonus_reward": 0.04}
                ],
                "card_reward_decisions": [
                    {
                        "floor": 20,
                        "offered_cards": [
                            {
                                "card_id": "CARD_B",
                                "rarity": "RARE",
                                "upgraded": False,
                                "enchantments": {},
                            }
                        ],
                        "decision": "pick",
                        "selected_card_id": "CARD_B",
                        "selected_card_index": 0,
                        "bonus_reward": 0.04,
                    },
                    {
                        "floor": 20,
                        "offered_cards": [
                            {
                                "card_id": "CARD_C",
                                "rarity": "COMMON",
                                "upgraded": False,
                                "enchantments": {},
                            }
                        ],
                        "decision": "skip",
                        "selected_card_id": None,
                        "selected_card_index": None,
                        "bonus_reward": 0.0,
                    },
                ],
                "card_upgrade_picks": [
                    {
                        "floor": 20,
                        "card_id": "CARD_A",
                        "bonus_reward": 0.0,
                    }
                ],
                "relic_reward_picks": [
                    {"relic_id": "RELIC_B", "bonus_reward": 0.03}
                ],
                "event_option_picks": [
                    {
                        "event_id": "DOLL_ROOM",
                        "option_id": "examine",
                        "label": "Examine",
                        "bonus_reward": 0.02,
                    },
                    {
                        "event_id": "ANOTHER_EVENT",
                        "option_id": "examine",
                        "label": "Examine",
                        "bonus_reward": 0.0,
                    },
                ],
                "rest_site_decisions": [
                    {
                        "option_id": "SMITH",
                        "label": "Smith",
                        "upgraded_card_ids": ["CARD_A"],
                        "upgraded_cards": [
                            {
                                "card_id": "CARD_A",
                                "instance_id": 1,
                                "upgraded": True,
                                "enchantments": {},
                            }
                        ],
                        "bonus_reward": 0.02,
                    }
                ],
                "episode_reward_components": {"combat_potential": 0.0},
            },
        ],
    }

    assert callback._on_step()

    assert callback.card_memory == {"CARD_A": 15.0, "CARD_B": 20.0}
    assert callback.card_upgrade_memory == {"CARD_A": 20.0}
    assert callback.relic_memory == {"RELIC_A": 15.0, "RELIC_B": 20.0}
    assert callback.event_memory == {
        ("DOLL_ROOM", "examine"): 15.0,
        ("ANOTHER_EVENT", "examine"): 20.0,
    }
    assert callback.rest_site_memory == {"HEAL": 10.0, "SMITH": 20.0}
    expected_memories = [
        ("set_card_memory", callback.card_memory),
        ("set_card_upgrade_memory", callback.card_upgrade_memory),
        ("set_relic_memory", callback.relic_memory),
        ("set_event_memory", callback.event_memory),
        ("set_rest_site_memory", callback.rest_site_memory),
    ]
    assert callback.training_env.memories == expected_memories
    assert callback.eval_env.memories == expected_memories
    output_path = tmp_path / "training_card_rewards.json"
    callback.save_item_reward_history(output_path)
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["training_episodes"] == [
        {
            "episode": 1,
            "worker": 0,
            "floors_reached": 10,
            "is_success": False,
            "final_deck": [
                {
                    "card_id": "CARD_A",
                    "upgraded": True,
                    "enchantments": {"Sharp": 1},
                },
                {
                    "card_id": "CARD_A",
                    "upgraded": False,
                    "enchantments": {},
                },
            ],
            "final_relics": ["RELIC_A"],
            "max_hp": 78,
            "card_picks": [
                {"card_id": "CARD_A", "bonus_reward": 0.02}
            ],
            "card_reward_decisions": [
                {
                    "floor": 10,
                    "offered_cards": [
                        {
                            "card_id": "CARD_A",
                            "rarity": "COMMON",
                            "upgraded": False,
                            "enchantments": {},
                        }
                    ],
                    "decision": "pick",
                    "selected_card_id": "CARD_A",
                    "selected_card_index": 0,
                    "bonus_reward": 0.02,
                }
            ],
            "card_upgrade_picks": [],
            "relic_picks": [
                {"relic_id": "RELIC_A", "bonus_reward": 0.01}
            ],
            "event_picks": [
                {
                    "event_id": "DOLL_ROOM",
                    "option_id": "examine",
                    "label": "Examine",
                    "bonus_reward": 0.0,
                }
            ],
            "rest_site_decisions": [
                {
                    "option_id": "HEAL",
                    "label": "Rest",
                    "upgraded_card_ids": [],
                    "hp_healed": 12,
                    "hp_before": 60,
                    "max_hp_before": 80,
                    "hp_threshold_preferred_options": ["SMITH"],
                    "hp_threshold_preferred_option": "SMITH",
                    "hp_preference_bonus": 0.0,
                    "bonus_reward": 0.0,
                }
            ],
            "reward_components": {"combat_potential": 0.0},
        },
        {
            "episode": 2,
            "worker": 1,
            "floors_reached": 20,
            "is_success": True,
            "final_deck": [
                {
                    "card_id": "CARD_A",
                    "upgraded": False,
                    "enchantments": {},
                },
                {
                    "card_id": "CARD_B",
                    "upgraded": False,
                    "enchantments": {},
                },
            ],
            "final_relics": ["RELIC_A", "RELIC_B"],
            "max_hp": 83,
            "card_picks": [
                {"card_id": "CARD_B", "bonus_reward": 0.04}
            ],
            "card_reward_decisions": [
                {
                    "floor": 20,
                    "offered_cards": [
                        {
                            "card_id": "CARD_B",
                            "rarity": "RARE",
                            "upgraded": False,
                            "enchantments": {},
                        }
                    ],
                    "decision": "pick",
                    "selected_card_id": "CARD_B",
                    "selected_card_index": 0,
                    "bonus_reward": 0.04,
                },
                {
                    "floor": 20,
                    "offered_cards": [
                        {
                            "card_id": "CARD_C",
                            "rarity": "COMMON",
                            "upgraded": False,
                            "enchantments": {},
                        }
                    ],
                    "decision": "skip",
                    "selected_card_id": None,
                    "selected_card_index": None,
                    "bonus_reward": 0.0,
                },
            ],
            "card_upgrade_picks": [
                {
                    "floor": 20,
                    "card_id": "CARD_A",
                    "bonus_reward": 0.0,
                }
            ],
            "relic_picks": [
                {"relic_id": "RELIC_B", "bonus_reward": 0.03}
            ],
            "event_picks": [
                {
                    "event_id": "DOLL_ROOM",
                    "option_id": "examine",
                    "label": "Examine",
                    "bonus_reward": 0.02,
                },
                {
                    "event_id": "ANOTHER_EVENT",
                    "option_id": "examine",
                    "label": "Examine",
                    "bonus_reward": 0.0,
                },
            ],
            "rest_site_decisions": [
                {
                    "option_id": "SMITH",
                    "label": "Smith",
                    "upgraded_card_ids": ["CARD_A"],
                    "upgraded_cards": [
                        {
                            "card_id": "CARD_A",
                            "instance_id": 1,
                            "upgraded": True,
                            "enchantments": {},
                        }
                    ],
                    "bonus_reward": 0.02,
                }
            ],
            "reward_components": {"combat_potential": 0.0},
        },
    ]
    final_card_memory = report["final_card_memory"]
    assert [
        {key: value for key, value in card.items() if key != "final_pick_bonus"}
        for card in final_card_memory
    ] == [
        {
            "card_id": "CARD_A",
            "runs_in_final_inventory": 2,
            "average_floors": 15.0,
        },
        {
            "card_id": "CARD_B",
            "runs_in_final_inventory": 1,
            "average_floors": 20.0,
        },
    ]
    np.testing.assert_allclose(
        [card["final_pick_bonus"] for card in final_card_memory],
        [0.03, 0.04],
    )
    final_relic_memory = report["final_relic_memory"]
    assert [
        {key: value for key, value in relic.items() if key != "final_pick_bonus"}
        for relic in final_relic_memory
    ] == [
        {
            "relic_id": "RELIC_A",
            "runs_in_final_inventory": 2,
            "average_floors": 15.0,
        },
        {
            "relic_id": "RELIC_B",
            "runs_in_final_inventory": 1,
            "average_floors": 20.0,
        },
    ]
    np.testing.assert_allclose(
        [relic["final_pick_bonus"] for relic in final_relic_memory],
        [0.03, 0.04],
    )
    final_event_memory = report["final_event_memory"]
    assert [
        {
            key: value
            for key, value in option.items()
            if key != "final_pick_bonus"
        }
        for option in final_event_memory
    ] == [
        {
            "event_id": "ANOTHER_EVENT",
            "option_id": "examine",
            "runs_with_option": 1,
            "average_floors": 20.0,
        },
        {
            "event_id": "DOLL_ROOM",
            "option_id": "examine",
            "runs_with_option": 2,
            "average_floors": 15.0,
        },
    ]
    np.testing.assert_allclose(
        [option["final_pick_bonus"] for option in final_event_memory],
        [0.04, 0.03],
    )
    final_rest_site_memory = report["final_rest_site_memory"]
    assert [
        {
            key: value
            for key, value in option.items()
            if key != "final_pick_bonus"
        }
        for option in final_rest_site_memory
    ] == [
        {
            "option_id": "HEAL",
            "runs_with_option": 1,
            "average_floors": 10.0,
        },
        {
            "option_id": "SMITH",
            "runs_with_option": 1,
            "average_floors": 20.0,
        },
    ]
    np.testing.assert_allclose(
        [option["final_pick_bonus"] for option in final_rest_site_memory],
        [0.02, 0.04],
    )
    final_card_upgrade_memory = report["final_card_upgrade_memory"]
    assert [
        {key: value for key, value in card.items() if key != "final_upgrade_bonus"}
        for card in final_card_upgrade_memory
    ] == [
        {
            "card_id": "CARD_A",
            "runs_upgraded": 1,
            "average_floors": 20.0,
        }
    ]
    np.testing.assert_allclose(
        [card["final_upgrade_bonus"] for card in final_card_upgrade_memory],
        [0.04],
    )


def test_final_evaluation_saves_win_and_act_reach_rates(tmp_path, monkeypatch):
    captured_card_memories = []
    captured_card_upgrade_memories = []
    captured_relic_memories = []
    captured_event_memories = []
    captured_rest_site_memories = []

    class FakeRunEnv:
        def __init__(self, **kwargs):
            assert kwargs["reward_shaping"] is True
            assert kwargs["floor_progression_reward"] == 0.03
            assert kwargs["act_completion_reward"] == 0.5
            assert kwargs["max_steps"] == MAX_EPISODE_STEPS
            assert kwargs["gamma"] == 0.995
            assert kwargs["combat_potential_weight"] == 0.1
            assert kwargs["item_memory_floor_normalizer"] == 25.0
            assert kwargs["item_memory_pick_reward"] == 0.2
            self.card_memory = kwargs["card_memory"]
            captured_card_memories.append(self.card_memory)
            self.card_upgrade_memory = kwargs["card_upgrade_memory"]
            captured_card_upgrade_memories.append(self.card_upgrade_memory)
            self.relic_memory = kwargs["relic_memory"]
            captured_relic_memories.append(self.relic_memory)
            self.event_memory = kwargs["event_memory"]
            captured_event_memories.append(self.event_memory)
            self.rest_site_memory = kwargs["rest_site_memory"]
            captured_rest_site_memories.append(self.rest_site_memory)
            self.episode = -1
            self.act_indices = [1, 2]
            self.rewards = [0.1, 1.1]
            self.successes = [False, True]
            self.unwrapped = self

        def reset(self, seed):
            self.episode += 1
            self.run_state = SimpleNamespace(
                current_act_index=self.act_indices[self.episode],
                total_floor=5 + self.episode,
            )
            return object(), {}

        def action_masks(self):
            return [True]

        def step(self, _action):
            return (
                object(),
                self.rewards[self.episode],
                True,
                False,
                {
                    "is_success": self.successes[self.episode],
                    "max_hp": 80 + self.episode,
                    "final_deck": [
                        {
                            "card_id": f"CARD_{self.episode}",
                            "upgraded": self.episode == 1,
                            "enchantments": {},
                        }
                    ],
                    "final_relics": [f"RELIC_{self.episode}"],
                    "event_option_picks": [
                        {
                            "event_id": f"EVENT_{self.episode}",
                            "option_id": f"OPTION_{self.episode}",
                            "label": f"Option {self.episode}",
                            "bonus_reward": 0.0,
                        }
                    ],
                    "rest_site_decisions": [
                        {
                            "option_id": "SMITH",
                            "label": "Smith",
                            "upgraded_card_ids": [f"CARD_{self.episode}"],
                            "bonus_reward": 0.0,
                        }
                    ],
                },
            )

    class FakeModel:
        def predict(self, _obs, **_kwargs):
            assert _kwargs["deterministic"] is True
            assert _kwargs["action_masks"] == [True]
            return 0, None

    wrappers = ModuleType("sb3_contrib.common.wrappers")
    wrappers.ActionMasker = lambda env, _mask_fn: env
    sb3 = ModuleType("sb3_contrib")
    sb3.__path__ = []
    sb3_common = ModuleType("sb3_contrib.common")
    sb3_common.__path__ = []
    monkeypatch.setitem(sys.modules, "sb3_contrib", sb3)
    monkeypatch.setitem(sys.modules, "sb3_contrib.common", sb3_common)
    monkeypatch.setitem(sys.modules, "sb3_contrib.common.wrappers", wrappers)

    sts2_env = ModuleType("sts2_env")
    sts2_env.__path__ = []
    gym_env = ModuleType("sts2_env.gym_env")
    gym_env.__path__ = []
    run_env = ModuleType("sts2_env.gym_env.run_env")
    run_env.STS2RunEnv = FakeRunEnv
    monkeypatch.setitem(sys.modules, "sts2_env", sts2_env)
    monkeypatch.setitem(sys.modules, "sts2_env.gym_env", gym_env)
    monkeypatch.setitem(sys.modules, "sts2_env.gym_env.run_env", run_env)

    output_path = tmp_path / "final_evaluation.json"
    card_memory = {"CARD_A": 15.0}
    card_upgrade_memory = {"CARD_A": 20.0}
    relic_memory = {"RELIC_A": 10.0}
    event_memory = {("DOLL_ROOM", "examine"): 12.0}
    rest_site_memory = {"HEAL": 20.0}
    metrics = evaluate(
        FakeModel(),
        act_count=3,
        n_episodes=2,
        floor_progression_reward=0.03,
        act_completion_reward=0.5,
        output_path=output_path,
        card_memory=card_memory,
        card_upgrade_memory=card_upgrade_memory,
        relic_memory=relic_memory,
        event_memory=event_memory,
        rest_site_memory=rest_site_memory,
        item_memory_floor_normalizer=25.0,
        item_memory_pick_reward=0.2,
    )

    assert captured_card_memories == [card_memory]
    assert captured_card_upgrade_memories == [card_upgrade_memory]
    assert captured_relic_memories == [relic_memory]
    assert captured_event_memories == [event_memory]
    assert captured_rest_site_memories == [rest_site_memory]
    assert metrics["win_rate"] == 0.5
    assert metrics["reward_shaping"] is True
    assert metrics["floor_progression_reward"] == 0.03
    assert metrics["act_completion_reward"] == 0.5
    assert metrics["gamma"] == 0.995
    assert metrics["combat_potential_weight"] == 0.1
    assert metrics["item_memory_floor_normalizer"] == 25.0
    assert metrics["item_memory_pick_reward"] == 0.2
    assert np.isclose(metrics["mean_reward"], 0.6)
    assert metrics["act_2_reach_rate"] == 1.0
    assert metrics["act_3_reach_rate"] == 0.5
    saved_metrics = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert saved_metrics["episode_decks"] == [
        {
            "episode": 1,
            "cards": [
                {"card_id": "CARD_0", "upgraded": False, "enchantments": {}}
            ],
            "relics": ["RELIC_0"],
            "event_picks": [
                {
                    "event_id": "EVENT_0",
                    "option_id": "OPTION_0",
                    "label": "Option 0",
                    "bonus_reward": 0.0,
                }
            ],
            "rest_site_decisions": [
                {
                    "option_id": "SMITH",
                    "label": "Smith",
                    "upgraded_card_ids": ["CARD_0"],
                    "bonus_reward": 0.0,
                }
            ],
            "max_hp": 80,
        },
        {
            "episode": 2,
            "cards": [
                {"card_id": "CARD_1", "upgraded": True, "enchantments": {}}
            ],
            "relics": ["RELIC_1"],
            "event_picks": [
                {
                    "event_id": "EVENT_1",
                    "option_id": "OPTION_1",
                    "label": "Option 1",
                    "bonus_reward": 0.0,
                }
            ],
            "rest_site_decisions": [
                {
                    "option_id": "SMITH",
                    "label": "Smith",
                    "upgraded_card_ids": ["CARD_1"],
                    "bonus_reward": 0.0,
                }
            ],
            "max_hp": 81,
        },
    ]
